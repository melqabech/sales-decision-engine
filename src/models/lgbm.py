"""LightGBM global : un seul modèle pour tous les produits et les quatre horizons.

Le modèle apprend une correction multiplicative de la moyenne récente (objectif de Poisson, lien log).
"""
import warnings

import lightgbm as lgb
import numpy as np

from ..config import HORIZON, ORIGINS, REFIT_EVERY, SEED
from ..data import calendar_matrix, clean_sales, reference_price
from ..dist import apply_dispersion, fit_dispersion, moment_dispersion

PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=4, seed=SEED)
ROUNDS, HISTORY = 300, 104


class Features:
    def __init__(self, p):
        self.p, self.y = p, clean_sales(p)
        self.target = np.where(p.censored, np.nan, p.y)
        self.C, self.cal_names = calendar_matrix(p.weeks)
        self.lp = np.log(p.price)
        self.ref = np.log(reference_price(p.price))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rel = self.lp - self.ref
            self.dept_rel = np.stack([np.nanmean(rel[p.dept == d], 0) for d in range(len(p.depts))])
            self.dept_sales = np.stack([np.nansum(self.y[p.dept == d], 0) for d in range(len(p.depts))])
        self.names = (["h", "dept", "log_price", "rel_price", "price_vs_now", "price_vs_min", "dept_rel_price",
                       "lag0", "lag1", "lag2", "lag3", "m4", "m8", "m13", "m26", "m52", "cv26", "zero13",
                       "last_year", "last_year_trend", "dept_trend", "age", "stockout4"] + self.cal_names)

    def base(self, t):
        return np.log(np.maximum(np.nanmean(self.y[:, t - 12: t + 1], 1), 0.05))

    def at(self, t, h):
        y, p, dep = self.y, self.p, self.p.dept
        s = np.exp(self.base(t))[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = lambda w: np.nanmean(y[:, max(0, t - w + 1): t + 1], 1)
            ly = np.nanmean(y[:, t + h - 53: t + h - 50], 1)
            lyb = np.nanmean(y[:, t - 64: t - 51], 1)
            X = [np.full(len(y), h), dep, self.lp[:, t + h], self.lp[:, t + h] - self.ref[:, t],
                 self.lp[:, t + h] - self.lp[:, t], self.lp[:, t + h] - np.nanmin(self.lp[:, : t + 1], 1),
                 self.dept_rel[dep, t + h]]
            X += [y[:, t - i] / s[:, 0] for i in range(4)]
            X += [mean(w) / s[:, 0] for w in (4, 8)] + [s[:, 0]] + [mean(w) / s[:, 0] for w in (26, 52)]
            X += [np.nanstd(y[:, t - 25: t + 1], 1) / s[:, 0], np.nanmean(y[:, t - 12: t + 1] == 0, 1),
                  ly / s[:, 0], ly / np.maximum(lyb, 0.1),
                  (self.dept_sales[:, t - 3: t + 1].mean(1) / self.dept_sales[:, t - 51: t + 1].mean(1))[dep],
                  np.isfinite(p.y[:, : t + 1]).sum(1), p.censored[:, t - 3: t + 1].sum(1)]
        return np.column_stack(X + [np.repeat(self.C[None, t + h], len(y), 0)])


def rows(f, last, first):
    """Toutes les paires (origine, horizon) dont la cible est connue à la semaine `last`."""
    X, y, b, o, hh = [], [], [], [], []
    for t in range(max(first, 65), last):
        for h in range(1, HORIZON + 1):
            if t + h <= last:
                tgt = f.target[:, t + h]
                ok = np.isfinite(tgt) & np.isfinite(f.base(t))
                X.append(f.at(t, h)[ok].astype(np.float32)); y.append(tgt[ok]); b.append(f.base(t)[ok])
                o.append(np.full(ok.sum(), t)); hh.append(np.full(ok.sum(), h))
    return [np.concatenate(v) for v in (X, y, b, o, hh)]


def train(f, last, params=PARAMS, rounds=ROUNDS):
    X, y, b, o, h = rows(f, last, last - HISTORY)
    ds = lambda i: lgb.Dataset(X[i], y[i], init_score=b[i], feature_name=f.names, categorical_feature=["dept"],
                               free_raw_data=False)
    full = lgb.train(params, ds(np.arange(len(y))), rounds)
    # Dispersion estimée sur 13 semaines que le modèle auxiliaire n'a pas vues.
    cut = last - 13
    aux = lgb.train(params, ds(np.where(o + h <= cut)[0]), rounds)
    R = []
    for t in range(cut, last):
        disp = moment_dispersion(f.target[:, t - 51: t + 1])
        for hh in range(1, HORIZON + 1):
            if t + hh <= last:
                m = np.exp(aux.predict(f.at(t, hh), raw_score=True) + f.base(t))
                R.append((f.target[:, t + hh], np.maximum(m, 0.02), disp, np.full(len(m), hh)))
    return full, fit_dispersion(*(np.concatenate(c) for c in zip(*R)))


def forecast(p, keep_last=None):
    f, O = Features(p), list(ORIGINS)
    m, a = (np.zeros((len(p.items), len(O), HORIZON)) for _ in range(2))
    for k, t in enumerate(O):
        if k % REFIT_EVERY == 0:
            model, theta = train(f, t)
        disp = moment_dispersion(f.target[:, t - 51: t + 1])
        for h in range(1, HORIZON + 1):
            m[:, k, h - 1] = np.maximum(np.exp(model.predict(f.at(t, h), raw_score=True) + f.base(t)), 0.02)
            a[:, k, h - 1] = apply_dispersion(theta, m[:, k, h - 1], disp, h)
    if keep_last is not None:
        model.save_model(keep_last)
    return "nb", m, a
