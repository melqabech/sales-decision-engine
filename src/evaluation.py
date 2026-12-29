"""Qualité des prévisions, puis valeur en dollars des décisions, sur la même période."""
import numpy as np
import pandas as pd

from .config import BASE_COSTS, FIRST_TEST, FIRST_VAL, HORIZON, N_WEEKS, ORIGINS, PROC, SEED
from .data import clean_sales
from .dist import BINS, Recalibrator, cdf_grid, crps, pit, units
from .inventory import allocate, cost_arrays, dp_action_costs, replay, rule_order

O = np.array(list(ORIGINS))
PERIODS = {"validation": (FIRST_VAL, FIRST_TEST), "test": (FIRST_TEST, N_WEEKS)}


class Forecasts:
    """Lois prévues d'un modèle, brutes et corrigées, sur la grille commune.

    « lgbm+deepar » désigne le mélange des deux modèles : moyenne simple de leurs lois.
    """
    def __init__(self, name, p, proc=PROC):
        self.name, self.p, self.parts = name, p, []
        for one in name.split("+"):
            z = np.load(proc / f"fc_{one}.npz")
            self.parts.append((str(z["kind"]), z["a"], z["b"]))
        self.unit = units(p.y[:, FIRST_VAL - 52: FIRST_VAL])
        vol = np.nanmean(p.y[:, FIRST_VAL - 52: FIRST_VAL], 1)
        self.groups = p.food * 3 + np.digitize(vol, np.quantile(vol, [1 / 3, 2 / 3]))
        self.recal = Recalibrator(self.groups)
        target = np.where(p.censored, np.nan, p.y)
        self.target = np.stack([np.where(O + h < N_WEEKS, target[:, np.minimum(O + h, N_WEEKS - 1)], np.nan)
                                for h in range(1, HORIZON + 1)], -1)
        rng = np.random.default_rng(SEED)
        self.pits = np.stack([pit(self.raw(k), self.target[:, k], self.unit[:, None], rng)
                              for k in range(len(O))], 1)
        self._cache = {}

    def raw(self, k):
        u = np.repeat(self.unit[:, None], HORIZON, 1)
        return np.mean([cdf_grid(kind, a[:, k], b[:, k], u) for kind, a, b in self.parts], 0)

    def calibrated(self, k):
        if k not in self._cache:
            self._cache[k] = self.recal(self.raw(k), self.pits, k).astype(np.float32)
        return self._cache[k]


def pmf(F):
    return np.diff(np.concatenate([np.zeros_like(F[..., :1]), F], -1), axis=-1).clip(0)


def score(fc: Forecasts, period):
    first, last = PERIODS[period]
    ks = np.where((O >= first - 1) & (O < last - 1))[0]
    price = np.stack([fc.p.price[:, O[ks] + h] for h in range(1, HORIZON + 1)], -1)
    y = np.where(O[ks][None, :, None] + np.arange(1, HORIZON + 1) < last, fc.target[:, ks], np.nan)
    u = fc.unit[:, None]
    rng = np.random.default_rng(SEED)
    raw = np.stack([crps(fc.raw(k), y[:, i], u) for i, k in enumerate(ks)], 1)
    cal = np.stack([crps(fc.calibrated(k), y[:, i], u) for i, k in enumerate(ks)], 1)
    pc = np.stack([pit(fc.calibrated(k), y[:, i], u, rng) for i, k in enumerate(ks)], 1)
    pr = np.where(np.isfinite(y), fc.pits[:, ks], np.nan)
    inside = lambda q, c: np.nanmean(np.where(np.isfinite(q), np.abs(q - 0.5) <= c / 2, np.nan))
    den = np.nansum(price * y)
    return dict(model=fc.name, period=period,
                crps_raw=np.nansum(raw * price) / den, crps=np.nansum(cal * price) / den,
                cover90_raw=inside(pr, .9), cover90=inside(pc, .9), cover50_raw=inside(pr, .5), cover50=inside(pc, .5),
                **{f"crps_h{h + 1}": np.nansum((cal * price)[..., h]) / np.nansum((price * y)[..., h])
                   for h in range(HORIZON)}), (cal * price)


class Decider:
    """Politique = une prévision + une façon de commander."""
    def __init__(self, fc, rule, costs, period, budget=None, price=None, safety=1.0):
        self.fc, self.rule, self.budget, self.safety = fc, rule, budget, safety
        p = fc.p
        self.first = PERIODS[period][0]
        ref = p.price[:, self.first - 26: self.first].mean(1) if price is None else price
        self.price = np.where(np.isfinite(ref), ref, np.nanmedian(p.price, 1))
        self.c = cost_arrays(costs, self.price, p.food)
        self.buy = self.price * (1 - costs.margin)
        self.clean = clean_sales(p)
        self.shadow = []

    def cut(self, q):
        """Règle simple face à un budget trop court : la même coupe en pourcentage pour tous les produits."""
        spend = (q * self.fc.unit * self.buy).sum()
        return q if self.budget is None or spend <= self.budget else np.floor(q * self.budget / spend).astype(int)

    def __call__(self, k, stock):
        t = self.first + k - 1
        u = self.fc.unit
        if self.rule in ("excel", "excel_eoq"):          # ce qu'on ferait dans un tableur
            y = self.clean[:, t - 25: t + 1]
            m, sd = np.nanmean(y[:, -8:], 1), np.nan_to_num(np.nanstd(y, 1))
            return self.cut(rule_order(2 * m, self.safety * np.sqrt(2) * sd, m, stock, self.c, u, eoq=self.rule == "excel_eoq"))
        f = pmf(self.fc.calibrated(t - O[0]))
        if self.rule in ("cible", "sS"):                 # mêmes règles, nourries par la prévision du modèle
            j = np.arange(BINS)
            m = f @ j * u[:, None]
            v = f @ j**2 * u[:, None] ** 2 - m**2
            return self.cut(rule_order(m[:, 0] + m[:, 1], self.safety * np.sqrt(v[:, 0] + v[:, 1]), m.mean(1), stock,
                                       self.c, u, eoq=self.rule == "sS"))
        Q = dp_action_costs(f, stock, self.c, u)
        q, lam = allocate(Q, u * self.buy, self.budget)
        self.shadow.append(lam)
        return q


def tune_rule(fc, rules, costs=BASE_COSTS, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    """Règle classique au mieux : sa forme et son stock de sécurité sont choisis sur l'année de validation.

    Sans ce réglage, on comparerait l'optimisation à une règle volontairement mauvaise.
    """
    cost = {(r, a): simulate(fc, r, costs, safety=a)["cost"].sum() for r in rules for a in grid}
    return min(cost, key=cost.get), cost


def simulate(fc, rule, costs=BASE_COSTS, period="validation", budget=None, demand=None, safety=1.0):
    first, last = PERIODS[period]
    d = Decider(fc, rule, costs, period, budget, safety=safety)
    y = fc.p.y[:, first:last] if demand is None else demand
    start = np.ceil(2 * np.nanmean(d.clean[:, first - 8: first], 1))      # même stock de départ pour tous
    r = replay(np.nan_to_num(y), start, d, d.c, fc.unit)
    r["shadow"], r["price"], r["buy"] = np.array(d.shadow), d.price, d.buy
    return r


def oracle(fc, costs=BASE_COSTS, period="validation"):
    """Coût si l'on connaissait les ventes futures : plancher impossible à atteindre."""
    first, last = PERIODS[period]
    d = Decider(fc, "dp", costs, period)
    y = np.nan_to_num(fc.p.y)
    y = np.concatenate([y, np.repeat(y[:, -4:].mean(1, keepdims=True), 12, 1)], 1)
    u = fc.unit

    def decide(k, stock):
        j = np.minimum(np.ceil(y[:, first + k: first + k + 12] / u[:, None]), BINS - 1).astype(int)
        return dp_action_costs(np.eye(BINS, dtype=np.float32)[j], stock, d.c, u).argmin(1)
    start = np.ceil(2 * np.nanmean(d.clean[:, first - 8: first], 1))
    return replay(y[:, first:last], start, decide, d.c, u)


def summary(r, demand):
    lost = r["short"].sum()
    return dict(cost=r["cost"].sum(), short=r["cost_short"].sum(), hold=r["cost_hold"].sum(), line=r["cost_line"].sum(),
                service=1 - lost / np.nansum(demand), orders=r["line"].sum(), stock_units=r["left"].mean(1).sum())


def paired_gain(a, b, n_boot=2000, block=4, seed=SEED):
    """Économie de b par rapport à a, intervalle à 95 % : on retire au hasard produits et blocs de 4 semaines."""
    rng = np.random.default_rng(seed)
    A, B = a["cost"], b["cost"]
    n, T = A.shape
    cols = np.arange(T).reshape(-1, block)
    Ab, Bb = A[:, cols].sum(2), B[:, cols].sum(2)
    out = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        c = rng.integers(0, cols.shape[0], cols.shape[0])
        sa, sb = (w @ Ab)[c].sum(), (w @ Bb)[c].sum()
        out[i] = 1 - sb / sa
    return 1 - B.sum() / A.sum(), *np.quantile(out, [.025, .975])
