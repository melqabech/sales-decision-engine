"""Un SARIMAX par produit, sur log(1 + ventes).

Une seule variable explicative : l'écart au prix habituel. La saison (termes de Fourier), les jours SNAP et les
fêtes ont été essayés sur 160 produits du magasin CA_3 : estimés produit par produit, sur trois ans, ils
augmentaient l'erreur de 16 %. L'ordre est choisi par AIC entre trois candidats. Paramètres réestimés tous les six mois ; entre deux
estimations, l'état est mis à jour chaque semaine par les récurrences du modèle.
"""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..config import HORIZON, ORIGINS
from ..data import clean_sales, reference_price

ORDERS = [(0, 1, 1), (1, 0, 1), (1, 0, 0)]
REFIT, HISTORY = 26, 156


def design(p):
    """Variables [produit, semaine, 1]."""
    return np.nan_to_num(np.log(p.price / reference_price(p.price)))[..., None]


def _fit(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    z, X = args
    ok = np.isfinite(z)
    s = np.argmax(ok)
    z, X = z[s:], X[s:]
    use = X.std(0) > 0.02          # un prix presque fixe ne permet pas d'estimer un effet
    best = None
    for order in ORDERS:
        d = order[1]
        Xo = X[:, use] if d else np.column_stack([np.ones(len(X)), X[:, use]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                r = SARIMAX(z, exog=Xo, order=order, concentrate_scale=True).fit(disp=0, maxiter=40, method="lbfgs")
            except Exception:
                continue
        if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
            par = dict(zip(r.param_names, r.params))
            coef = r.params[: Xo.shape[1]]
            b = np.zeros(X.shape[1])
            b[use] = coef if d else coef[1:]
            best = (r.aic, d, 0.0 if d else coef[0], b, par.get("ar.L1", 0.0), par.get("ma.L1", 0.0),
                    float(np.sqrt(r.scale)))
    if best is None:
        best = (0, 0, np.nanmean(z), np.zeros(X.shape[1]), 0.0, 0.0, np.nanstd(z) + 0.1)
    return best[1:]


def forecast(p, workers=4):
    z = np.log1p(clean_sales(p))
    X = design(p)
    n, O = len(z), list(ORIGINS)
    m, s = np.zeros((n, len(O), HORIZON)), np.zeros((n, len(O), HORIZON))
    with ProcessPoolExecutor(workers) as ex:
        for k0 in range(0, len(O), REFIT):
            t0 = O[k0]
            w = slice(max(0, t0 - HISTORY + 1), t0 + 1)
            fits = list(ex.map(_fit, [(z[i, w], X[i, w]) for i in range(n)], chunksize=20))
            d, c, b, phi, th, sig = (np.array(v) for v in zip(*fits))
            u = z - c[:, None] - np.einsum("itk,ik->it", X[:, : z.shape[1]], b)
            base = c[:, None] + np.einsum("itk,ik->it", X, b)
            level, prev, e = np.nanmean(u[:, w][:, :8], 1), np.zeros(n), np.zeros(n)
            level = np.where(np.isfinite(level), level, np.nanmean(u[:, w], 1))
            for t in range(w.start, min(O[-1], t0 + REFIT - 1) + 1):
                pred = np.where(d == 1, level, phi * prev + th * e)
                obs = np.isfinite(u[:, t])
                e = np.where(obs, u[:, t] - pred, 0.0)
                level = level + (1 + th) * e
                prev = np.where(obs, u[:, t], pred)
                if t >= t0:
                    k = k0 + t - t0
                    f, var = np.where(d == 1, level, phi * prev + th * e), np.ones(n)
                    psi = np.where(d == 1, 1 + th, phi + th)
                    for h in range(HORIZON):
                        m[:, k, h] = base[:, t + h + 1] + f
                        s[:, k, h] = sig * np.sqrt(var)
                        var = var + psi**2
                        psi = np.where(d == 1, psi, psi * phi)
                        f = np.where(d == 1, f, f * phi)
    return "log", m, np.maximum(s, 0.05)
