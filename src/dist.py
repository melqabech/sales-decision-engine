"""Lois de prévision : passage à une grille, correction des fourchettes, mesures de qualité.

Chaque modèle rend, par produit, origine et horizon, deux nombres :
  - "nb"  : moyenne et dispersion d'une binomiale négative (variance = m + a m^2) ;
  - "log" : moyenne et écart-type d'une loi normale sur log(1 + ventes).
Tout est ensuite ramené à une fonction de répartition sur la même grille.
"""
import numpy as np
from numba import njit, prange
from scipy.optimize import minimize
from scipy.special import gammaln, ndtr

from .config import CALIB_WINDOW

BINS = 96


def units(y_past, per_week=8):
    """Taille d'un lot par produit : une semaine moyenne occupe au plus `per_week` cases de la grille."""
    return np.maximum(1, np.ceil(np.nanmean(y_past, 1) / per_week)).astype(int)


@njit(parallel=True, cache=True)
def _nb_cdf(m, r, unit, bins):
    """Répartition binomiale négative aux bornes des lots, par récurrence sur les probabilités (en log)."""
    F = np.ones((len(m), bins))
    for i in prange(len(m)):
        lp, q, total, y = r[i] * np.log(r[i] / (r[i] + m[i])), np.log(m[i] / (r[i] + m[i])), 0.0, 0
        for j in range(bins - 1):
            edge = int(np.floor((j + 0.5) * unit[i] - 1e-9))
            while y <= edge:
                total += np.exp(lp)
                lp += np.log((y + r[i]) / (y + 1)) + q
                y += 1
            F[i, j] = min(total, 1.0)
    return F


def cdf_grid(kind, a, b, unit, bins=BINS):
    """P(ventes <= borne haute de la case j), j = 0..bins-1. Case j = ventes arrondies à j lots."""
    j = np.arange(bins)
    edge = np.floor((j + 0.5) * unit[..., None] - 1e-9)     # lot 1 : 0, 1, 2...
    a, b = np.asarray(a, float), np.asarray(b, float)
    if kind == "nb":
        u = np.broadcast_to(unit, a.shape).ravel()
        return _nb_cdf(np.maximum(a, 1e-6).ravel(), 1 / np.maximum(b, 1e-4).ravel(), u, bins).reshape(*a.shape, bins)
    F = ndtr((np.log1p(edge + 0.5) - a[..., None]) / b[..., None])
    F[..., -1] = 1.0
    return F


def nb_nll(y, m, a):
    r = 1 / a
    return -(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + m)) + y * np.log(m / (r + m)))


def moment_dispersion(y, floor=0.02):
    m, v = np.nanmean(y, 1), np.nanvar(y, 1)
    return np.nan_to_num(np.clip((v - m) / np.maximum(m, 0.05) ** 2, floor, 5), nan=0.5)


def fit_dispersion(y, m, disp_item, h):
    """log(a) = t0 + t1 log(m) + t2 log(dispersion passée du produit) + t3 h, par maximum de vraisemblance."""
    X = np.column_stack([np.ones_like(m), np.log(m), np.log(disp_item), h])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y, m = X[ok], y[ok], m[ok]
    f = lambda t: nb_nll(y, m, np.exp(np.clip(X @ t, -7, 3))).mean()
    return minimize(f, np.array([-1.5, 0, 0.3, 0.05]), method="L-BFGS-B").x


def apply_dispersion(theta, m, disp_item, h):
    return np.exp(np.clip(theta[0] + theta[1] * np.log(m) + theta[2] * np.log(disp_item) + theta[3] * h, -7, 3))


def pit(F, y, unit, rng):
    """Rang de la vente réelle dans la loi prévue, tiré au hasard dans la case (loi discrète)."""
    j = np.clip(np.floor(y / unit + 0.5), 0, F.shape[-1] - 1)
    ok = np.isfinite(j)
    ji = np.where(ok, j, 0).astype(int)
    hi = np.take_along_axis(F, ji[..., None], -1)[..., 0]
    lo = np.where(ji > 0, np.take_along_axis(F, np.maximum(ji - 1, 0)[..., None], -1)[..., 0], 0.0)
    return np.where(ok, lo + rng.random(y.shape) * (hi - lo), np.nan)


def crps(F, y, unit):
    """Score de la loi entière (même unité que les ventes ; plus bas = mieux)."""
    j = np.clip(np.floor(y / unit + 0.5), 0, F.shape[-1] - 1)
    step = np.arange(F.shape[-1]) >= np.where(np.isfinite(j), j, 0)[..., None]
    s = unit * ((F - step) ** 2).sum(-1)
    return np.where(np.isfinite(y), s, np.nan)


def quantile(F, q):
    return (F < q).sum(-1)


class Recalibrator:
    """Correction conforme de la loi entière : F'(y) = G(F(y)).

    G est la répartition des rangs observés sur les `window` dernières semaines connues à l'origine,
    par groupe de produits et par horizon. Si le modèle annonce 90 % et n'obtient que 82 %, G élargit.
    """
    def __init__(self, groups, window=CALIB_WINDOW, knots=200):
        self.groups, self.window = groups, window
        # Nœuds serrés dans les queues : un modèle trop sûr de lui y place beaucoup de ventes réelles.
        self.grid = np.concatenate([[0], ndtr(np.linspace(-6, 6, knots)), [1]])

    def maps(self, pits, k, h):
        """pits[produit, origine, horizon] ; à l'origine k, l'horizon h+1 n'est connu que jusqu'à k-h-1."""
        last = k - h - 1
        first = max(0, last - self.window + 1)
        out = {}
        for g in np.unique(self.groups):
            u = pits[self.groups == g, first:last + 1, h]
            u = np.sort(u[np.isfinite(u)])
            if len(u) < 200:
                out[g] = self.grid
            else:
                G = np.searchsorted(u, self.grid, side="right") / len(u)
                G[0], G[-1] = 0, 1
                out[g] = G
        return out

    def __call__(self, F, pits, k):
        out = np.empty_like(F)
        for h in range(F.shape[1]):
            for g, G in self.maps(pits, k, h).items():
                i = self.groups == g
                out[i, h] = np.interp(F[i, h], self.grid, G)
        out[..., -1] = 1.0
        return out
