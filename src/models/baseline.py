"""La règle simple : moyenne des dernières semaines."""
import numpy as np

from ..config import HORIZON, ORIGINS, REFIT_EVERY
from ..data import clean_sales
from ..dist import apply_dispersion, fit_dispersion, moment_dispersion


def forecast(p, window=8):
    y = clean_sales(p)
    yt = np.where(p.censored, np.nan, p.y)
    level = lambda t: np.maximum(np.nanmean(y[:, t - window + 1: t + 1], 1), 0.05)
    n, O = len(y), list(ORIGINS)
    m, a = np.zeros((n, len(O), HORIZON)), np.zeros((n, len(O), HORIZON))
    for k, t in enumerate(O):
        m[:, k] = level(t)[:, None]
        if k % REFIT_EVERY == 0:
            rows = [(yt[:, s + h], level(s), moment_dispersion(yt[:, s - 51: s + 1]), np.full(n, h))
                    for s in range(t - 26, t) for h in range(1, HORIZON + 1) if s + h <= t]
            theta = fit_dispersion(*(np.concatenate(c) for c in zip(*rows)))
        d = moment_dispersion(yt[:, t - 51: t + 1])
        for h in range(HORIZON):
            a[:, k, h] = apply_dispersion(theta, m[:, k, h], d, h + 1)
    return "nb", m, a
