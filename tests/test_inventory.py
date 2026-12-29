import numpy as np
from scipy.stats import poisson

from src.config import Costs
from src.inventory import allocate, cost_arrays, dp_action_costs, replay

S = 96


def brute_force(pmf, stock, short, hold, line, periods, qmax):
    """Même problème résolu par récursion directe, sans aucune astuce de calcul."""
    D = np.arange(len(pmf))

    def value(i, h):
        if h == periods:
            return 0.0
        base = (pmf * (np.maximum(i - D, 0) * hold + np.maximum(D - i, 0) * short)).sum()
        return base + min((line if q else 0) + sum(pr * value(max(i - d, 0) + q, h + 1) for d, pr in enumerate(pmf))
                          for q in range(qmax))
    base = (pmf * (np.maximum(stock - D, 0) * hold + np.maximum(D - stock, 0) * short)).sum()
    return np.array([base + (line if q else 0) + sum(pr * value(max(stock - d, 0) + q, 1) for d, pr in enumerate(pmf))
                     for q in range(qmax)])


def test_dp_equals_brute_force():
    f = np.array([.3, .4, .2, .1])
    full = np.zeros((1, 4, S)); full[0, :, :4] = f
    c = cost_arrays(Costs(margin=.4, holding_other=.05, order_line=.3), np.array([2.0]), np.array([False]))
    for stock in range(4):
        Q = dp_action_costs(full, np.array([stock]), c, np.ones(1, int), periods=3, max_order=5)[0]
        np.testing.assert_allclose(Q, brute_force(f, stock, c.short[0], c.hold[0], .3, 3, 5), atol=1e-5)


def test_more_stock_means_smaller_order():
    f = np.repeat(poisson.pmf(np.arange(S), 5)[None, None], 4, 1).repeat(20, 0)
    c = cost_arrays(Costs(), np.full(20, 3.0), np.ones(20, bool))
    q = dp_action_costs(f, np.arange(20), c, np.ones(20, int)).argmin(1)
    assert (np.diff(q) <= 0).all() and q[0] > 0 and q[-1] == 0


def test_budget_is_respected():
    rng = np.random.default_rng(0)
    f = np.stack([np.repeat(poisson.pmf(np.arange(S), m)[None], 4, 0) for m in rng.uniform(1, 9, 50)])
    c, buy = cost_arrays(Costs(), np.full(50, 3.0), np.ones(50, bool)), np.full(50, 2.1)
    Q = dp_action_costs(f, np.full(50, 3), c, np.ones(50, int))
    free, _ = allocate(Q, buy)
    q, lam = allocate(Q, buy, budget=.6 * (free * buy).sum())
    assert (q * buy).sum() <= .6 * (free * buy).sum() and lam > 0


def test_replay_conserves_units():
    rng = np.random.default_rng(1)
    d = rng.poisson(4, (30, 20)).astype(float)
    c = cost_arrays(Costs(), np.ones(30), np.ones(30, bool))
    r = replay(d, np.full(30, 8.0), lambda k, s: np.maximum(8 - s, 0).astype(int), c, np.ones(30, int))
    sold = d - r["short"]
    np.testing.assert_allclose(8 + r["order"][:, :-1].sum(1), sold.sum(1) + r["left"][:, -1])
    assert (sold >= 0).all() and (r["left"] >= 0).all()
