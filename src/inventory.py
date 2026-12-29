"""Décider combien commander, puis rejouer les décisions sur les ventes réelles.

Le calendrier d'une semaine t :
  1. fin de semaine t : on compte le stock et on passe commande ;
  2. la commande arrive une semaine plus tard, au début de la semaine t+2 ;
  3. la commande passée en t-1 arrive au début de la semaine t+1.
Le stock disponible I au début de t+1 est donc connu au moment de décider : c'est l'état du problème.
Une vente manquée est perdue (le client n'attend pas).
"""
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.stats import norm

from .config import Costs


@dataclass
class CostArrays:
    short: np.ndarray     # dollars par unité demandée et absente
    hold: np.ndarray      # dollars par unité restante en fin de semaine
    line: float           # dollars par référence commandée


def cost_arrays(costs: Costs, price, food):
    return CostArrays(price * (costs.margin + costs.goodwill),
                      price * np.where(food, costs.holding_food, costs.holding_other), costs.order_line)


@njit(parallel=True, cache=True)
def _solve(pmf, start, short, hold, line, periods, max_order):
    n, H, S = pmf.shape
    Q = np.empty((n, max_order))
    for i in prange(n):
        V, C, now = np.zeros(S), np.zeros(S + 1), np.zeros((H, S))
        cdf = np.zeros((H, S + 1))
        for h in range(H):
            mean = 0.0
            for d in range(S):
                cdf[h, d + 1] = cdf[h, d] + pmf[i, h, d]
                mean += d * pmf[i, h, d]
            left = 0.0
            for I in range(S):                           # reste moyen E[(I - D)+], calculé de proche en proche
                if I > 0:
                    left += cdf[h, I]
                now[h, I] = hold[i] * left + short[i] * (mean - I + left)
        for step in range(periods - 1, -1, -1):
            h = min(step, H - 1)
            best = np.full((S), np.inf)
            for s in range(S):                           # s = I + q : une somme cumulée sert à tous les couples
                C[0] = 0.0
                for d in range(s + 1):
                    C[d + 1] = C[d] + pmf[i, h, d] * V[s - d]
                for q in range(min(max_order, s + 1)):
                    I = s - q
                    if step == 0 and I != start[i]:
                        continue
                    v = C[I] + (1 - cdf[h, I]) * V[q] + (line if q > 0 else 0.0)
                    if step == 0:
                        Q[i, q] = now[0, I] + v
                    elif v < best[I]:
                        best[I] = v
            if step > 0:
                V = now[h] + best
            else:
                for q in range(max_order):               # commande qui sortirait de la grille : interdite
                    if start[i] + q >= S:
                        Q[i, q] = 1e9
    return Q


def dp_action_costs(pmf, stock, c: CostArrays, unit, periods=10, max_order=48):
    """Programmation dynamique à horizon glissant.

    pmf[n, h, S] : lois prévues (en lots) pour les 4 prochaines semaines, la dernière étant prolongée.
    `max_order` = 48 lots, soit au moins six semaines de ventes moyennes.
    Renvoie Q[n, q] : coût attendu si l'on commande q lots maintenant et que l'on décide au mieux ensuite.

    Équation : V_h(I) = E[coût de la semaine] + min_q { fixe si q > 0 + E[V_{h+1}((I - D)+ + q)] }.
    """
    start = np.minimum(np.asarray(stock) // unit, pmf.shape[2] - 1).astype(np.int64)
    return _solve(np.asarray(pmf, np.float64), start, c.short * unit, c.hold * unit, float(c.line), periods, max_order)


def allocate(Q, unit_cost, budget=None):
    """Choisit q pour tous les produits sous un budget d'achat commun (relaxation lagrangienne).

    Le multiplicateur est la valeur d'un dollar de budget en plus : on le cherche par dichotomie.
    """
    q = Q.argmin(1)
    if budget is None or (q * unit_cost).sum() <= budget:
        return q, 0.0
    spend = np.arange(Q.shape[1])[None] * unit_cost[:, None]
    lo, hi = 0.0, 1.0
    while ((Q + hi * spend).argmin(1) * unit_cost).sum() > budget:
        hi *= 2
    for _ in range(30):
        mid = (lo + hi) / 2
        if ((Q + mid * spend).argmin(1) * unit_cost).sum() > budget:
            lo = mid
        else:
            hi = mid
    return (Q + hi * spend).argmin(1), hi


def rule_order(mean2, sd2, week_mean, stock, c: CostArrays, unit, eoq=True):
    """Règle de gestion classique : niveau cible = demande de deux semaines + stock de sécurité.

    Avec eoq=True on évite les petites commandes : on n'achète que sous le seuil s, et on remonte à s + lot
    économique de Wilson. C'est la règle (s, S) des manuels.
    """
    m = np.maximum(week_mean, 0.01)
    lot = np.sqrt(2 * c.line * m / c.hold) if eoq else 0.0
    cover = np.maximum(lot / m, 1.0)          # semaines entre deux commandes : le stock y reste d'autant plus longtemps
    z = norm.ppf(c.short / (c.short + c.hold * cover))
    s = mean2 + z * sd2
    want = np.where(stock < s, s + lot - stock, 0.0)
    return np.maximum(np.round(want / unit), 0).astype(int)


def replay(demand, start_stock, decide, c: CostArrays, unit):
    """Rejoue semaine par semaine. demand[n, T] ; decide(k, stock) renvoie les lots à commander.

    decide(k, ...) est appelé en fin de semaine k-1 ; la commande arrive au début de la semaine k+1.
    """
    n, T = demand.shape
    stock = start_stock.astype(float).copy()
    out = {x: np.zeros((n, T)) for x in ("order", "short", "left", "line")}
    for k in range(T):
        q = decide(k, stock) * unit
        d = demand[:, k]
        out["short"][:, k] = np.maximum(d - stock, 0)
        left = np.maximum(stock - d, 0)
        out["left"][:, k], out["order"][:, k], out["line"][:, k] = left, q, q > 0
        stock = left + q
    out["cost_short"] = out["short"] * c.short[:, None]
    out["cost_hold"] = out["left"] * c.hold[:, None]
    out["cost_line"] = out["line"] * c.line
    out["cost"] = out["cost_short"] + out["cost_hold"] + out["cost_line"]
    return out
