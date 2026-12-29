"""« Et si… ? » : applique un scénario aux lois prévues et recalcule les commandes. Aucun LLM ici."""
import json
from dataclasses import asdict, dataclass, replace

import numpy as np

from .config import BASE_COSTS, PROC, ROOT
from .inventory import allocate, cost_arrays, dp_action_costs

STATE = PROC / "state.npz"
PRICE_RANGE = (-0.30, 0.30)     # au-delà, M5 contient trop peu d'exemples


@dataclass(frozen=True)
class Scenario:
    target: str = "ALL"                   # ALL, un rayon (FOODS_3), une famille (FOODS) ou un produit (FOODS_3_090)
    price_pct: float = 0.0                # -10 = baisse de 10 %
    demand_pct: float = 0.0               # choc de demande, hors prix
    budget_pct: float = 0.0               # variation du budget d'achat de la semaine ; 0 = sans limite
    margin: float | None = None           # marge brute, en % du prix
    order_line: float | None = None       # coût fixe par référence commandée, en dollars


def scale_pmf(F, ratio):
    """Multiplie la demande par `ratio` : F_nouvelle(y) = F(y / ratio), interpolée entre les cases."""
    S = F.shape[-1]
    j = (np.arange(S) + 0.5) / ratio[:, None] - 0.5          # bornes de cases, lues sur l'ancienne grille
    edges = np.concatenate([np.zeros_like(F[..., :1]), F], -1)      # répartition en -1, 0, 1...
    x = np.clip(j + 1, 0, S)
    lo = np.minimum(x.astype(int), S - 1)
    w = (x - lo)[:, None]
    lo = np.repeat(lo[:, None], F.shape[1], 1)
    G = np.take_along_axis(edges, lo, -1) * (1 - w) + np.take_along_axis(edges, lo + 1, -1) * w
    G[..., -1] = 1
    return np.diff(np.concatenate([np.zeros_like(G[..., :1]), G], -1), axis=-1).clip(0)


class Engine:
    def __init__(self, path=STATE):
        z = np.load(path, allow_pickle=False)
        self.items, self.dept, self.F = z["items"].astype(str), z["dept"].astype(str), z["F"].astype(np.float64)
        self.stock, self.price, self.unit, self.food = z["stock"], z["price"], z["unit"], z["food"]
        self.week = str(z["week"])
        self.elasticity = json.loads((ROOT / "reports" / "elasticity.json").read_text())

    def mask(self, target):
        t = target.upper()
        if t == "ALL":
            return np.ones(len(self.items), bool)
        m = (self.items == t) | (self.dept == t) | np.char.startswith(self.dept, t + "_")
        if not m.any():
            raise KeyError(f"Produit ou rayon inconnu : {target}")
        return m

    def _solve(self, s: Scenario, m, eps):
        costs = BASE_COSTS
        if s.margin is not None:
            costs = replace(costs, margin=s.margin / 100)
        if s.order_line is not None:
            costs = replace(costs, order_line=s.order_line)
        dp = np.where(m, s.price_pct / 100, 0.0)
        ratio = (1 + dp) ** eps * np.where(m, 1 + s.demand_pct / 100, 1.0)
        pmf = scale_pmf(self.F, ratio)
        buy = self.price * (1 - costs.margin)               # le coût d'achat ne bouge pas avec le prix de vente
        new_price = self.price * (1 + dp)
        c = cost_arrays(costs, self.price, self.food)
        c.short = np.maximum(new_price - buy, 0.01 * self.price)
        Q = dp_action_costs(pmf, self.stock, c, self.unit)
        q, lam = allocate(Q, self.unit * buy)
        if s.budget_pct:
            free = (allocate(dp_action_costs(scale_pmf(self.F, np.ones(len(m))), self.stock, c, self.unit),
                             self.unit * buy)[0] * self.unit * buy).sum()
            q, lam = allocate(Q, self.unit * buy, free * (1 + s.budget_pct / 100))
        demand = (pmf @ np.arange(pmf.shape[-1])).sum(1) * self.unit
        return dict(q=q * self.unit, demand=demand, revenue=demand * new_price, margin=demand * (new_price - buy),
                    spend=q * self.unit * buy, shadow=lam,
                    extra=Q[np.arange(len(q)), q] - Q.min(1))

    def run(self, s: Scenario):
        m = self.mask(s.target)
        if not PRICE_RANGE[0] <= s.price_pct / 100 <= PRICE_RANGE[1]:
            raise ValueError("Variation de prix hors de la plage observée dans les données (-30 % à +30 %).")
        if not -90 <= s.demand_pct <= 200 or not -90 <= s.budget_pct <= 200:
            raise ValueError("Variation hors des limites acceptées.")
        if s.margin is not None and not 1 <= s.margin <= 90:
            raise ValueError("La marge doit être comprise entre 1 et 90 %.")
        e = np.array([self.elasticity[d]["elasticity"] for d in self.dept])
        se = np.array([self.elasticity[d]["se"] for d in self.dept])
        base = self._solve(Scenario(), m, np.zeros(len(m)))       # aujourd'hui, avec les hypothèses de base
        new = self._solve(s, m, e)
        # Fourchette : de l'estimation la plus forte (même magasin) à la plus faible (entre magasins).
        strong = np.minimum(e - 1.96 * se, [self.elasticity[d]["within"] for d in self.dept])
        low, high = (self._solve(s, m, v) for v in (strong, e + 1.96 * se)) if s.price_pct else (new, new)
        tot = lambda r, k: float(r[k][m].sum())
        out = dict(scenario=asdict(s), week=self.week, products=int(m.sum()))
        for k in ("demand", "revenue", "margin", "spend"):
            out[k] = dict(before=tot(base, k), after=tot(new, k),
                          range=sorted([tot(low, k), tot(high, k)]))
        out["order_units"] = dict(before=int(base["q"][m].sum()), after=int(new["q"][m].sum()))
        out["order_lines"] = dict(before=int((base["q"][m] > 0).sum()), after=int((new["q"][m] > 0).sum()))
        out["extra_cost"] = float(new["extra"][m].sum())       # coût attendu dû au budget trop court
        out["budget_value"] = round(float(new["shadow"]), 3)
        d = np.unique(self.dept[m])
        out["elasticity"] = {k: self.elasticity[k] for k in d}
        i = np.where(m & (new["q"] != base["q"]))[0]
        top = i[np.argsort(-np.abs(new["q"][i] - base["q"][i]), kind="stable")[:10]]
        out["changes"] = [dict(item=str(self.items[j]), stock=int(self.stock[j]), before=int(base["q"][j]),
                               after=int(new["q"][j])) for j in top]
        return out
