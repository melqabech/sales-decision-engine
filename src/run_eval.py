"""Évaluation complète : python -m src.run_eval validation | test

La validation compare tout et fixe le système retenu. Le test ne fait que mesurer.
"""
import json
import sys
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import BASE_COSTS, FIRST_TEST, FIRST_VAL, PROC, REPORTS, TABLES
from .data import clean_sales, load
from .evaluation import (O, PERIODS, Decider, Forecasts, oracle, paired_gain, score, simulate, summary, tune_rule)
from .monitoring import alerts, limits, weekly

MODELS = ["baseline", "sarimax", "bayes", "lgbm", "deepar", "lgbm+deepar"]
CHOICE = REPORTS / "choice.json"
SHEET, CLASSIC = ("excel", "excel_eoq"), ("cible", "sS")      # règle de tableur ; règles classiques avec un modèle


def main(period):
    warnings.simplefilter("ignore", RuntimeWarning)
    p = load()
    first, last = PERIODS[period]
    demand = np.nan_to_num(p.y[:, first:last])
    F = {m: Forecasts(m, p) for m in MODELS}
    if period == "validation":
        tuned = {m: tune_rule(F[m], CLASSIC)[0] for m in MODELS}
        tuned["tableur"], curve = tune_rule(F["baseline"], SHEET)
        print(tuned, flush=True)
    else:
        choice = json.loads(CHOICE.read_text())
        tuned = choice["tuned_rules"]
    sheet_rule, safety = tuned["tableur"]
    pd.DataFrame([score(F[m], period)[0] for m in MODELS]).to_csv(TABLES / f"forecast_{period}.csv", index=False)

    runs = {("tableur", "règle"): simulate(F["baseline"], sheet_rule, period=period, safety=safety),
            ("tableur", "règle non réglée"): simulate(F["baseline"], "excel", period=period)}
    for m in MODELS:
        runs[m, "règle"] = simulate(F[m], tuned[m][0], period=period, safety=tuned[m][1])
        runs[m, "dp"] = simulate(F[m], "dp", period=period)
    ref = runs["tableur", "règle"]
    rows = []
    for (m, rule), r in {**runs, ("ventes futures connues", "dp"): oracle(F["baseline"], period=period)}.items():
        g = paired_gain(ref, r)
        rows.append(dict(model=m, rule=rule, **summary(r, demand), gain=g[0], gain_low=g[1], gain_high=g[2]))
    D = pd.DataFrame(rows)
    D.to_csv(TABLES / f"decisions_{period}.csv", index=False)
    print(D.round(3).to_string(), flush=True)

    if period == "validation":
        # Règle fixée avant le test : on part du modèle seul le moins coûteux ; le réseau de neurones n'est ajouté
        # que si l'économie est nette, c'est-à-dire si tout l'intervalle à 95 % est au-dessus de zéro.
        dp = D[D.rule == "dp"].set_index("model").cost
        best = dp[[m for m in MODELS if "+" not in m]].idxmin()
        g = paired_gain(runs[best, "dp"], runs["lgbm+deepar", "dp"])
        system = "lgbm+deepar" if g[1] > 0 else best
        CHOICE.write_text(json.dumps(dict(system=system, tuned_rules=tuned, sheet_curve={f"{r} {a}": v for (r, a), v in curve.items()},
                                          gain_with_lstm=dict(zip(("gain", "low", "high"), g))), indent=1))
        print("retenu :", system, "| apport du réseau :", g)
        return
    system = choice["system"]
    pairs = [("lgbm", "dp", "lgbm+deepar", "dp"), ("lgbm", "dp", "deepar", "dp"), ("baseline", "dp", system, "dp"), (system, "règle", system, "dp"),
             ("tableur", "règle", system, "règle")]
    pd.DataFrame([dict(a=f"{a}/{ra}", b=f"{b}/{rb}", **dict(zip(("gain", "low", "high"), paired_gain(runs[a, ra], runs[b, rb]))))
                  for a, ra, b, rb in pairs]).to_csv(TABLES / "paired_test.csv", index=False)

    # Hypothèses de coût : une seule change à la fois.
    grid = {"base": BASE_COSTS, "marge 20 %": replace(BASE_COSTS, margin=.2), "marge 40 %": replace(BASE_COSTS, margin=.4),
            "stock deux fois moins cher": replace(BASE_COSTS, holding_food=.02, holding_other=.005),
            "stock deux fois plus cher": replace(BASE_COSTS, holding_food=.08, holding_other=.02),
            "ligne de commande gratuite": replace(BASE_COSTS, order_line=0.0),
            "ligne de commande à 2 $": replace(BASE_COSTS, order_line=2.0),
            "rupture pénalisée (+20 % du prix)": replace(BASE_COSTS, goodwill=.2)}
    rows = []
    for name, c in grid.items():
        rule, s = tune_rule(F["baseline"], SHEET, c)[0]       # la règle simple est réglée à nouveau pour chaque hypothèse
        a, b = simulate(F["baseline"], rule, c, period, safety=s), simulate(F[system], "dp", c, period)
        g = paired_gain(a, b)
        rows.append(dict(hypothesis=name, rule=rule, safety=s, rule_cost=a["cost"].sum(), system_cost=b["cost"].sum(), gain=g[0], low=g[1], high=g[2]))
    pd.DataFrame(rows).to_csv(TABLES / "sensitivity_test.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(), flush=True)

    # Ruptures cachées : on remplace les zéros suspects par la vente habituelle.
    y2 = clean_sales(p)[:, first:last]
    a, b = simulate(F["baseline"], sheet_rule, period=period, demand=y2, safety=safety), simulate(F[system], "dp", period=period, demand=y2)
    hidden = paired_gain(a, b)

    # Budget d'achat hebdomadaire limité : part de la dépense moyenne du système sans limite.
    free = runs[system, "dp"]
    spend = (free["order"] * free["buy"][:, None]).sum(0).mean()
    rows = []
    for share in (1.0, .9, .8, .7, .6):
        a = simulate(F["baseline"], sheet_rule, period=period, budget=share * spend, safety=safety)
        b = simulate(F[system], "dp", period=period, budget=share * spend)
        r = simulate(F[system], tuned[system][0], period=period, budget=share * spend, safety=tuned[system][1])
        g, o = paired_gain(a, b), paired_gain(r, b)
        rows.append(dict(budget_share=share, budget=share * spend, rule_cost=a["cost"].sum(), model_rule_cost=r["cost"].sum(),
                         system_cost=b["cost"].sum(), gain=g[0], low=g[1], high=g[2],
                         optim_gain=o[0], optim_low=o[1], optim_high=o[2], value_of_dollar=b["shadow"].mean(), weeks_binding=int((b["shadow"] > 0).sum())))
    pd.DataFrame(rows).to_csv(TABLES / "budget_test.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(), flush=True)

    # Suivi : limites fixées sur la validation, alertes sur le test.
    fc, rng = F[system], np.random.default_rng(0)
    from .dist import pit
    ranks = lambda f0, l0: np.stack([pit(fc.calibrated(k)[:, 0], fc.target[:, k, 0], fc.unit, rng)
                                     for k in np.where((O >= f0 - 1) & (O < l0 - 1))[0]], 1)
    lim = limits(weekly(ranks(FIRST_VAL, FIRST_TEST)))
    W = alerts(weekly(ranks(first, last)), lim)
    W.insert(0, "week", p.weeks.start_date.iloc[first:last].dt.date.astype(str).to_numpy())
    W.to_csv(TABLES / "monitoring_test.csv", index=False)

    # État de l'application : dernière décision du test.
    k = len(O) - 1
    d = Decider(fc, "dp", BASE_COSTS, period)
    stock = free["left"][:, -2] + free["order"][:, -2]
    np.savez_compressed(PROC / "state.npz", items=p.items.astype(str), dept=np.array(p.depts)[p.dept].astype(str),
                        F=fc.calibrated(k).astype(np.float32), stock=stock, price=p.price[:, O[k]], unit=fc.unit, food=p.food,
                        week=str(p.weeks.start_date.iloc[O[k]].date()))
    np.savez_compressed(PROC / "weekly_costs.npz", rule=ref["cost"].sum(0), system=free["cost"].sum(0))
    dept = pd.DataFrame(dict(dept=np.array(p.depts)[p.dept], rule=ref["cost"].sum(1), system=free["cost"].sum(1),
                             sales=(demand * free["price"][:, None]).sum(1))).groupby("dept").sum()
    dept["gain"] = 1 - dept.system / dept.rule
    dept.to_csv(TABLES / "by_dept_test.csv")
    (REPORTS / "results.json").write_text(json.dumps(dict(
        system=system, products=len(p.items), units_sold=float(demand.sum()), revenue=float((demand * free["price"][:, None]).sum()),
        hidden_stockouts=dict(zip(("gain", "low", "high"), hidden)), alerts=int((W.alert != "").sum()), monitoring_limits=lim), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
