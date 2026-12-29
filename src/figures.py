"""Figures du README, à partir des tableaux de reports/tables : python -m src.figures"""
import json

import matplotlib
import numpy as np
import pandas as pd

from .config import FIGURES, REPORTS, TABLES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "ytick.left": False,
                     "xtick.bottom": False, "savefig.dpi": 170, "savefig.bbox": "tight"})
NAMES = {"baseline": "Moyenne 8 semaines", "sarimax": "SARIMAX", "bayes": "Bayésien hiérarchique", "lgbm": "LightGBM",
         "deepar": "Réseau LSTM", "lgbm+deepar": "LightGBM + LSTM"}
DEPT = {"FOODS": "Alimentaire", "HOBBIES": "Loisirs", "HOUSEHOLD": "Maison"}
dept_name = lambda d: f"{DEPT[d.rsplit('_', 1)[0]]} {d[-1]}"
fr = lambda x, d=0: f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def save(fig, name):
    for ax in fig.axes:                      # virgule décimale sur les axes chiffrés
        if type(ax.xaxis.get_major_formatter()).__name__ == "ScalarFormatter":
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)


def costs(D, system):
    rows = [("tableur", "règle", "Règle de tableur (moyenne 8 semaines)"), ("baseline", "dp", "Même moyenne, commandes optimisées"),
            (system, "règle", f"{NAMES[system]}, règle classique"), (system, "dp", f"{NAMES[system]}, commandes optimisées"),
            ("ventes futures connues", "dp", "Plancher : ventes futures connues")]
    d = D.set_index(["model", "rule"])
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, (m, r, label) in enumerate(rows):
        left = 0
        for k, c, n in (("short", BLUE, "Ventes perdues"), ("hold", ORANGE, "Stock"), ("line", AQUA, "Passage des commandes")):
            v = d.loc[(m, r), k] / 1000
            ax.barh(i, v, left=left, color=c, height=.55, edgecolor="white", linewidth=1.5, label=n if i == 0 else None)
            left += v
        ax.text(left + 4, i, f"{fr(left)} k$", va="center", color=INK)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Coût sur l'année de test, en milliers de dollars (hypothèses de coût)")
    ax.set_title("L'économie vient surtout de la prévision", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9, borderaxespad=.2)
    save(fig, "01_cout_des_decisions.png")


def precision_vs_cost(S, D):
    m = list(NAMES)
    s, d = S.set_index("model").crps, D[D.rule == "dp"].set_index("model")
    m = sorted(m, key=lambda k: s[k])
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True)
    y = np.arange(len(m))
    ax[0].barh(y, [s[k] * 100 for k in m], color=BLUE, height=.55)
    for i, k in enumerate(m):
        ax[0].text(s[k] * 100 + .4, i, fr(s[k] * 100, 1), va="center")
        g, lo, hi = d.loc[k, ["gain", "gain_low", "gain_high"]] * 100
        ax[1].plot([lo, hi], [i, i], color=BLUE, lw=2, solid_capstyle="round"); ax[1].plot(g, i, "o", ms=8, color=BLUE, mec="white", mew=1.5)
        ax[1].text(hi + .8, i, f"{fr(g, 1)} %", va="center", bbox=dict(fc="white", ec="none", pad=1))
    ax[0].set_yticks(y, [NAMES[k] for k in m]); ax[0].invert_yaxis()
    ax[0].set_title("Erreur de prévision"); ax[0].set_xlabel("CRPS, en % des ventes en valeur (plus bas = mieux)")
    ax[1].set_title("Économie sur la règle de tableur"); ax[1].set_xlabel("% du coût, intervalle à 95 %"); ax[1].axvline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax[1].margins(x=.15)
    for a in ax: a.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, "02_precision_et_cout.png")


def elasticity(E):
    specs = list(E.spec.unique())
    pick = [(specs[1], ORANGE, "Même produit, même magasin (approche courante)"), (specs[3], BLUE, "Même produit, même semaine, entre magasins (retenue)")]
    depts = sorted(E.dept.unique())
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    for off, (s, c, n) in zip((-.17, .17), pick):
        d = E[E.spec == s].set_index("dept").loc[depts]
        y = np.arange(len(depts)) + off
        ax.hlines(y, d.elasticity - 1.96 * d.se, d.elasticity + 1.96 * d.se, color=c, lw=2)
        ax.plot(d.elasticity, y, "o", ms=8, color=c, mec="white", mew=1.5, label=n)
    ax.axvline(0, color=MUTED, lw=1); ax.axvline(-1 / .3, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(-1 / .3 + .05, -.72, "Seuil où une baisse de prix rapporte\n(marge de 30 %) : −3,3", color=MUTED, fontsize=9, va="top")
    ax.set_yticks(range(len(depts)), [dept_name(d) for d in depts]); ax.set_ylim(len(depts) - .4, -.8); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Élasticité : variation des ventes en % quand le prix monte de 1 %, intervalle à 95 %")
    ax.set_title("Baisser le prix ne rapporte dans aucun rayon", pad=40)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9, borderaxespad=.2)
    save(fig, "03_effet_du_prix.png")


def calibration(S):
    d = S.set_index("model").loc[list(NAMES)]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.hlines(y, d.cover90_raw * 100, d.cover90 * 100, color=GRID, lw=2)
    ax.plot(d.cover90_raw * 100, y, "o", ms=8, color=ORANGE, mec="white", mew=1.5, label="Avant correction")
    ax.plot(d.cover90 * 100, y, "o", ms=8, color=BLUE, mec="white", mew=1.5, label="Après correction")
    ax.axvline(90, color=MUTED, lw=1.5, ls=(0, (6, 4))); ax.set_yticks(y, [NAMES[k] for k in d.index]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Part des ventes réelles dans la fourchette à 90 % (promesse : 90 %)"); ax.set_title("Les fourchettes tiennent leur promesse, la correction change peu", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, borderaxespad=.2)
    save(fig, "04_fourchettes.png")


def sensitivity(T):
    y = np.arange(len(T))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hlines(y, T.low * 100, T.high * 100, color=BLUE, lw=2); ax.plot(T.gain * 100, y, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    for i, r in T.iterrows(): ax.text(r.high * 100 + .6, i, f"{fr(r.gain * 100, 1)} %", va="center")
    ax.set_yticks(y, ["Hypothèses de base"] + [h.capitalize() for h in T.hypothesis[1:]]); ax.invert_yaxis(); ax.set_xlim(left=min(0, T.low.min() * 100 - 1)); ax.margins(x=.12)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Économie par rapport à la règle de tableur réglée pour la même hypothèse, intervalle à 95 %")
    ax.set_title("L'économie selon les hypothèses de coût"); save(fig, "05_hypotheses.png")


def budget(B, P):
    free = P[P.a.str.endswith("/règle") & (P.a.str.split("/").str[0] == P.b.str.split("/").str[0])].iloc[0]
    rows = [("Sans limite", free.gain, free.low, free.high)] + [
        (f"Budget à {r.budget_share * 100:.0f} %", r.optim_gain, r.optim_low, r.optim_high) for r in B.itertuples()]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 2.9))
    for i, (_, g, lo, hi) in enumerate(rows):
        ax.plot([lo * 100, hi * 100], [i, i], color=BLUE, lw=2); ax.plot(g * 100, i, "o", ms=8, color=BLUE, mec="white", mew=1.5)
        ax.text(hi * 100 + .8, i, f"{fr(g * 100, 1)} %", va="center", bbox=dict(fc="white", ec="none", pad=1))
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (6, 4))); ax.set_yticks(y, [r[0] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.margins(x=.12); ax.set_xlabel("Coût évité par l'optimisation seule, à prévision égale (100 % = dépense habituelle), intervalle à 95 %")
    ax.set_title("L'optimisation paie quand le budget manque"); save(fig, "07_budget.png")


def monitoring(W, lim):
    x = pd.to_datetime(W.week)
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.axhspan(lim["coverage"][0] * 100, min(lim["coverage"][1], 1) * 100, color=BLUE, alpha=.08, lw=0)
    ax.axhline(90, color=MUTED, lw=1.5, ls=(0, (6, 4))); ax.plot(x, W.coverage * 100, color=BLUE, lw=2)
    a = W.alert.fillna("") != ""
    ax.plot(x[a], W.coverage[a] * 100, "o", ms=8, color=ORANGE, mec="white", mew=1.5, label="Semaine en alerte (fourchette ou biais)")
    if a.any(): ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_ylabel("% dans la fourchette"); ax.set_title("Suivi de la fourchette à 90 % (bande : limites de la validation)")
    save(fig, "06_suivi.png")


def main():
    res = json.loads((REPORTS / "results.json").read_text())
    S, D = pd.read_csv(TABLES / "forecast_test.csv"), pd.read_csv(TABLES / "decisions_test.csv")
    costs(D, res["system"]); precision_vs_cost(S, D); elasticity(pd.read_csv(TABLES / "elasticity_specs.csv")); calibration(S)
    sensitivity(pd.read_csv(TABLES / "sensitivity_test.csv")); monitoring(pd.read_csv(TABLES / "monitoring_test.csv"), res["monitoring_limits"])
    budget(pd.read_csv(TABLES / "budget_test.csv"), pd.read_csv(TABLES / "paired_test.csv"))


if __name__ == "__main__":
    main()
