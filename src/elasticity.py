"""Effet du prix sur les ventes : cinq estimations, de la plus naïve à la plus crédible.

Un prix baisse souvent quand un produit se vend mal, ou pour une fête : comparer simplement prix et ventes
trompe. M5 donne mieux : le même produit, la même semaine, à des prix différents selon le magasin.
La comparaison entre magasins élimine tout ce qui touche le produit partout à la fois.

Modèle principal (Poisson à effets fixes, donc les zéros comptent) :
    E[ventes] = exp(b * log(prix) + produit x magasin + produit x semaine + magasin x rayon x semaine)
"""
import numpy as np
import pandas as pd

from .config import EXCLUDED_STORES, FIRST_TEST, N_WEEKS, PROC


def cube(proc=PROC, last_week=FIRST_TEST, first_week=0):
    """Tableaux [produit, magasin, semaine], arrêtés avant l'année de test."""
    df = pd.read_parquet(proc / "panel.parquet", columns=["item_id", "dept_id", "store_id", "week", "units", "price"])
    df = df[(df.week < last_week) & ~df.store_id.isin(EXCLUDED_STORES)]
    df = df[df.week >= first_week].assign(week=lambda d: d.week - first_week)
    items, stores = np.sort(df.item_id.unique()), np.sort(df.store_id.unique())
    shape = (len(items), len(stores), last_week - first_week)
    ix = (np.searchsorted(items, df.item_id), np.searchsorted(stores, df.store_id), df.week.to_numpy())
    y, lp = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32)
    y[ix], lp[ix] = df.units, np.log(df.price)
    y[np.isnan(lp)] = np.nan
    dept = df.drop_duplicates("item_id").set_index("item_id").dept_id.loc[items]
    return y, lp, dept.astype("category").cat.codes.to_numpy(), sorted(dept.unique()), items, stores


def _demean(x, w, fes, tol=1e-6, it=200):
    """Retire les effets fixes par projections alternées, pondérées par w. fes = axes de sommation."""
    for _ in range(it):
        before = x
        for axes in fes:
            x = x - (x * w).sum(axes, keepdims=True) / np.maximum(w.sum(axes, keepdims=True), 1e-12)
        if np.abs(x - before).max() < tol:
            break
    return x


# Dans un rayon, axes du cube : 0 produit, 1 magasin, 2 semaine.
SPECS = {
    "1. Comparaison brute": [(0, 1, 2)],
    "2. Même produit, même magasin": [(2,)],
    "3. + chocs de la semaine dans le magasin": [(2,), (0,)],
    "4. + même produit, même semaine, entre magasins": [(2,), (0,), (1,)],
}
MAIN = list(SPECS)[-1]


def ppml(y, X, fes, it=60, tol=1e-7):
    """Poisson à effets fixes par moindres carrés repondérés. Écarts-types groupés par produit."""
    ok = np.isfinite(y) & np.isfinite(X).all(-1)
    y = np.where(ok, y, 0.0).astype(np.float64)
    # Un groupe sans aucune vente n'informe pas sur b : on le retire (sinon son effet fixe part à -infini).
    for _ in range(5):
        for axes in fes:
            ok = ok & ((y * ok).sum(axes, keepdims=True) > 0)
    y = y * ok
    X = np.where(ok[..., None], X, 0.0).astype(np.float64)
    K = X.shape[-1]
    mu = np.where(ok, (y + y.sum() / ok.sum()) / 2, 0.0)
    eta = np.log(np.where(ok, mu, 1.0))
    dev = np.inf
    for _ in range(it):
        w = mu
        z = np.where(ok, eta + (y - mu) / np.where(ok, mu, 1.0), 0.0)
        zt = _demean(z, w, fes)
        Xt = np.stack([_demean(X[..., k], w, fes) for k in range(K)], -1)
        A = np.einsum("isw,iswk,iswl->kl", w, Xt, Xt)
        b = np.linalg.solve(A, np.einsum("isw,iswk,isw->k", w, Xt, zt))
        eta = np.where(ok, np.clip(z - (zt - Xt @ b), -20, 12), 0.0)
        mu = np.where(ok, np.exp(eta), 0.0)
        new = 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / np.where(mu > 0, mu, 1)), 0) - (y - mu)).sum()
        if abs(dev - new) < tol * abs(new):
            break
        dev = new
    score = np.einsum("iswk,isw->ik", Xt, y - mu)
    G = (np.abs(score).sum(1) > 0).sum()
    Ai = np.linalg.inv(A)
    V = Ai @ (score.T @ score) @ Ai * G / max(G - 1, 1)
    return b, np.sqrt(np.diag(V)), int(ok.sum())


def shift(x, k):
    """k > 0 : valeur dans k semaines ; k < 0 : valeur il y a k semaines."""
    out = np.full_like(x, np.nan)
    if k > 0:
        out[..., :-k] = x[..., k:]
    else:
        out[..., -k:] = x[..., :k]
    return out


def estimate(y, lp, dept, depts, what="specs"):
    rows = []
    for d, name in enumerate(depts):
        i = dept == d
        yy, x = y[i], lp[i][..., None]
        if what == "specs":
            jobs = [(s, x, f) for s, f in SPECS.items()]
        else:   # test d'anticipation : le prix de dans 4 semaines ne doit rien expliquer aujourd'hui
            lead = shift(lp[i], 4) - lp[i]
            lag = shift(lp[i], -4) - lp[i]
            jobs = [("avance et retard", np.stack([lp[i], lead, lag], -1), SPECS[MAIN])]
        for s, XX, f in jobs:
            b, se, n = ppml(yy, XX, f)
            row = dict(dept=name, spec=s, elasticity=b[0], se=se[0], n=n)
            if len(b) > 1:
                row |= dict(lead4=b[1], lead4_se=se[1], lag4=b[2], lag4_se=se[2])
            rows.append(row)
    return pd.DataFrame(rows)


def shrink(df):
    """Rapproche chaque rayon de la moyenne, d'autant plus que son estimation est imprécise.

    Modèle à effets aléatoires (DerSimonian-Laird). Sans cela, un rayon mal mesuré peut recevoir une élasticité
    positive, et le moteur annoncerait qu'une baisse de prix fait baisser les ventes.
    """
    b, v = df.elasticity.to_numpy(), df.se.to_numpy() ** 2
    w = 1 / v
    fixed = (w * b).sum() / w.sum()
    tau2 = max(0.0, ((w * (b - fixed) ** 2).sum() - (len(b) - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (v + tau2)
    mean, var_mean = (wr * b).sum() / wr.sum(), 1 / wr.sum()
    k = tau2 / (tau2 + v)
    out = df[["dept"]].copy()
    out["elasticity"] = k * b + (1 - k) * mean
    out["se"] = np.sqrt(k * v + (1 - k) ** 2 * var_mean)
    return out, float(mean), float(np.sqrt(var_mean)), float(np.sqrt(tau2))


def main():
    import json

    from .config import REPORTS, TABLES
    y, lp, dept, depts, _, _ = cube()
    specs = estimate(y, lp, dept, depts)
    specs.to_csv(TABLES / "elasticity_specs.csv", index=False)
    estimate(y, lp, dept, depts, "dyn").to_csv(TABLES / "elasticity_leads_lags.csv", index=False)
    s, mean, se, tau = shrink(specs[specs.spec == MAIN])
    # Borne haute de l'effet : comparaison dans un même magasin, gonflée par les promotions annoncées partout.
    s["within"] = specs[specs.spec == list(SPECS)[1]].elasticity.to_numpy()
    (REPORTS / "elasticity.json").write_text(json.dumps(s.set_index("dept").to_dict("index"), indent=1))
    # Contrôle : la même estimation sur l'année de test, qui n'a servi à rien d'autre ici.
    y, lp, dept, depts, _, _ = cube(last_week=N_WEEKS, first_week=FIRST_TEST)
    t = estimate(y, lp, dept, depts)
    t[t.spec.isin([list(SPECS)[1], MAIN])].to_csv(TABLES / "elasticity_test_year.csv", index=False)
    print(t[t.spec == MAIN].round(2).to_string())
    print(s.round(3), f"moyenne {mean:.2f} ({se:.2f}), écart entre rayons {tau:.2f}")


if __name__ == "__main__":
    main()
