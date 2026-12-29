"""Suivi hebdomadaire : les fourchettes tiennent-elles encore, et le modèle penche-t-il d'un côté ?

Deux signaux par semaine, calculés sur la prévision à une semaine :
  - la couverture : part des ventes dans la fourchette à 90 % ;
  - le biais : rang moyen des ventes dans la loi prévue (0,5 = sans biais).
Les produits bougent ensemble (fête, météo) : les seuils viennent donc de la variation d'une semaine à
l'autre pendant la validation, pas d'une formule qui supposerait les produits indépendants.
"""
import numpy as np
import pandas as pd


def weekly(pits):
    """pits[produit, semaine] : rangs après correction."""
    ok = np.isfinite(pits)
    cover = np.where(ok, np.abs(pits - 0.5) <= 0.45, 0).sum(0) / ok.sum(0)
    return pd.DataFrame(dict(coverage=cover, rank=np.nanmean(pits, 0)))


def limits(reference: pd.DataFrame, k=3):
    return {c: (reference[c].mean() - k * reference[c].std(), reference[c].mean() + k * reference[c].std())
            for c in ("coverage", "rank")}


def alerts(df, lim):
    out = df.copy()
    out["alert"] = [", ".join(n for c, n in (("coverage", "fourchette"), ("rank", "biais"))
                              if not lim[c][0] <= r[c] <= lim[c][1]) for _, r in df.iterrows()]
    return out
