"""Le prix veut-il dire la même chose dans chaque magasin ? python -m tools.check_stores

Pour chaque magasin : quand un produit y est moins cher que chez les voisins du même État, combien s'en vend-il
par rapport à son habitude ? Autour de 1 : normal. Loin sous 1 : le prix bas signale une fin de stock.
"""
import numpy as np
import pandas as pd

from src import elasticity
from src.config import N_WEEKS, TABLES

elasticity.EXCLUDED_STORES = ()

if __name__ == "__main__":
    volume = np.nansum(elasticity.cube(last_week=N_WEEKS)[0][:, :, -52:], (0, 2))      # dernière année disponible
    y, lp, _, _, _, stores = elasticity.cube()
    usual = np.nanmean(y, 2, keepdims=True).repeat(y.shape[2], 2)
    rows = []
    for s, name in enumerate(stores):
        peers = [k for k, o in enumerate(stores) if k != s and o[:2] == name[:2]]
        cheaper = (lp[:, s] - np.nanmedian(lp[:, peers], 1) < -.03) & np.isfinite(y[:, s])
        rows.append(dict(store=name, last_year_units=int(volume[s]), cheaper_share=cheaper.mean(),
                         sales_vs_usual=np.nansum(y[:, s][cheaper]) / np.nansum(usual[:, s][cheaper])))
    d = pd.DataFrame(rows).sort_values("last_year_units", ascending=False)
    d.to_csv(TABLES / "store_check.csv", index=False)
    print(d.round(3).to_string(index=False))
