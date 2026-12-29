"""Du M5 brut (jour) aux tableaux hebdomadaires [produit, semaine] utilisés partout."""
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from .config import FIRST_VAL, HORIZON, N_WEEKS, PROC, RAW, ROOT, STORE

# Événements qui déplacent les ventes d'une épicerie ; les autres sont trop rares ou sans effet attendu.
EVENTS = ["SuperBowl", "Easter", "MemorialDay", "IndependenceDay", "LaborDay", "Halloween",
          "Thanksgiving", "Christmas", "NewYear", "Mother's day"]


def build(raw=RAW, out=PROC):
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute((ROOT / "sql" / "weekly_panel.sql").read_text().replace("{raw}", str(raw)))
    con.execute(f"COPY (SELECT * FROM panel ORDER BY item_id, store_id, week) TO '{out}/panel.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM prices ORDER BY item_id, store_id, week) TO '{out}/prices.parquet' (FORMAT parquet)")
    weeks = con.execute("SELECT * FROM weeks ORDER BY week").df()
    cal = con.execute("SELECT c.*, w.week FROM calendar c JOIN weeks w USING (wm_yr_wk)").df()
    for e in EVENTS:
        hit = cal[(cal.event_name_1 == e) | (cal.event_name_2 == e)]
        weeks[f"ev_{e}"] = weeks.week.isin(hit.week).astype(int)
        # Les courses se font avant la fête : on marque aussi la semaine qui précède.
        weeks[f"pre_{e}"] = weeks.week.isin(hit.week - 1).astype(int)
    weeks.to_parquet(out / "weeks.parquet")
    assert len(weeks) == N_WEEKS + HORIZON


@dataclass
class Panel:
    items: np.ndarray      # identifiants
    dept: np.ndarray       # indice du rayon
    depts: list
    y: np.ndarray          # ventes [produit, semaine], NaN avant le lancement
    price: np.ndarray      # prix, NaN avant le lancement
    censored: np.ndarray   # rupture probable
    weeks: pd.DataFrame

    @property
    def food(self):
        return np.array([self.depts[d].startswith("FOODS") for d in self.dept])


def flag_stockouts(y, window=8, threshold=1e-3):
    """Semaine à zéro alors que le produit se vendait : très improbable, donc rupture ou retrait.

    N'utilise que la semaine et son passé. La loi de référence est une binomiale négative
    ajustée par les moments sur les `window` dernières semaines non suspectes.
    """
    n, T = y.shape
    flag = np.zeros((n, T), bool)
    clean = y.copy()
    for t in range(window, T):
        past = clean[:, t - window:t]
        m = np.nanmean(past, 1) if np.isfinite(past).any() else np.full(n, np.nan)
        v = np.nanvar(past, 1, ddof=1)
        r = np.where(v > m * 1.05, m**2 / np.maximum(v - m, 1e-9), 1e6)
        p0 = np.exp(-r * np.log1p(m / r))
        flag[:, t] = (y[:, t] == 0) & (p0 < threshold)
        clean[flag[:, t], t] = m[flag[:, t]]   # garde la référence stable pendant la rupture
    return flag


def load(store=STORE, proc=PROC) -> Panel:
    df = pd.read_parquet(proc / "panel.parquet", filters=[("store_id", "==", store)])
    y = df.pivot(index="item_id", columns="week", values="units").astype(float)
    pr = pd.read_parquet(proc / "prices.parquet", filters=[("store_id", "==", store)])
    price = pr.pivot(index="item_id", columns="week", values="price").reindex(index=y.index,
                                                                               columns=range(N_WEEKS + HORIZON))
    price = price.ffill(axis=1).to_numpy(copy=True)   # une fois en rayon, dernier prix connu
    meta = df.drop_duplicates("item_id").set_index("item_id").loc[y.index]
    depts = sorted(meta.dept_id.unique())
    arr = y.to_numpy(copy=True)
    arr[np.isnan(price[:, :N_WEEKS])] = np.nan          # pas de prix = pas encore en rayon
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        cens = flag_stockouts(arr)
    # On garde les produits qui ont au moins un an de ventes avant la validation.
    keep = np.isfinite(arr[:, : FIRST_VAL]).sum(1) >= 52
    return Panel(y.index.to_numpy()[keep], np.array([depts.index(d) for d in meta.dept_id])[keep], depts,
                 arr[keep], price[keep], cens[keep], pd.read_parquet(proc / "weeks.parquet"))


def calendar_matrix(weeks: pd.DataFrame, fourier=3):
    """Variables connues à l'avance : événements, jours d'aide alimentaire (SNAP), saison."""
    ev = [c for c in weeks if c.startswith(("ev_", "pre_"))]
    doy = pd.to_datetime(weeks.start_date).dt.day_of_year.to_numpy()
    f = [fn(2 * np.pi * k * doy / 365.25) for k in range(1, fourier + 1) for fn in (np.sin, np.cos)]
    return (np.column_stack([weeks[ev].to_numpy(float), weeks[f"snap_{STORE[:2]}"].to_numpy(float) / 7, *f]),
            ev + ["snap"] + [f"{a}{k}" for k in range(1, fourier + 1) for a in ("sin", "cos")])


def reference_price(price, window=26):
    """Prix habituel : médiane des `window` dernières semaines, la semaine courante comprise."""
    out = np.full_like(price, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in range(price.shape[1]):
            out[:, t] = np.nanmedian(price[:, max(0, t - window + 1): t + 1], 1)
    return out


def clean_sales(p: Panel, window=8):
    """Ventes où les ruptures probables sont remplacées par la moyenne récente (passé seulement)."""
    y = p.y.copy()
    for t in range(1, y.shape[1]):
        c = p.censored[:, t]
        if c.any():
            y[c, t] = np.nanmean(y[c, max(0, t - window): t], 1)
    return y
