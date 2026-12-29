"""Chemins, protocole de test et hypothèses de coût. Tout ce qui se règle est ici."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("M5_RAW", ROOT / "data" / "raw"))
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"

# CA_3 vend le plus, mais il est écarté : 5 % de ses produits-semaines sont moins chers que dans les magasins
# voisins, et se vendent alors cinq fois moins que d'habitude (fins de stock). Ses ventes n'y mesurent plus la
# demande. WI_2 est le plus gros magasin sans cette anomalie. Voir tools/check_stores.py.
STORE = "WI_2"
EXCLUDED_STORES = ("CA_3",)
SEED = 2027

# Protocole (semaines M5 complètes, du samedi au vendredi, indices 0 à 276).
# Une origine t = tout est connu jusqu'à la fin de la semaine t incluse.
N_WEEKS = 277
TEST_WEEKS = 52          # dernière année : regardée une seule fois
VAL_WEEKS = 52           # avant-dernière année : tous les choix se font ici
HORIZON = 4              # semaines prévues à chaque origine
REFIT_EVERY = 13         # réentraînement chaque trimestre
FIRST_TEST = N_WEEKS - TEST_WEEKS
FIRST_VAL = FIRST_TEST - VAL_WEEKS
CALIB_WINDOW = 26        # semaines passées utilisées pour corriger les fourchettes

# On prévoit un peu avant la validation pour que la correction ait déjà un historique.
ORIGINS = range(FIRST_VAL - 1 - CALIB_WINDOW - HORIZON, N_WEEKS - 1)


@dataclass(frozen=True)
class Costs:
    """Hypothèses : M5 ne contient ni coût d'achat, ni coût de stock, ni rupture."""
    margin: float = 0.30          # marge brute, part du prix de vente
    holding_food: float = 0.04    # coût d'une unité invendue une semaine, part du prix (pertes, place, capital)
    holding_other: float = 0.01
    order_line: float = 1.0       # coût fixe en dollars pour commander, recevoir et ranger une référence
    goodwill: float = 0.0         # pénalité de rupture au-delà de la marge perdue, part du prix


BASE_COSTS = Costs()
