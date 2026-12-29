"""Tout recalculer, dans l'ordre. Environ 1 h sur 4 cœurs, sans carte graphique.

    python run_pipeline.py                 tout
    python run_pipeline.py evaluate        une seule étape
Les modèles tournent un par un : en parallèle ils se gênent et tout devient plus lent.
"""
import os
import subprocess
import sys

PY = sys.executable
STEPS = {
    "data": [["-c", "from src.data import build; build()"]],
    "elasticity": [["-m", "src.elasticity"]],
    "forecast": [["-m", "src.forecasting", m] for m in ("baseline", "sarimax", "lgbm", "deepar", "bayes")],
    "validate": [["-m", "src.run_eval", "validation"]],
    "evaluate": [["-m", "src.run_eval", "test"]],
    "figures": [["-m", "src.figures"]],
}

if __name__ == "__main__":
    for name in sys.argv[1:] or STEPS:
        for cmd in STEPS[name]:
            print("==", name, *cmd, flush=True)
            env = {**os.environ, "OMP_NUM_THREADS": "1" if cmd[-1] in ("sarimax", "baseline") else "4"}
            subprocess.run([PY, *cmd], check=True, env=env)
