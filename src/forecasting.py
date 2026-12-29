"""Lance un modèle de prévision et enregistre ses lois : python -m src.forecasting lgbm"""
import sys
import time

import numpy as np

from .config import PROC, ROOT
from .data import load

MODELS = ["baseline", "sarimax", "bayes", "lgbm", "deepar"]


def run(name):
    from importlib import import_module
    t = time.time()
    kw = {"lgbm": dict(keep_last=str(ROOT / "models" / "lgbm.txt")), "deepar": dict(save=ROOT / "models" / "deepar.pt")}
    (ROOT / "models").mkdir(exist_ok=True)
    out = import_module(f"src.models.{name}").forecast(load(), **kw.get(name, {}))
    kind, a, b = out[:3]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    extra = out[3] if len(out) > 3 else {}
    np.savez_compressed(PROC / f"fc_{name}.npz", kind=kind, a=a.astype(np.float32), b=b.astype(np.float32), **extra)
    print(f"{name} : {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        run(name)
