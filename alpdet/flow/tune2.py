"""Affinage autour du meilleur réglage, puis test sur 2020-2023 (jamais utilisé pour régler)."""
import itertools, json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import data as D
from .tune import observed, run

if __name__ == "__main__":
    grid = [(A, C, 2700, "2017-2020", 900) for A, C in itertools.product((70, 80, 90, 100, 110), (.06, .075, .1, .13, np.inf))]
    with ProcessPoolExecutor(10) as ex:
        R = sorted(ex.map(run, grid), key=lambda r: r["rmse_vec"])
        best = R[0]["rmse_vec"]; ok = [r for r in R if r["rmse_vec"] < best * 1.10]
        T = list(ex.map(run, [(r["A"], r["C"], 2700, "2020-2023", 900) for r in ok]))
        conv = list(ex.map(run, [(R[0]["A"], R[0]["C"], 2700, "2017-2020", n) for n in (450, 900, 2500)]))
    f = lambda r: " ".join(f"{k}={r[k]:.3g}" for k in ("A", "C", "n", "mesure", "modele", "biais", "rmse", "rmse_vec", "corr"))
    print("REGLAGE 2017-2020"); [print(" ", f(r)) for r in R]
    print("TEST 2020-2023 (réglages à moins de 10 % du meilleur)"); [print(" ", f(r)) for r in T]
    print("CONVERGENCE"); [print(" ", r["evals"], f(r)) for r in conv]
    # repère naïf : dire que chaque point garde sa vitesse de 2017-2020
    (u0, v0, k0), (u1, v1, k1) = observed("2017-2020"), observed("2020-2023"); k = k0 & k1
    print("REPERE vitesse inchangée", k.sum(), "RMSE vectorielle", np.sqrt(np.mean((u0 - u1)[k] ** 2 + (v0 - v1)[k] ** 2)).round(2))
    (D.ROOT / "work" / "tune2.json").write_text(json.dumps(dict(reglage=R, test=T, conv=conv)))
