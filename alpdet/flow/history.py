"""État du glacier de 1982 à 2050 pour 4 scénarios (surface, épaisseur, vitesse), enregistré pour le suivi d'objets.

Surfaces : s(t) = s2015 + k(t) (DHM25 - s2015). k vient des bilans GLAMOS (la date réelle du DHM25 est incertaine) :
k(1982) = 23,0/14,0, k(2003,5) = 11,84/14,0, k(2015,7) = 0. Après 2015,7 : surface mesurée, édition 2024.
Après 2023 : on prolonge la baisse mesurée de 2015 à 2023. C'est une hypothèse, pas une prévision du climat.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy import ndimage as ndi

from . import data as D
from .solver import solve
from .tune import G, T15, T23, score

TIMES = (1982.7, 2004.2, 2015.7, 2023.0, 2035.0, 2050.0)
M73 = (np.load(D.ROOT / "work" / "gorner1973_mask.npy") > 0) | (G["H2015"] > 0)
FILE = D.ROOT / "work" / "flow_history.npz"


def geom(t):
    if t <= T15:
        k = np.interp(t, [1982.7, 2003.5, T15], [23.0 / 14.0, 11.84 / 14.0, 0.0]); s = G["s2015"] + k * np.nan_to_num(G["s1982"] - G["s2015"]) * M73; m = M73
    else:
        m = G["H2015"] > 0; s = G["s2015"] + np.nan_to_num(G["s2024"] - G["s2015"]) * m * (t - T15) / (T23 - T15)
    s = np.maximum(s, G["bed"]); H = np.where(m, s - G["bed"], 0); H[H < 5] = 0; return ndi.gaussian_filter(s, 1.0), H


def job(a):
    i, t = a; torch.set_num_threads(1); z = np.load(D.ROOT / "work" / "friction.npz"); s, H = geom(t)
    U, _ = solve(s, H, float(z["A"][i]), z["C"][i], D.DX, u0=z["U"][i], iters=700); return i, t, s, H, U


if __name__ == "__main__":
    J = [(i, t) for t in TIMES + (2019.15, 2022.15) for i in range(4)]
    with ProcessPoolExecutor(13) as ex: R = {(i, t): (s, H, U) for i, t, s, H, U in ex.map(job, J)}
    np.savez_compressed(FILE, t=TIMES, s=np.stack([R[0, t][0] for t in TIMES]), H=np.stack([R[0, t][1] for t in TIMES]),
                        U=np.stack([[R[i, t][2] for t in TIMES] for i in range(4)]).astype(np.float32))
    for i in range(4):
        for t, p in ((2019.15, "2017-2020"), (2022.15, "2020-2023")):
            r = score(R[i, t][2], p); print(f"scénario {i} contre les photos {p} : mesuré {r['mesure']:.1f} modèle {r['modele']:.1f} biais {r['biais']:+.1f} RMSE {r['rmse']:.1f} corr {r['corr']:.2f}")
    for k, t in enumerate(TIMES): print(t, "surface km2", (R[0, t][1] > 0).sum() * .0025, "volume km3", (R[0, t][1].sum() * 2500 / 1e9).round(2))
