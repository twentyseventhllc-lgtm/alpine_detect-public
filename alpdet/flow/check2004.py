"""Test indépendant : le modèle sur la surface de 2004 contre les balises de 2003-2004 (jamais utilisées pour régler)."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy import ndimage as ndi

from . import data as D, stakes2004 as S
from .solver import solve, surface
from .tune import G

# Surface fin 2003 : GLAMOS donne -11,84 m de 2003,5 à 2015,7 ; l'écart DHM25 - 2015 vaut 14,0 m en moyenne sur le même contour
FRAC2004 = 11.84 / 14.0 * (2015.7 - 2004.2) / (2015.7 - 2003.5)


def geom2004():
    m = np.load(D.ROOT / "work" / "gorner1973_mask.npy") > 0; m |= G["H2015"] > 0
    s = G["s2015"] + FRAC2004 * np.nan_to_num(G["s1982"] - G["s2015"]) * m; s = np.maximum(s, G["bed"]); H = np.where(m, s - G["bed"], 0); H[H < 5] = 0
    return ndi.gaussian_filter(s, 1.0), H


def one(p):
    A, C, zs = p; torch.set_num_threads(1); s, H = geom2004(); U, _ = solve(s, H, A, np.where(s < zs, C, np.inf), D.DX, iters=900)
    us, vs = surface(U); q = [(D.N1 - S.NO) / D.DX - .5, (S.E - D.E0) / D.DX - .5]
    f = lambda a: ndi.map_coordinates(a, q, order=1); return p, f(us), f(vs), f(H)


if __name__ == "__main__":
    P = [(80, .075, 2700), (100, .13, 2700), (100, np.inf, 0), (80, .075, 9999)]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, P))
    q = np.hypot(S.U, S.V); print("E N mesuré épaisseur |", *[f"A{p[0]}/C{p[1]}/{p[2]}" for p, *_ in R])
    for i in range(len(q)): print(int(S.E[i]), int(S.NO[i]), q[i].round(1), R[0][3][i].round(0), "|", *[np.hypot(r[1][i], r[2][i]).round(1) for r in R])
    for p, u, v, _ in R:
        m = np.hypot(u, v); k = np.arange(len(q)) < 15; a = np.degrees(np.abs(np.angle((u + 1j * v) * np.conj(S.U + 1j * S.V))))
        print(p, "15 balises du bas : biais", np.median((m - q)[k]).round(1), "RMSE", np.sqrt(np.mean((m - q)[k] ** 2)).round(1), "corr", np.corrcoef(m[k], q[k])[0, 1].round(2), "angle", np.median(a[k]).round(0), "| Grenz", m[-1].round(0), "contre", q[-1].round(0), "angle", a[-1].round(0))
