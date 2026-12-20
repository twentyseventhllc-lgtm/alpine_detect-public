"""Réglage de A (mollesse de la glace) et C (frottement au lit) sur les vitesses mesurées 2017-2020 ; 2020-2023 sert de test."""
import itertools, json, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy import ndimage as ndi

from . import data as D
from .solver import solve, surface

T15, T23 = 2015.7, 2023.0                       # dates des surfaces (2023 : déduite du bilan GLAMOS, non publiée)
MID = {"2017-2020": 2019.15, "2020-2023": 2022.15}
G = dict(np.load(D.CACHE)); SEA, SNO = np.meshgrid(D.X, D.Y)


def geometry(t, smooth=1.0):
    dh = np.nan_to_num(G["s2024"] - G["s2015"]) / (T23 - T15)
    m = G["H2015"] > 0; s = np.where(m, np.maximum(G["s2015"] + dh * (t - T15), G["bed"]), G["s2015"])
    H = np.where(m, s - G["bed"], 0); H[H < 5] = 0
    return ndi.gaussian_filter(s, smooth), H


def observed(pair):
    """Zone où le suivi est cohérent : langue jusqu'au coude. Les points isolés plus haut sont écartés."""
    o = D.speeds(pair); zone = (SEA < 2627900) & (SNO > 1090300) & (G["H2015"] > 5)
    k = np.isfinite(o["u"]) & zone; sp = np.hypot(o["u"], o["v"]); med = ndi.generic_filter(np.where(k, sp, np.nan), np.nanmedian, 5)
    k &= (np.abs(sp - med) < 4) & (sp < 35)
    return o["u"], o["v"], k


def score(U, pair):
    u, v, k = observed(pair); us, vs = surface(U); k = k & (np.hypot(us, vs) > 0)
    m, q = np.hypot(us, vs)[k], np.hypot(u, v)[k]
    return dict(n=int(k.sum()), biais=float(np.median(m - q)), rmse_vec=float(np.sqrt(np.mean((us - u)[k] ** 2 + (vs - v)[k] ** 2))),
                rmse=float(np.sqrt(np.mean((m - q) ** 2))), mesure=float(np.median(q)), modele=float(np.median(m)), corr=float(np.corrcoef(m, q)[0, 1]))


def run(p):
    A, C, zs, pair, iters = p; torch.set_num_threads(1); s, H = geometry(MID[pair])
    U, info = solve(s, H, A, np.where(s < zs, C, np.inf), D.DX, iters=iters)
    return dict(A=A, C=C, zs=zs, pair=pair, **score(U, pair), evals=info["evals"], E=info["energie"])


if __name__ == "__main__":
    _, _, k = observed("2017-2020"); print("mailles utilisées", k.sum(), observed("2020-2023")[2].sum(), flush=True)
    grid = [(A, C, zs, "2017-2020", 900) for A, C, zs in itertools.product((30, 60, 100, 150), (.06, .09, .13), (2500, 2700))] + [(A, np.inf, 0, "2017-2020", 900) for A in (30, 60, 100, 150)]
    with ProcessPoolExecutor(12) as ex: R = list(ex.map(run, grid))
    R.sort(key=lambda r: r["rmse_vec"])
    for r in R: print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    (D.ROOT / "work" / "tune_grid.json").write_text(json.dumps(R))
