"""Frottement au lit en amont, réglé par tranche d'altitude pour laisser passer la glace que la neige apporte (2004).

Pour chaque altitude z : flux du modèle à travers la courbe z = somme de div(q) au-dessus ; flux exigé = somme de (bilan - dH/dt) au-dessus.
Aucun routage de la glace (une première version, par routage maille à maille, concentrait à tort le flux d'un seul côté).
Deux bassins : Grenz (tout ce qui passe la porte N1089.2) et le reste. Sous 2600 m : A = 100, C = 0,13 (réglage sur les vitesses).
Les balises de 2003-2004 ne servent PAS au réglage.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy import ndimage as ndi

from . import data as D, stakes2004 as S
from .check2004 import geom2004
from .solver import solve, surface
from .track import balance
from .tune import G, SEA, SNO

A0, C0, KNOTS, CMIN, CMAX = 100.0, .13, np.array([2650, 2800, 2950, 3100, 3300, 3600]), .01, .6


def basin(s, ice):
    """Mailles drainées par la porte du Grenz : descente de plus grande pente sur une surface très lissée."""
    z = ndi.gaussian_filter(np.where(ice, s, s + 80), 4); gate = ice & (SNO < 1089400) & (SNO > 1089000) & (SEA > 2627700) & (SEA < 2629600)
    low = gate | (ice & (s < 2650)); lab = np.zeros(s.shape, int); lab[ice & (s < 2650)] = 1; lab[gate] = 2
    from skimage.segmentation import watershed
    return watershed(z, lab, mask=ice) == 2


def cmap(s, ice, B, c):
    up = ice & (s > 2600); C = np.full(s.shape, C0)
    for k, m in enumerate((B, ~B)): C = np.where(up & m, np.exp(np.interp(s, KNOTS, np.log(c[k]))), C)
    return C


def invert(a):
    shift, A, n, *b = a; torch.set_num_threads(1 if b else 3); s, H = geom2004(); ice = H > 5; lab, _ = ndi.label(ice); ice = lab == np.argmax(np.bincount(lab[ice])); H = np.where(ice, H, 0)
    dh = np.nan_to_num(G["s2015"] - G["s1982"]) * 11.84 / 14.0 / 12.2; src = ((b[0](s, 2004.2) if b else balance(s, 2004.2, shift)) - dh) * 2500; B = basin(s, ice); c = np.full((2, len(KNOTS)), .06); U = None; log = []
    for i in range(n):
        U, _ = solve(s, H, A, cmap(s, ice, B, c), D.DX, u0=U, iters=700 if i == 0 else 300)
        qe, qn = H * (U[0] + .8 * U[2]), H * (U[1] + .8 * U[3]); div = (np.gradient(qe, D.DX, axis=1) - np.gradient(qn, D.DX, axis=0)) * 2500
        Qm, Qb = (np.array([[f[ice & m & (s > z)].sum() for z in KNOTS] for m in (B, ~B)]) / 1e6 for f in (div, src)); log.append((Qm, Qb))
        if i < n - 1: c = np.clip(c * np.clip(np.maximum(Qm, .05) / np.maximum(Qb, .05), .2, 5) ** .45, CMIN, CMAX)
    return dict(shift=shift, A=A, c=c, C=cmap(s, ice, B, c), U=U, H=H, B=B, Qm=Qm, Qb=Qb)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(invert, [(-.3, A0, 12), (0., A0, 12), (.3, A0, 12), (0., 80., 12)]))
    q = np.hypot(S.U, S.V); ij = [(D.N1 - S.NO) / D.DX - .5, (S.E - D.E0) / D.DX - .5]; M = []; np.set_printoptions(precision=2, suppress=True, linewidth=170)
    print("bassin Grenz", R[0]["B"].sum() * .0025, "km2 | altitudes", KNOTS)
    for r in R:
        us, vs = surface(r["U"]); u, v = (ndi.map_coordinates(a, ij, order=1) for a in (us, vs)); m = np.hypot(u, v); M.append(m); k = np.arange(len(q)) < 15; sp = np.hypot(us, vs)[r["H"] > 5]
        a = np.degrees(np.abs(np.angle((u + 1j * v) * np.conj(S.U + 1j * S.V))))
        print(f"\nbilan {r['shift']:+.1f} A {r['A']:.0f}\n  Grenz flux modèle {r['Qm'][0]}\n        exigé       {r['Qb'][0]}\n        C           {r['c'][0]}\n  reste flux modèle {r['Qm'][1]}\n        exigé       {r['Qb'][1]}\n        C           {r['c'][1]}")
        print(f"  15 balises biais {np.median((m-q)[k]):+.1f} RMSE {np.sqrt(np.mean((m-q)[k]**2)):.1f} corr {np.corrcoef(m[k],q[k])[0,1]:.2f} angle {np.median(a[k]):.0f} | Grenz {m[-1]:.0f} contre {q[-1]:.0f} (angle {a[-1]:.0f}) | p50/95/99/max {np.percentile(sp,[50,95,99,100]).round(0)}")
    print("\nbalises : mesuré | scénarios"); [print(int(S.E[i]), int(S.NO[i]), q[i].round(0), "|", *[m[i].round(0) for m in M]) for i in range(len(q))]
    np.savez_compressed(D.ROOT / "work" / "friction.npz", shift=[r["shift"] for r in R], A=[r["A"] for r in R], C=np.stack([r["C"] for r in R]), c=np.stack([r["c"] for r in R]), U=np.stack([r["U"] for r in R]))
