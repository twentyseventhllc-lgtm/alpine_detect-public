"""Calage de la glace de l'Aletsch (A, glissement c) sur des vitesses mesurées. Le lieu de la découverte n'intervient pas.

Mesures : Jouvet et al. 2011, tableau 2 (moyennes ~1950-80 des balises, points haut et bas de la langue ; positions relevées
sur leur figure 1 après recalage du contour) ; balise P3 du Jungfraufirn (GLAMOS, 2004-2018, 14 années : 33,5 m/an en moyenne).
Critère : écart relatif quadratique moyen sur ces trois vitesses. Choix figé avant tout calcul de trajet.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import aletsch as L
from .solver import solve, surface

HAUT, BAS = (2646746, 1149301, 199.0), (2646806, 1139825, 114.0)
P3 = (2641833, 1154793)
FILE = L.ROOT / "work/aletsch/calage.npz"


def run(A, c, t, u0=None, iters=1500, **kw):
    """c en MPa^-3 m a^-1 comme dans l'article (ub = c tau_b^3) ; 0 = glace collée."""
    s, H = L.geom(t, **kw); C = np.where(s - H < L.ZL, c ** (-1 / 3) if c > 0 else np.inf, np.inf)
    return s, H, *solve(s, H, A, C, L.DX, u0=u0, iters=iters)


MES = np.array([199.0, 114.0, 33.5])


def meilleur(A=None, poids=(1, 1, 1)):
    """Couple (A, c) au plus petit écart relatif, par interpolation de la grille ; A peut être imposé."""
    from scipy.interpolate import RegularGridInterpolator as I
    z = np.load(FILE); f = I((z["A"].astype(float), z["c"].astype(float)), z["V"][..., :3]); w = np.array(poids, float); best = (9,)
    for a in ([A] if A else np.arange(80, 150.1, 2.5)):
        for c in np.arange(0, 56000, 500.0):
            v = f((a, c)); r = float(np.sqrt((w * (v / MES - 1) ** 2).sum() / w.sum()))
            if r < best[0]: best = (r, float(a), float(c), v.round(0))
    return best


def v_at(U, e, n, fond=False): u, v = (U[0], U[1]) if fond else surface(U); return float(np.hypot(L.at(u, e, n), L.at(v, e, n)))


def job(a):
    torch.set_num_threads(1); A, c, t, it = a; s, H, U, i = run(A, c, t, iters=it); return a, [v_at(U, *HAUT[:2]), v_at(U, *BAS[:2]), v_at(U, *P3), v_at(U, *HAUT[:2], True), v_at(U, *BAS[:2], True)], i["evals"]


if __name__ == "__main__":
    # Géométrie unique de 1968 (milieu des mesures). Avec A = 60, 1957 et 1980 ne diffèrent que de 5 à 15 %.
    As, cs, t = (80, 100, 120, 150), (0, 6000, 12500, 23300, 37000, 56900), 1968.0
    with ProcessPoolExecutor(13) as ex:
        R = {}
        for a, r, ev in ex.map(job, [(100, 23300, t, 5000)] + [(A, c, t, 1500) for A in As for c in cs]): R[a] = r; print(a, np.round(r, 0), ev, flush=True)
    np.savez(FILE, A=As, c=cs, t=t, V=np.array([[R[A, c, t, 1500] for c in cs] for A in As]), long=R[100, 23300, t, 5000])
