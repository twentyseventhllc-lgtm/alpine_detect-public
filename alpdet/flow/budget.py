"""Flux de glace imposé par la conservation de la masse : ce qui tombe en amont (moins ce qui fond, moins ce qui s'abaisse) doit passer."""
import heapq

import numpy as np
import torch
from scipy import ndimage as ndi

from . import data as D
from .check2004 import FRAC2004, geom2004
from .solver import solve
from .track import balance
from .tune import G, MID, SEA, SNO, T15, T23, geometry


def route(s, ice, src):
    """Cumul de `src` (m3/an par maille) vers l'aval, plusieurs directions, après comblement des creux. Renvoie aussi les flux par axe."""
    z = np.where(ice, s, np.inf); out = np.full(z.shape, np.inf); h = []; ny, nx = z.shape
    edge = ice & ndi.binary_dilation(~ice) & (s < 2350)
    for r, c in zip(*np.nonzero(edge)): out[r, c] = z[r, c]; heapq.heappush(h, (z[r, c], r, c))
    while h:
        v, r, c = heapq.heappop(h)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                a, b = r + dr, c + dc
                if 0 <= a < ny and 0 <= b < nx and ice[a, b] and out[a, b] == np.inf: out[a, b] = max(z[a, b], v + 1e-3); heapq.heappush(h, (out[a, b], a, b))
    acc = np.where(np.isfinite(out), src, 0.0); fx, fy = np.zeros_like(acc), np.zeros_like(acc)
    idx = np.argwhere(np.isfinite(out)); idx = idx[np.argsort(-out[idx[:, 0], idx[:, 1]])]
    for r, c in idx:
        w = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                a, b = r + dr, c + dc
                if (dr or dc) and 0 <= a < ny and 0 <= b < nx and np.isfinite(out[a, b]) and out[a, b] < out[r, c]: w.append((((out[r, c] - out[a, b]) / np.hypot(dr, dc)) ** 1.5, a, b, dr, dc))
        t = sum(q[0] for q in w)
        for p, a, b, dr, dc in w: f = acc[r, c] * p / t; acc[a, b] += f; fx[r, c] += f * dc; fy[r, c] -= f * dr
    return acc, fx, fy


if __name__ == "__main__":
    torch.set_num_threads(4)
    for nom, (s, H), t, dh in (("2004", geom2004(), 2004.2, np.nan_to_num(G["s2015"] - G["s1982"]) * 11.84 / 14.0 / 12.2),
                               ("2019", geometry(MID["2017-2020"]), 2019.1, np.nan_to_num(G["s2024"] - G["s2015"]) / (T23 - T15))):
        ice = H > 5; lab, n = ndi.label(ice); ice = lab == np.argmax(np.bincount(lab[ice]))
        U, _ = solve(s, H, 100, np.where(s < 2700, .13, np.inf), D.DX, iters=900); qn = H * (U[1] + .8 * U[3]); qe = H * (U[0] + .8 * U[2])
        for sh in (-.3, 0, .3):
            b = balance(s, t, sh); acc, fx, fy = route(s, ice, (b - dh) * 2500)
            L = [f"{nom} bilan{sh:+.1f}"]
            for lieu, k, Q, q in (("Grenz N1089.2", np.s_[int((D.N1 - 1089200) / 50), int((2627800 - D.E0) / 50):int((2629600 - D.E0) / 50)], fy, qn),
                                  ("confluence E2627.0", np.s_[int((D.N1 - 1091700) / 50):int((D.N1 - 1090250) / 50), int((2627000 - D.E0) / 50)], -fx, -qe)):
                sec = H[k].sum() * 50; L.append(f"{lieu}: doit passer {Q[k].sum()/1e6:.1f} Mm3/an, modèle {q[k].sum()*50/1e6:.1f} ; section {sec/1e3:.0f} 10^3 m2, H max {H[k].max():.0f} ; vitesse moyenne exigée {Q[k].sum()/sec:.0f}, modèle {q[k].sum()*50/sec:.0f} m/an")
            print(" | ".join(L), flush=True)
