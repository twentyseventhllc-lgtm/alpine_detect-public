"""Trajet d'un objet pris dans la glace : vers l'aval en surface, vers le bas là où il neige, vers le haut là où ça fond.

Position verticale zeta = hauteur relative dans la glace (0 = lit, 1 = surface). La conservation de la masse donne
    H dzeta/dt = -[ b zeta + div(H ud) (PHI(zeta) - 0.8 zeta) ]
avec b le bilan de surface (m de glace/an). L'objet ressort quand zeta atteint 1 en zone de fonte.
"""
from __future__ import annotations

import csv
import functools

import numpy as np
from scipy import ndimage as ndi

from . import data as D

phi = lambda z: 1 - (1 - z) ** 4
Phi = lambda z: z + ((1 - z) ** 5 - 1) / 5
HMIN = 5.0


@functools.lru_cache(None)
def _findel():
    B = {True: {}, False: {}}
    for L in csv.reader(open(D.ROOT / "data/glamos/massbalance_fixdate_elevationbins.csv", encoding="utf8", errors="ignore")):
        if len(L) > 10 and L[1].strip() == "B56-03" and L[4][:4].isdigit():
            y = int(L[4][:4]); B[y >= 2016].setdefault(float(L[9]) + 50, []).append((y, float(L[7]) / 1000))
    f = lambda d, t: np.array([np.mean([v for y, v in d[h] if t(y)]) for h in sorted(d)])
    z = np.array(sorted(B[True])); return z, f(B[False], lambda y: True), f(B[True], lambda y: y <= 2023)


def balance(z, t, shift=0.0):
    """Bilan de surface (m de glace/an) selon l'altitude, pris sur le Findel voisin. Avant 2005 : +0,35 m d'eau (écart GLAMOS 1982-2003 / 2003-2015)."""
    h, old, new = _findel(); b = new if t >= 2015.7 else old + (0.35 if t < 2004.7 else 0.0)
    lo = b[0] + (np.minimum(z, h[0]) - h[0]) * (b[3] - b[0]) / (h[3] - h[0])
    return (np.where(z < h[0], lo, np.interp(z, h, b)) + shift) / 0.91


class Field:
    """Suite d'instantanés (t, surface, H, U) ; interpolation linéaire en temps, bilinéaire en plan."""

    def __init__(self, snaps, dx=D.DX, e0=D.E0, n1=D.N1, bal=balance, smooth=2.0):
        self.dx, self.e0, self.n1, self.bal = dx, e0, n1, bal; self.t = np.array([s[0] for s in snaps]); self.F = []
        for _, s, H, U in snaps:
            qx, qy = H * U[2], H * U[3]
            d2 = np.gradient(qx, dx, axis=1) - np.gradient(qy, dx, axis=0)
            w = (H > HMIN).astype(float); g = lambda a: ndi.gaussian_filter(a * w, smooth) / np.maximum(ndi.gaussian_filter(w, smooth), 1e-3)
            self.F.append(np.stack([s, H, *U, g(d2) * w]))

    def at(self, e, n, t):
        c, r = (e - self.e0) / self.dx - .5, (self.n1 - n) / self.dx - .5
        i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, max(len(self.t) - 2, 0))); p = np.array([r, c])
        a = np.stack([ndi.map_coordinates(f, p, order=1, mode="nearest") for f in self.F[i]])
        if len(self.t) == 1: return a
        w = float(np.clip((t - self.t[i]) / (self.t[i + 1] - self.t[i]), 0, 1))
        return (1 - w) * a + w * np.stack([ndi.map_coordinates(f, p, order=1, mode="nearest") for f in self.F[i + 1]])

    def rate(self, e, n, z, t):
        s, H, ub, vb, ud, vd, d2 = self.at(e, n, t); z = np.clip(z, 0, 1); h = np.maximum(H, HMIN)
        return ub + ud * phi(z), vb + vd * phi(z), -(self.bal(s, t) * z + d2 * (Phi(z) - .8 * z)) / h


def track(field, e, n, depth, t0, t1, dt=0.25, keep=False):
    """Avance (ou recule si t1 < t0) des objets partis à `depth` mètres sous la surface. RK4.

    Renvoie un dict : E, N, zeta, t de fin, sorti (bool), prof_max ; plus les trajets si keep."""
    e, n = np.array(e, float), np.array(n, float); H = field.at(e, n, t0)[1]; z = np.clip(1 - np.asarray(depth, float) / np.maximum(H, HMIN), 0, 1)
    sg = np.sign(t1 - t0); dt = abs(dt) * sg; live = H > HMIN; out = np.zeros(e.shape, bool); tf = np.full(e.shape, float(t0)); dm = np.zeros(e.shape)
    P = [(t0, e.copy(), n.copy(), z.copy())]; t = t0
    while (t1 - t) * sg > 1e-9 and live.any():
        h = dt if abs(t1 - t) > abs(dt) else t1 - t; k = np.nonzero(live)[0]; x, y, q = e[k], n[k], z[k]
        a1 = field.rate(x, y, q, t); a2 = field.rate(x + h / 2 * a1[0], y + h / 2 * a1[1], q + h / 2 * a1[2], t + h / 2)
        a3 = field.rate(x + h / 2 * a2[0], y + h / 2 * a2[1], q + h / 2 * a2[2], t + h / 2); a4 = field.rate(x + h * a3[0], y + h * a3[1], q + h * a3[2], t + h)
        dx, dy, dz = (h / 6 * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i]) for i in range(3)); zn = q + dz
        f = np.where(zn >= 1, np.clip((1 - q) / np.where(np.abs(dz) > 1e-12, dz, 1), 0, 1), 1.0)      # fraction du pas au moment de la sortie
        e[k], n[k], z[k], tf[k] = x + f * dx, y + f * dy, np.clip(zn, 0, 1), t + f * h
        s, Hn = field.at(e[k], n[k], t + h)[:2]; dm[k] = np.maximum(dm[k], (1 - z[k]) * Hn)
        b = field.bal(s, t); up = (zn >= 1) & ((b < 0) if sg > 0 else (b > 0)); gone = Hn <= HMIN
        out[k] = up | gone; live[k] = ~(up | gone); t += h
        if keep: P.append((t, e.copy(), n.copy(), z.copy()))
    r = dict(E=e, N=n, zeta=z, t=tf, sorti=out, prof_max=dm)
    if keep: r["trajet"] = P
    return r
