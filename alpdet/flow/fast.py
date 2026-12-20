"""Recherche large (jusqu'à 280 m/an) sur le Grenzgletscher : images à 1 m, motifs de 200 m, aller-retour et pic net exigés."""
import json, sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ..icetrack import OUT, mosaic
from . import data as D

BB = (2626800, 1087000, 2631000, 1091000); RES = 1.0; T = 200; STEP = 100
DATES = {"2017-2020": 2.943, "2020-2023": 3.06}


def feat(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32); hp = cv2.GaussianBlur(g, (0, 0), 1) - cv2.GaussianBlur(g, (0, 0), 15)
    sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 25)) + 1.5; return np.clip(hp / sd, -3, 3)


def match(a, b, x, y, R, cx=0, cy=0):
    h = T // 2; t = a[y - h:y + h, x - h:x + h]; X, Y = x + cx, y + cy
    x0, x1, y0, y1 = max(X - h - R, 0), min(X + h + R, b.shape[1]), max(Y - h - R, 0), min(Y + h + R, b.shape[0]); w = b[y0:y1, x0:x1]
    if t.shape != (T, T) or t.std() < .2 or min(w.shape) < T + 20: return None
    c = cv2.matchTemplate(w, t, cv2.TM_CCOEFF_NORMED); _, p, _, (i, j) = cv2.minMaxLoc(c); q = c.copy(); q[max(j - 25, 0):j + 26, max(i - 25, 0):i + 26] = -1
    return x0 + i + h - x, y0 + j + h - y, p, p - q.max()


def job(a):
    A, B, x, y, R = a; cv2.setNumThreads(1); fa, fb = np.load(A, mmap_mode="r"), np.load(B, mmap_mode="r"); m = match(np.asarray(fa), np.asarray(fb), x, y, R)
    if m is None: return None
    k = match(np.asarray(fb), np.asarray(fa), x + m[0], y + m[1], 60, -m[0], -m[1]); fbk = np.hypot(m[0] + k[0], m[1] + k[1]) if k else 999
    return x, y, *m, fbk


if __name__ == "__main__":
    S = sys.argv[1]
    for pair in ("2017-2020", "2020-2023"):
        F = []
        for y in pair.split("-"):
            p = f"{S}/fast_{y}.npy"; np.save(p, feat(mosaic(int(y), BB, RES))); F.append(p)
        H, W = np.load(F[0], mmap_mode="r").shape; R = int(280 * DATES[pair]); J = []
        Hg = np.load(D.CACHE)["H2015"]
        for y in range(T // 2, H - T // 2, STEP):
            for x in range(T // 2, W - T // 2, STEP):
                r, c = int((D.N1 - (BB[3] - y)) / D.DX), int((BB[0] + x - D.E0) / D.DX)
                if 0 <= r < D.NY and 0 <= c < D.NX and Hg[r, c] > 15: J.append((*F, x, y, R))
        with ProcessPoolExecutor(5) as ex: Q = [q for q in ex.map(job, J, chunksize=4) if q]
        Q = np.array(Q); v = np.hypot(Q[:, 2], Q[:, 3]) / DATES[pair]; ok = (Q[:, 5] > .05) & (Q[:, 6] < 4) & (Q[:, 4] > .2)
        np.save(f"{S}/fast_{pair}.npy", Q); print(pair, "points", len(Q), "retenus", ok.sum())
        for q, s in sorted(zip(Q[ok], v[ok]), key=lambda a: -a[1])[:45]:
            print(f"  E{BB[0]+q[0]:.0f} N{BB[3]-q[1]:.0f} v={s:.0f} m/an dir=({q[2]:.0f},{-q[3]:.0f}) ncc={q[4]:.2f} ecart={q[5]:.2f} ar={q[6]:.1f}")
