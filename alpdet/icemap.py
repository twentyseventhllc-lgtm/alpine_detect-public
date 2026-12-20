"""Carte des vitesses de la glace (PNG), à partir des vecteurs d'icetrack.

    python -m alpdet.icemap --bbox 2623000,1087000,2633000,1092000 --tag _tronc --pair 2020-2023
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .icetrack import OUT, STEP_M, mosaic

RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK, INK2 = (25, 25, 25), (102, 102, 102)


def ramp(t):
    c = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in RAMP], float)
    t = np.clip(np.asarray(t, float), 0, 1) * (len(c) - 1)
    return np.stack([np.interp(t, np.arange(len(c)), c[:, k]) for k in range(3)], -1).astype(np.uint8)


def font(s, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s, index=1 if bold else 0)


def draw(bbox, pair, tag="", px=4.0, vmax=None, width=2400):
    d = pd.read_csv(OUT / f"vecteurs{tag}_{pair}.csv"); d = d[d.ok]
    y0, y1 = pair.split("-")
    px = (bbox[2] - bbox[0]) / width
    ice = d[d.surface == "glace"]
    vmax = vmax or float(np.ceil(ice.v_m_an.quantile(.98) / 5) * 5)
    g = cv2.cvtColor(mosaic(int(y0), bbox, 2.0), cv2.COLOR_RGB2GRAY)
    void = g == 0
    H = int(round((bbox[3] - bbox[1]) / px))
    g = cv2.resize(g, (width, H), interpolation=cv2.INTER_AREA); void = cv2.resize(void.astype(np.uint8), (width, H)).astype(bool)
    base = np.repeat((255 - (255 - g.astype(np.float32)) * .55).astype(np.uint8)[..., None], 3, -1); base[void] = 255
    cell = max(int(np.ceil(STEP_M / px)), 3)
    col = ramp(d.v_m_an / vmax)
    X, Y = ((d.E - bbox[0]) / px).astype(int).to_numpy(), ((bbox[3] - d.N) / px).astype(int).to_numpy()
    over = base.copy()
    for x, y, c in zip(X, Y, col):
        over[max(y - cell // 2, 0):y + (cell + 1) // 2, max(x - cell // 2, 0):x + (cell + 1) // 2] = c
    show = cv2.addWeighted(over, .85, base, .15, 0)
    # flèches : médiane par maille, longueur = trajet en 10 ans
    m = d[d.v_m_an > 1.5]; G = max(140.0, 45 * px)
    q = m.assign(i=(m.E // G), j=(m.N // G)).groupby(["i", "j"]).agg(E=("E", "median"), N=("N", "median"), u=("dE_c", "median"), v=("dN_c", "median"), n=("E", "size"), s=("v_m_an", "median"))
    for r in q[q.n >= 8].itertuples():
        L = np.hypot(r.u, r.v); k = r.s * 10 / L
        a = (int((r.E - bbox[0]) / px), int((bbox[3] - r.N) / px)); b = (int(a[0] + r.u * k / px), int(a[1] - r.v * k / px))
        cv2.arrowedLine(show, a, b, (255, 255, 255), 5, cv2.LINE_AA, tipLength=.3); cv2.arrowedLine(show, a, b, INK, 2, cv2.LINE_AA, tipLength=.3)
    top, bot, mg = 130, 130, 40
    im = Image.new("RGB", (width + 2 * mg, H + top + bot), "white"); im.paste(Image.fromarray(show), (mg, top))
    t = ImageDraw.Draw(im)
    t.text((mg, 26), f"Gorner glacier: surface ice speed, {y0} to {y1}", font=font(40, True), fill=INK)
    t.text((mg, 80), "Each coloured square is one measured point. Arrows show 10 years of movement at that speed. Uncoloured areas: no reliable match. North is up.", font=font(24), fill=INK2)
    yb = H + top + 36
    W = 520; bar = ramp(np.linspace(0, 1, W))[None].repeat(26, 0); im.paste(Image.fromarray(bar), (mg, yb))
    for f in (0, .25, .5, .75, 1):
        t.text((mg + f * W, yb + 32), f"{f * vmax:.0f}", font=font(22), fill=INK2, anchor="ma")
    t.text((mg + W + 30, yb), "metres per year", font=font(24), fill=INK)
    km = 500 if (bbox[2] - bbox[0]) < 7000 else 1000; x1 = mg + width
    t.line([(x1 - km / px, yb + 12), (x1, yb + 12)], fill=INK, width=5); t.text((x1 - km / px / 2, yb + 22), f"{km} m", font=font(22), fill=INK, anchor="ma")
    t.text((x1, yb + 62), "Images: swisstopo SWISSIMAGE", font=font(20), fill=INK2, anchor="ra")
    f = OUT / f"carte_vitesse{tag}_{pair}.png"; im.save(f); return f, vmax


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bbox", default="2623000,1091000,2628000,1092000"); ap.add_argument("--pair", default="2020-2023")
    ap.add_argument("--tag", default=""); ap.add_argument("--vmax", type=float, default=None); a = ap.parse_args()
    print(*draw(tuple(float(v) for v in a.bbox.split(",")), a.pair, a.tag, vmax=a.vmax))
