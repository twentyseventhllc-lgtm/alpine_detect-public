"""Planches de vignettes numérotées pour regarder les candidats à l'œil : python -m alpdet.zone_sheet <année> <sortie> [cote_m] [colonnes]"""
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .zone import M, OUT, RES, B, padded

WARM = ["rouge", "rose", "orange", "jaune", "vert"]


def crop(y, E, N, m=12.0, px=156, cache={}):
    e, n = int(E // B * B), int(N // B * B)
    if (y, e, n) not in cache: cache[y, e, n] = padded(y, e, n)
    a = cache[y, e, n]
    if a is None: return Image.new("RGB", (px, px), (200, 200, 200))
    h = int(m / RES / 2); c, r = int(round((E - e) / RES)) + M, int(round((n + B - N) / RES)) + M; p = np.pad(a, ((h, h), (h, h), (0, 0)), mode="edge")[r:r + 2 * h, c:c + 2 * h]
    return Image.fromarray(p).resize((px, px), Image.LANCZOS)


def sheet(rows, y, path, cols=12, px=156, m=12.0):
    n = len(rows); R = (n + cols - 1) // cols; W = Image.new("RGB", (cols * (px + 4), R * (px + 20)), (255, 255, 255)); d = ImageDraw.Draw(W); f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    for i, q in enumerate(rows.itertuples()):
        x, t = i % cols * (px + 4), i // cols * (px + 20); W.paste(crop(y, q.E, q.N, m, px), (x, t + 16)); d.text((x + 2, t), f"{q.Index} {q.teinte[:3]} {q.dchroma:.0f}", font=f, fill=(0, 0, 0))
        c = px // 2; [d.line(l, fill=(255, 0, 255), width=1) for l in (((x + c, t + 16), (x + c, t + 24)), ((x + c, t + 8 + px), (x + c, t + 16 + px)), ((x, t + 16 + c), (x + 8, t + 16 + c)), ((x + px - 8, t + 16 + c), (x + px, t + 16 + c)))]
    W.save(path)


if __name__ == "__main__":
    y, out = int(sys.argv[1]), sys.argv[2]; d = pd.read_csv(OUT / f"couleur_{y}.csv"); w = d[d.teinte.isin(WARM)].copy(); w["p"] = w.teinte.map(dict(rouge=0, rose=0, vert=0, orange=1, jaune=2)); w = w.sort_values(["p", "dchroma"], ascending=[True, False])
    b = d[(d.teinte == "bleu")].sort_values("L", ascending=False); L = []
    for nom, q in (("chaud", w), ("bleu", b)):
        for i in range(0, len(q), 108): p = f"{out}/pl_{y}_{nom}_{i // 108:02d}.png"; sheet(q.iloc[i:i + 108], y, p); L.append((p.split("/")[-1], len(q.iloc[i:i + 108])))
    print(L)
