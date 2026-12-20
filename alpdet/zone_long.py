"""Grandes taches colorées que le détecteur écarte (plus longues que MAX_LEN). python -m alpdet.zone_long <année,...> ; ZONE=langue pour la langue.

Mêmes seuils et mêmes teintes que zone.union, seule la règle de longueur est inversée."""
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .detect import MAX_LEN, chroma_deviation, components
from .zone import B, HIGH, LOW, M, OUT, PX, RES, blocks, padded


def longs(img, low, high):
    d, a8, b8, ma, mb = chroma_deviation(img, 2.0); lab, df = components(d, img, +1, low=low, high=high); df = df[df.length > MAX_LEN].copy()
    if not len(df): return df
    pk = np.array(ndi.maximum_position(d, lab, df.comp.values), int).reshape(-1, 2); r, c = pk.T
    u, v = a8[r, c].astype(float) - ma[r, c], b8[r, c].astype(float) - mb[r, c]; df["px"], df["py"] = c, r; df["dchroma"], h = np.hypot(u, v), np.degrees(np.arctan2(v, u)) % 360; h = np.where(h < 15, h + 360, h)
    df["teinte"] = np.select([(h >= 15) & (h < 50), (h >= 50) & (h < 80), (h >= 80) & (h < 110), (h >= 110) & (h < 200), (h >= 200) & (h < 330)], ["rouge", "orange", "jaune", "vert", "bleu"], "rose"); return df


def job(a):
    y, (e, n) = a; cv2.setNumThreads(1); img = padded(y, e, n)
    if img is None: return None
    s, t = longs(img, LOW, HIGH), longs(img, 5., 8.); L = [d for d in (s[~s.teinte.isin(["bleu", "vert"])] if len(s) else s, t[t.teinte.isin(["bleu", "vert"])] if len(t) else t) if len(d)]
    if not L: return None
    d = pd.concat(L); d = d[(d.px >= M) & (d.px < M + PX) & (d.py >= M) & (d.py < M + PX)].copy(); d["E"], d["N"] = e + (d.px - M + .5) * RES, n + B - (d.py - M + .5) * RES; d["bloc"], d["annee"] = f"{e}-{n}", y; return d


if __name__ == "__main__":
    for y in (int(v) for v in sys.argv[1].split(",")):
        with ProcessPoolExecutor(10) as ex: R = pd.concat([d for d in ex.map(job, [(y, b) for b in blocks(4)]) if d is not None], ignore_index=True)
        R["long_m"], R["larg_m"] = R.length * RES, R.width * RES; R.to_csv(OUT / f"longs_{y}.csv", index=False, float_format="%.2f"); print(y, "taches longues écartées", len(R), "| limite", MAX_LEN * RES, "m"); print(pd.crosstab(R.teinte, pd.cut(R.long_m, [0, 4, 6, 10, 20, 1000])).to_string())
