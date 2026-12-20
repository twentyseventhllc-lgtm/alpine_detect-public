"""Test à l'aveugle du tri à l'œil : objets plantés mélangés à de vrais candidats, même traitement d'image, réponses cachées.

    python -m alpdet.zone_blind make <dossier> <graine>     planches numérotées ; la clé va dans outputs/zone/aveugle_cle.csv
    python -m alpdet.zone_blind score 3,17,42,...           numéros jugés « objet fabriqué »"""
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from .zone import COL, OUT, PX, RES, blocks, load, reencode, union


def job(a):
    from .inject import degrade, render
    (e, n), seed = a; cv2.setNumThreads(1); g = np.random.default_rng(seed); bg = load(2023, e, n); ys, xs = np.mgrid[120:PX - 100:190, 120:PX - 100:190]; k = ys.size
    o = pd.DataFrame(dict(cx=xs.ravel() + g.uniform(-40, 40, k), cy=ys.ravel() + g.uniform(-40, 40, k), color=g.choice(list(COL), k), length_m=g.choice([.75, 1., 1.25, 1.5, 2.], k))); s = g.uniform(.8, 1.15, k)
    o["rgb"] = [tuple(np.clip(np.array(COL[c]) * f, 0, 255)) for c, f in zip(o.color, s)]; o["length_px"] = o.length_m / RES; o["width_px"] = o.length_px / 2.4; o["height_m"] = np.clip(o.length_m * .3, .1, .6); o["theta"] = g.uniform(0, np.pi, k)
    im = reencode(degrade(render(bg, o, (-.315, -.949)))); d = union(im); d = d[(d.cx > 30) & (d.cx < PX - 30) & (d.cy > 30) & (d.cy < PX - 30)]
    if not len(d): return []
    q, j = cKDTree(o[["cx", "cy"]].values).query(d[["cx", "cy"]].values); R = []
    for (i, r), dist, m in zip(d.iterrows(), q, j):
        p = dist <= max(2., o.length_px[m] / 2)
        if not p and dist < 40: continue
        x, y = int(round(r.cx)), int(round(r.cy)); R.append((im[y - 24:y + 24, x - 24:x + 24].copy(), dict(plante=p, couleur=o.color[m] if p else "", length_m=o.length_m[m] if p else np.nan, teinte=r.teinte, dchroma=r.dchroma, bloc=f"{e}-{n}")))
    return R


if __name__ == "__main__":
    K = OUT / "aveugle_cle.csv"
    if sys.argv[1] == "make":
        out, seed = sys.argv[2], int(sys.argv[3]); g = np.random.default_rng(seed); B = blocks(4)
        with ProcessPoolExecutor(13) as ex: R = [r for l in ex.map(job, [(b, seed * 1000 + i) for i, b in enumerate(B)]) for r in l]
        P = [r for r in R if r[1]["plante"]]; V = [r for r in R if not r[1]["plante"]]; n = int(g.integers(45, 95)); L = [P[i] for i in g.choice(len(P), n, False)] + [V[i] for i in g.choice(len(V), 216 - n, False)]; L = [L[i] for i in g.permutation(216)]
        pd.DataFrame([dict(num=i, **r[1]) for i, r in enumerate(L)]).to_csv(K, index=False); f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        for s in (0, 1):
            W = Image.new("RGB", (12 * 160, 9 * 176), "white"); d = ImageDraw.Draw(W)
            for k in range(108): x, y = k % 12 * 160, k // 12 * 176; W.paste(Image.fromarray(L[s * 108 + k][0]).resize((156, 156), Image.LANCZOS), (x, y + 16)); d.text((x + 2, y), str(s * 108 + k), font=f, fill="black")
            W.save(f"{out}/aveugle_{s}.png")
        print("planches faites")
    else:
        k = pd.read_csv(K); k["choisi"] = k.num.isin([int(i) for i in sys.argv[2].split(",")]); k.to_csv(OUT / "aveugle_resultat.csv", index=False); p = k[k.plante]
        print("plantés", len(p), "reconnus", int(p.choisi.sum()), "| vrais candidats", int((~k.plante).sum()), "pris à tort", int((k.choisi & ~k.plante).sum()))
        print((100 * p.pivot_table(index="couleur", columns="length_m", values="choisi")).round(0).to_string()); print(p.pivot_table(index="couleur", columns="length_m", values="choisi", aggfunc="count").to_string()); print("pris à tort :", k[k.choisi & ~k.plante].num.tolist()); print("ratés :", p[~p.choisi][["num", "couleur", "length_m", "dchroma"]].to_string(index=False))
