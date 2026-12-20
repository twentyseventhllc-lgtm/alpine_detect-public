"""Carte de recherche : où affleurent, de 2025 à 2030, les objets perdus entre 1983 et 2024 ? Et quand ressort une perte de 1985 ?"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from . import data as D
from .emerge import OUT, field, starts
from .history import FILE
from .track import track
from .tune import G

W0, W1 = 2025.5, 2030.5; CSV = OUT / "zones_sortie_2025-2030.csv"
INK, SUB, BG = (11, 11, 11), (82, 81, 78), (252, 252, 251)
RAMP = [(207, 226, 250), (134, 182, 239), (42, 120, 214), (13, 54, 107)]


def job(a):
    i, t0 = a; F = field(i); e, n = starts(F, t0); z0 = F.at(e, n, t0)[0]; k = z0 > 2900; e, n, z0 = e[k], n[k], z0[k]
    r = track(F, e, n, np.full(e.shape, 20.), t0, W1, dt=.5); g = r["sorti"] & (r["t"] >= W0)
    return pd.DataFrame(dict(scenario=i, perdu=t0, E0=e[g], N0=n[g], z0=z0[g], E1=r["E"][g], N1=r["N"][g], z1=F.at(r["E"][g], r["N"][g], 2028.)[0], sortie=r["t"][g]))


def font(sz, bold=False):
    for p, ix in (("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0), ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0)):
        try: return ImageFont.truetype(p, sz, index=ix)
        except OSError: pass
    return ImageFont.load_default(sz)


def base(k, r0, r1, c0, c1):
    s = ndi.zoom(G["s2015"][r0:r1, c0:c1], k, order=1); gy, gx = np.gradient(s, D.DX / k); sh = np.clip(.72 + .45 * (gx * .7 + gy * .7) / np.sqrt(1 + gx ** 2 + gy ** 2), .45, 1)
    return np.dstack([(225 + 30 * (sh - .72) * 2).clip(150, 252)] * 3).astype(np.uint8), s


if __name__ == "__main__":
    with ProcessPoolExecutor(13) as ex: Q = pd.concat(ex.map(job, [(i, y + .6) for i in range(4) for y in range(1983, 2025)]))
    from .track import balance                       # une vraie sortie se fait là où ça fond ; au-dessus, c'est le bord de la carte de glace
    n0 = len(Q); Q = Q[balance(Q.z1.values, 2028., 0.0) < 0]; print("écartés (bord de glace en zone de neige)", n0 - len(Q))
    Q.to_csv(CSV, index=False, float_format="%.1f"); r0, r1, c0, c1 = 4, 165, 0, 238; k = 7
    cell = 2; ny, nx = D.NY // cell, D.NX // cell; cnt = np.zeros((4, ny, nx))
    for i in range(4):
        q = Q[Q.scenario == i]; np.add.at(cnt[i], (((D.N1 - q.N1) / 100).astype(int).clip(0, ny - 1), ((q.E1 - D.E0) / 100).astype(int).clip(0, nx - 1)), 1)
    agree = (np.stack([ndi.uniform_filter(c, 3) * 9 for c in cnt]) >= 2).sum(0); H = np.load(FILE)["H"][3]; ice = H > 5
    agree = np.repeat(np.repeat(agree, cell, 0), cell, 1) * ice
    print("sorties simulées 2025-2030 :", len(Q), "| altitude p10/50/90 par scénario", [np.percentile(Q[Q.scenario == i].z1, [10, 50, 90]).round(0).tolist() for i in range(4)])
    print("surface où 4 scénarios sur 4 s'accordent", (agree == 4).sum() * .0025, "km2 ; au moins 1", (agree > 0).sum() * .0025, "; glace totale", ice.sum() * .0025)
    cov = np.zeros(ice.shape, bool)
    for f in (D.ROOT / "data" / "wms" / "2023").glob("*.jpg"):
        e, n = (int(v) for v in f.name.split("_")[2].split("-")); cov |= (np.abs(D.X[None] - e * 1000 - 500) < 500) & (np.abs(D.Y[:, None] - n * 1000 - 500) < 500)
    print("zone 4/4 déjà couverte par nos photos à 50 cm :", (100 * cov[agree == 4].mean()).round(0), "%")
    b = Q.assign(bande=(Q.z1 // 200 * 200).astype(int)).groupby("bande").agg(n=("z1", "size"), perdu_med=("perdu", "median"), perdu_min=("perdu", "min"), z0_med=("z0", "median")).round(0); b["part_%"] = (100 * b.n / b.n.sum()).round(0); print(b)

    img, s = base(k, r0, r1, c0, c1); o = img.astype(float); ic = ndi.zoom(ice[r0:r1, c0:c1].astype(float), k, order=1) > .5; o[ic] = o[ic] * .25 + np.array((246, 248, 250)) * .75
    a = ndi.zoom(agree[r0:r1, c0:c1], k, order=0)
    for v in (1, 2, 3, 4): m = a == v; o[m] = o[m] * .12 + np.array(RAMP[v - 1]) * .88
    for z in range(2400, 4600, 200):
        f = s - z; ed = (np.sign(f) != np.sign(np.roll(f, 1, 0))) | (np.sign(f) != np.sign(np.roll(f, 1, 1))); o[ed] = o[ed] * .6 + np.array((90, 90, 90)) * .4
    ed = ic ^ ndi.binary_erosion(ic, iterations=2); o[ed] = (90, 100, 110)
    w, h = o.shape[1], o.shape[0]; T = 150; B = 130; P = Image.new("RGB", (w + 60, h + T + B), BG); P.paste(Image.fromarray(o.clip(0, 255).astype(np.uint8)), (30, T)); d = ImageDraw.Draw(P)
    d.text((30, 26), "Gorner: where recent losses should surface, 2025 to 2030", font=font(40, True), fill=INK)
    d.text((30, 80), "Model result. Objects lost in a 20 m deep crevasse above 2,900 m, any year from 1983 to 2024. Every starting place counts equally.", font=font(23), fill=SUB)
    d.text((30, 110), "Lines mark elevation every 200 m. North is up.", font=font(23), fill=SUB)
    xy = lambda e, n: (30 + ((e - D.E0) / 50 - c0) * k, T + ((D.N1 - n) / 50 - r0) * k)
    for e, n, t in ((2623250, 1091050, "Glacier front"), (2625000, 1091500, "Tongue: older losses"), (2629900, 1087750, "Grenz glacier"), (2632350, 1091750, "Gorner glacier")):
        x, y = xy(e, n); f = font(25, True); bb = d.textbbox((x, y), t, font=f); d.rectangle((bb[0] - 7, bb[1] - 5, bb[2] + 7, bb[3] + 5), fill=(255, 255, 255)); d.text((x, y), t, font=f, fill=INK)
    for z in (2600, 3400, 3800):
        f = np.abs(s - z); f[~ic] = 1e9; c = np.argwhere(f < 3)
        if len(c): y, x = c[len(c) // 3]; d.text((30 + x, T + y - 10), f"{z} m", font=font(19), fill=(60, 60, 60), stroke_width=3, stroke_fill=(255, 255, 255))
    y = T + h + 30; x = 30; d.text((x, y), "Model versions that agree:", font=font(23), fill=INK); x += 300
    for v, t in enumerate(("1 of 4", "2 of 4", "3 of 4", "all 4")): d.rectangle((x, y + 1, x + 34, y + 27), fill=RAMP[v], outline=(150, 150, 150)); d.text((x + 44, y), t, font=font(23), fill=INK); x += 150
    L = 2000 / 50 * k; d.line((w + 30 - L, y + 8, w + 30, y + 8), fill=INK, width=4); d.text((w + 30 - L / 2 - 22, y + 18), "2 km", font=font(23), fill=INK)
    d.text((30, y + 52), "Height data: swisstopo. Ice thickness: ETH Zurich. Snow and melt: GLAMOS (neighbouring Findel glacier).", font=font(20), fill=SUB); P.save(OUT / "carte_recherche_2025-2030.png"); print(P.size)
