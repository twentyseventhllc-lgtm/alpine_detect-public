"""Recherche d'objets colorés dans la zone de sortie prévue par le modèle (25 cm, service de cartes swisstopo).

    python -m alpdet.zone fetch 2023      télécharge les blocs de 250 m (registre et limite de 5 Go respectés)
    python -m alpdet.zone inject          objets plantés dans ces images : que trouve-t-on vraiment ici ?
    python -m alpdet.zone detect 2023     candidats rouge / orange / jaune / bleu / rose

ZONE=langue devant la commande : les 40 blocs de la langue où dériveraient les objets sortis avant la photo (outputs/zone_langue).
ZONE=haut : les 40 blocs que seul le modèle à surface mobile désigne, pas encore fouillés (outputs/zone_haut).
"""
from __future__ import annotations

import datetime
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .tiles import ROOT
from .wms import LEDGER, LIMIT, total

B, PX, RES = 250, 1000, 0.25
LANGUE = os.environ.get("ZONE") == "langue"
HAUT = os.environ.get("ZONE") == "haut"
DIR, OUT = ROOT / "data" / "wms25", ROOT / "outputs" / ("zone_langue" if LANGUE else "zone_haut" if HAUT else "zone")
MOSAIC = ROOT.parent.with_name(ROOT.parent.name.strip()) / "gorner_2023_mosaic" / "gorner_2023_mosaic_10cm.tif"
URL = ("https://wms.geo.admin.ch/?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS=ch.swisstopo.swissimage-product&STYLES=&CRS=EPSG:2056"
       "&BBOX={e},{n},{e1},{n1}&WIDTH={px}&HEIGHT={px}&FORMAT=image/jpeg&TIME={y}")


def zone():
    """Accord des 4 scénarios (0 à 4) sur la grille de 50 m, et coordonnées des mailles."""
    from .flow import data as D
    return np.load(ROOT / "work" / "zone_accord.npy"), D.X, D.Y


def blocks(level=4, min_cells=2):
    if LANGUE: return sorted(tuple(int(v) for v in t.strip("()").split(",")) for t in pd.read_csv(ROOT / "outputs" / "cas_reels" / "blocs_langue.csv").b[:40])
    if HAUT and not LANGUE: return sorted((int(e), int(n)) for e, n in pd.read_csv(ROOT / "outputs/zone_haut/blocs.csv").values)
    a, X, Y = zone(); r, c = np.nonzero(a >= level); k = pd.Series(list(zip((X[c] // B * B).astype(int), (Y[r] // B * B).astype(int)))).value_counts()
    return sorted(t for t, n in k.items() if n >= min_cells)


def level_at(e, n):
    a, X, Y = zone(); c = ((np.asarray(e) - X[0] + 25) // 50).astype(int).clip(0, a.shape[1] - 1); r = ((Y[0] + 25 - np.asarray(n)) // 50).astype(int).clip(0, a.shape[0] - 1); return a[r, c]


def grab(y, e, n, m, px):
    u = URL.format(e=e, n=n, e1=e + m, n1=n + m, px=px, y=y)
    for k in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
            if b[:2] == b"\xff\xd8": return b
        except OSError: pass
        time.sleep(2 * (k + 1))
    return None


def log(name, size):
    with LEDGER.open("a") as f: f.write(f"{name},{size},{datetime.datetime.now().isoformat(timespec='seconds')}\n")


def local(y, e, n):
    """Bloc tiré de la mosaïque 2023 à 10 cm déjà sur le disque, ramené à 25 cm et compressé comme le service de cartes."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    if y != 2023 or not MOSAIC.exists(): return False
    with rasterio.open(MOSAIC) as s:
        b = s.bounds
        if not (b.left <= e and e + B <= b.right and b.bottom <= n and n + B <= b.top): return False
        a = s.read((1, 2, 3), window=from_bounds(e, n, e + B, n + B, s.transform), out_shape=(3, PX, PX), resampling=Resampling.average)
    if (a.max(0) == 0).mean() > .01: return False
    return cv2.imwrite(str(DIR / str(y) / f"{e}-{n}.jpg"), np.moveaxis(a, 0, -1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 89])


def fetch(y, level=4):
    (DIR / str(y)).mkdir(parents=True, exist_ok=True); print(y, "pris sur le disque :", sum(bool(local(y, e, n)) for e, n in blocks(level) if not (DIR / str(y) / f"{e}-{n}.jpg").exists()))
    todo = [(e, n) for e, n in blocks(level) if not (DIR / str(y) / f"{e}-{n}.jpg").exists()]; (DIR / str(y)).mkdir(parents=True, exist_ok=True); got = bad = 0
    for i in range(0, len(todo), 12):
        if total() + len(todo[i:i + 12]) * .28e6 > LIMIT: print("limite proche : arrêt,", len(todo) - i, "blocs non pris"); break
        with ThreadPoolExecutor(6) as ex: R = list(ex.map(lambda t: grab(y, *t, B, PX), todo[i:i + 12]))
        s = 0
        for (e, n), b in zip(todo[i:i + 12], R):
            if b: (DIR / str(y) / f"{e}-{n}.jpg").write_bytes(b); s += len(b); got += 1
            else: bad += 1
        log(f"wms25_{'langue_' if LANGUE else 'haut_' if HAUT else ''}{y}_lot{i // 12}", s)
    print(y, "blocs voulus", len(blocks(level)), "pris", got, "échecs", bad, "| total", round(total() / 1e9, 3), "Go")


def load(y, e, n):
    f = DIR / str(y) / f"{e}-{n}.jpg"; return cv2.imread(str(f))[..., ::-1].copy() if f.exists() else None


M = 100                                                   # marge (px) prise dans les blocs voisins
COL = {"rouge": (190, 40, 40), "orange": (225, 120, 40), "jaune": (215, 190, 60), "bleu": (40, 70, 160), "rose": (200, 70, 130), "vert": (40, 130, 70),
       "rouge délavé": (170, 115, 110), "orange délavé": (195, 155, 120), "bleu délavé": (105, 125, 165)}
CLASSES = ("rouge", "orange", "jaune", "bleu", "rose", "vert")


def padded(y, e, n):
    """Bloc de 250 m avec une marge prise chez les voisins (miroir s'il n'y en a pas)."""
    a = load(y, e, n)
    if a is None: return None
    o = np.pad(a, ((M, M), (M, M), (0, 0)), mode="reflect")
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not (dx or dy): continue
            b = load(y, e + dx * B, n - dy * B)
            if b is None: continue
            rs, cs = {-1: slice(0, M), 0: slice(M, M + PX), 1: slice(M + PX, None)}[dy], {-1: slice(0, M), 0: slice(M, M + PX), 1: slice(M + PX, None)}[dx]
            q = {-1: slice(PX - M, PX), 0: slice(0, PX), 1: slice(0, M)}; o[rs, cs] = b[q[dy], q[dx]]
    return o


LOW, HIGH = 3.0, 4.5                                     # plus sensible que sur les TIFF (5 / 8) : la compression éteint les couleurs


def candidates(img, low=None, high=None):
    """Taches colorées : position, teinte, chroma, écart de chrominance au fond local."""
    from .detect import color_anomaly_candidates
    df, lab, (d, a8, b8, ma, mb) = color_anomaly_candidates(img, low=low or LOW, high=high or HIGH, return_maps=True)
    if not len(df): return df
    pk = np.array(ndi.maximum_position(d, lab, df.comp.values), int).reshape(-1, 2); r, c = pk.T
    ao, bo = a8[r, c].astype(float) - 128, b8[r, c].astype(float) - 128; ab, bb = ma[r, c] - 128., mb[r, c] - 128.
    df["d_peak"], df["chroma"], df["hue"] = d[r, c], np.hypot(ao, bo), np.degrees(np.arctan2(bo, ao)) % 360
    df["dchroma"], df["dhue"] = np.hypot(ao - ab, bo - bb), np.degrees(np.arctan2(bo - bb, ao - ab)) % 360
    df["L"] = cv2.cvtColor(img[r, c][None], cv2.COLOR_RGB2LAB)[0, :, 0]; h = np.where(df.dhue < 15, df.dhue + 360, df.dhue)
    df["teinte"] = np.select([(h >= 15) & (h < 50), (h >= 50) & (h < 80), (h >= 80) & (h < 110), (h >= 110) & (h < 200), (h >= 200) & (h < 330)], ["rouge", "orange", "jaune", "vert", "bleu"], "rose")
    return df


def reencode(img, q=89):
    """Même compression que le service de cartes : qualité ~89, couleurs à demi-résolution (4:2:0)."""
    return cv2.imdecode(cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)[..., ::-1].copy()


def _inj(a):
    from .inject import degrade, render
    (e, n), seed = a; cv2.setNumThreads(1); rng = np.random.default_rng(seed); bg = load(2023, e, n); ys, xs = np.mgrid[60:PX - 60:56, 60:PX - 60:56]; k = ys.size
    o = pd.DataFrame(dict(cx=xs.ravel() + rng.uniform(-8, 8, k), cy=ys.ravel() + rng.uniform(-8, 8, k), color=rng.choice(list(COL), k), length_m=rng.choice([.5, .75, 1., 1.25, 1.5, 2., 3.], k)))
    f = rng.uniform(.8, 1.15, k); o["rgb"] = [tuple(np.clip(np.array(COL[c]) * g, 0, 255)) for c, g in zip(o.color, f)]; o["length_px"] = o.length_m / RES; o["width_px"] = o.length_px / 2.4
    o["height_m"] = np.clip(o.length_m * .3, .1, .6); o["theta"] = rng.uniform(0, np.pi, k); img = reencode(degrade(render(bg, o, (-.315, -.949)))); d = union(img)
    t = cKDTree(d[["cx", "cy"]].values); dist, j = t.query(o[["cx", "cy"]].values); hit = dist <= np.maximum(2., o.length_px / 2)
    for c in ("dchroma", "d_peak", "dhue", "teinte", "L"): o[c] = np.where(hit, d[c].values[j], "" if c == "teinte" else np.nan)
    o["vu"] = hit; o["bloc"] = f"{e}-{n}"; return o.drop(columns="rgb")


def _det(a):
    y, (e, n) = a; cv2.setNumThreads(1); img = padded(y, e, n)
    if img is None: return None
    d = union(img)
    if not len(d): return None
    d = d[(d.cx >= M) & (d.cx < M + PX) & (d.cy >= M) & (d.cy < M + PX)].copy(); d["E"] = e + (d.cx - M + .5) * RES; d["N"] = n + B - (d.cy - M + .5) * RES; d["bloc"] = f"{e}-{n}"; d["annee"] = y; return d


def union(img):
    """Deux réglages réunis : sensible (3 / 4,5) pour les petits objets, strict (5 / 8) pour les grands et pour le bleu et le vert."""
    a, b = candidates(img, LOW, HIGH), candidates(img, 5., 8.); warm = ("rouge", "orange", "jaune", "rose")
    a = a[a.teinte.isin(warm)] if len(a) else a
    if not len(a) or not len(b): return a if len(a) else b
    d, _ = cKDTree(a[["cx", "cy"]].values).query(b[["cx", "cy"]].values); return pd.concat([a, b[d > 6]], ignore_index=True)


def inject():
    from concurrent.futures import ProcessPoolExecutor
    Bk = blocks(4)[::1 if LANGUE or HAUT else 4]
    with ProcessPoolExecutor(12) as ex: R = pd.concat(ex.map(_inj, [(b, i) for i, b in enumerate(Bk)]))
    OUT.mkdir(parents=True, exist_ok=True); R.to_csv(OUT / "injection.csv", index=False, float_format="%.2f"); return R


def detect(y):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(12) as ex: R = pd.concat([d for d in ex.map(_det, [(y, b) for b in blocks(4)]) if d is not None], ignore_index=True)
    R["accord"] = level_at(R.E, R.N); OUT.mkdir(parents=True, exist_ok=True); R.to_csv(OUT / f"couleur_{y}.csv", index=False, float_format="%.2f"); return R


if __name__ == "__main__":
    if sys.argv[1] == "inject":
        R = inject(); print("objets plantés", len(R), "\npart trouvée, toutes teintes"); print((100 * R.pivot_table(index="color", columns="length_m", values="vu")).round(0).to_string())
        print("écart de chroma médian des objets trouvés"); print(R[R.vu].assign(dchroma=lambda d: d.dchroma.astype(float)).pivot_table(index="color", columns="length_m", values="dchroma", aggfunc="median").round(0).to_string())
    if sys.argv[1] == "detect":
        for y in sys.argv[2].split(","):
            R = detect(int(y)); print(y, "candidats", len(R)); print(pd.crosstab(R.teinte, pd.cut(R.dchroma.astype(float), [0, 8, 12, 16, 20, 25, 30, 40, 200])).to_string())
    if sys.argv[1] == "fetch":
        for y in sys.argv[2].split(","): fetch(int(y), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
