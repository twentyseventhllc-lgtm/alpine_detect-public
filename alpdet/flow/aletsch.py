"""Grosser Aletschgletscher, 1926-2012 : géométrie et bilans pour refaire le cas de Jouvet et Funk (2014).

Grille 50 m, LV95, ligne 0 au nord. Le Gorner (data.py) n'est pas touché.
Sources : ETH SwissGlacierThickness-R2020 (surface 2017, épaisseur) ; surface « 1931 » de Mannerfelt et al. 2022 (photos de
l'Aletsch datées de 1926, ramenées à 1931 par leurs auteurs) ; DHM25 de swisstopo (niveau 1977 d'après GLAMOS) ;
contour SGI 1931 ; changements d'altitude et bilans annuels par tranche d'altitude GLAMOS.
Les surfaces de 1926, 1957, 1980 et 1999 utilisées par l'article (Bauder et al. 2007) ne sont pas publiques. On prend
    s(t) = s2017 + k(t) * (DHM25 - s2017), k(t) = baisse moyenne GLAMOS de t à 2017 / baisse moyenne DHM25 -> 2017 (27,2 m).
Le DHM25 du disque tombe donc vers 1992 (27,2 m est entre 35,0 m en 1980 et 23,0 m en 1999), pas en 1977.
La surface « 1931 » publique n'est pas utilisée : dans l'Aletschfirn elle passe jusqu'à 137 m SOUS celle de 2017 (trous interpolés).
"""
from __future__ import annotations

import csv
import functools
import struct
import warnings

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

from ..tiles import ROOT

DX = 50.0
E0, N1, NX, NY = 2637000.0, 1158000.0, 270, 400
TR = from_origin(E0, N1, DX, DX)
X, Y = E0 + (np.arange(NX) + .5) * DX, N1 - (np.arange(NY) + .5) * DX
X2012, X1926, Z2012 = (2648218.0, 1146353.0), (2639859.0, 1148592.0), 2430.0      # article, LV03 + 2 000 000 / + 1 000 000
T0, T1 = 1926.17, 2012.49                                                        # 4 mars 1926, 27 juin 2012
ZL = 2400.0                                                                      # article : glissement seulement si le LIT est sous 2400 m
SHIFT = (-4.1, 25.2)                                                             # calage du DHM25 sur le rocher (n = 2 130, NMAD 3,1 m, biais 0)
# Hauteur moyenne au-dessus de 2017 (GLAMOS volumechange, B36-26, m) ; la carte dite 1926 dans l'article porte 1927-28 chez GLAMOS
TK, DK = (1926.7, 1957.7, 1980.7, 1999.7, 2009.7, 2017.7), (56.415, 41.637, 34.961, 22.999, 11.730, 0.0)


def grid(path, resampling=Resampling.average, src=None, tr=None):
    if src is None:
        with rasterio.open(path) as s: src, tr = s.read(1).astype(np.float64), s.transform
        src[src <= -9999] = np.nan
    out = np.full((NY, NX), np.nan)
    reproject(src, out, src_transform=tr, dst_transform=TR, src_crs="EPSG:2056", dst_crs="EPSG:2056", src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
    return out


def dhm25(shift=(0.0, 0.0)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(ROOT / "data/dhm25/dhm25_50m_overview.tif") as s: a = s.read(1).astype(np.float64)
    a[a == -9999] = np.nan
    return grid(None, Resampling.bilinear, a, from_origin(479987.5 + 2e6 + shift[0], 73987.5 + 9121 * 25 + 1e6 + shift[1], 15401 * 25 / a.shape[1], 9121 * 25 / a.shape[0]))


def outline(year, ids, off):
    """Masque d'un contour SGI (lecture directe du .shp et du .dbf, pour éviter une dépendance)."""
    p = ROOT / f"data/glamos/sgi{year}/SGI_{year}"; b = open(f"{p}.dbf", "rb").read(); n, hl, rl = struct.unpack("<IHH", b[4:12])
    F, o = [], 32
    while b[o] != 13: F.append((b[o:o + 11].split(b"\0")[0].decode(), b[o + 16])); o += 32
    k0 = 1 + sum(l for f, l in F[:[f for f, _ in F].index("SGI")]); L = dict(F)["SGI"]
    shx, shp = open(f"{p}.shx", "rb").read(), open(f"{p}.shp", "rb").read(); SS = 4; im = Image.new("1", (NX * SS, NY * SS)); acc = np.zeros((NY * SS, NX * SS), bool)
    for i in range(n):
        if b[hl + i * rl + k0:hl + i * rl + k0 + L].decode("latin1").strip() not in ids: continue
        a = struct.unpack(">i", shx[100 + 8 * i:104 + 8 * i])[0] * 2 + 8; np_, nt = struct.unpack("<2i", shp[a + 36:a + 44])
        parts = list(struct.unpack(f"<{np_}i", shp[a + 44:a + 44 + 4 * np_])) + [nt]; pts = np.frombuffer(shp, "<f8", 2 * nt, a + 44 + 4 * np_).reshape(-1, 2)
        for u, v in zip(parts[:-1], parts[1:]):
            q = pts[u:v]; im = Image.new("1", (NX * SS, NY * SS)); ImageDraw.Draw(im).polygon([((x + off[0] - E0) / DX * SS, (N1 - y - off[1]) / DX * SS) for x, y in q], fill=1); acc ^= np.array(im)
    return acc.reshape(NY, SS, NX, SS).mean((1, 3)) > .5


@functools.lru_cache(None)
def base():
    s17 = grid(ROOT / "data/aletsch/B36-26_SwissALTI3D_r2019.tif")
    with rasterio.open(ROOT / "data/aletsch/B36-26_IceThickness.tif") as s: a = s.read(1).astype(float); a[a <= -9999] = 0; H17 = np.nan_to_num(grid(None, Resampling.average, a, s.transform))
    d = dhm25(SHIFT); s17 = np.where(np.isnan(s17), d, s17); m17 = H17 > 5; g73 = outline(1973, {"B36-26"}, (0, 0)); m73 = g73 | m17; autre = outline(1973, {"B36-21", "B36-25", "B36-24"}, (0, 0)) & ~m73      # Mittelaletsch : compté à part depuis 1973
    m31 = outline(1931, {"B36-26"}, (2e6, 1e6)) & ~ndi.binary_dilation(autre, iterations=3) & (ndi.distance_transform_edt(~m17) < 10) | m73
    P = np.where(m73, ndi.gaussian_filter(d - s17, 1.0), 0.0)
    return dict(s17=s17, H17=H17, bed=s17 - H17, P=P, moy=float((d - s17)[g73].mean()), m17=m17, m73=m73, m31=m31, dhm=d)


def k_of(t):
    return np.interp(t, TK, DK) / base()["moy"]


def geom(t, k=None, kf=1.0, hf=1.0):
    """hf : facteur sur l'épaisseur de 2017 (lit plus ou moins profond). Surface lissée et épaisseur à la date t. Les bords libérés depuis sont remplis à l'horizontale depuis la glace voisine."""
    G = base(); k = (k_of(t) if k is None else k) * kf; m = G["m31"] if t < 1945 else G["m73"] if t < 1992 else G["m73"] & (G["P"] > 0) | G["m17"]
    s = G["s17"] + k * G["P"]; i = ndi.distance_transform_edt(~G["m17"], return_distances=False, return_indices=True); voisin = s[i[0], i[1]]
    s = np.where(m & ~G["m17"], np.maximum(s, np.minimum(voisin, G["s17"] + 250)), s); lit = G["s17"] - hf * G["H17"]; s = np.maximum(s, lit); H = np.where(m, s - lit, 0.0); H[H < 5] = 0
    return ndi.gaussian_filter(s, 1.0), H


@functools.lru_cache(None)
def _bins():
    B = {}
    for L in csv.reader(open(ROOT / "data/glamos/massbalance_fixdate_elevationbins.csv", encoding="utf8", errors="ignore")):
        if len(L) > 10 and L[1].strip() == "B36-26": B.setdefault(int(L[4][:4]), []).append((float(L[9]) + 50, float(L[7]) / 1000 / .91))
    z = np.arange(1450.0, 4300, 100); T = {}
    for y, v in B.items():
        v = sorted(v); h, b = np.array(v).T; g = np.interp(z, h, b); lo = z < h[0]; g[lo] = b[0] + (z[lo] - h[0]) * max((b[4] - b[0]) / (h[4] - h[0]), 0); T[y] = g
    return z, T


def balance(z, t, shift=0.0):
    """Bilan annuel mesuré/reconstruit par GLAMOS pour l'Aletsch (m de glace/an) ; l'année y va du 1er octobre y-1 au 30 septembre y."""
    h, T = _bins(); return np.interp(z, h, T[int(np.clip(np.floor(t + .25), 1915, 2026))]) + shift


def at(f, e, n):
    e, n = np.broadcast_arrays(np.asarray(e, float), np.asarray(n, float)); r = ndi.map_coordinates(f, [((N1 - n) / DX - .5).ravel(), ((e - E0) / DX - .5).ravel()], order=1, mode="nearest")
    return r.reshape(e.shape)


if __name__ == "__main__":
    import json
    G = base(); print("baisse moyenne DHM25 -> 2017", round(G["moy"], 2)); J = json.load(open(ROOT / "work/aletsch/papier_figs.json")); e = []
    for t in (1926.2, 1957.7, 1980.7, 1999.7, 2012.5, 2017.7):
        s, H = geom(t); print(t, "k", round(float(k_of(t)), 2), "km2", round((H > 0).sum() * .0025, 1), "km3", round(H.sum() * 2500 / 1e9, 2), "surface au point de 2012", round(float(at(s, *X2012)), 0), "épaisseur", round(float(at(H, *X2012)), 0), "surface au point de 1926", round(float(at(s, *X1926))), "épaisseur", round(float(at(H, *X1926))))
    for y, p in J["points"].items():
        if int(y) in (1926, 2012): continue
        s, H = geom(float(y) + .5); sp, lp = (np.interp(int(y), J["an"], J[q]) for q in ("surface", "lit")); a, b = float(at(s, *p)), float(at(G["bed"], *p)); e.append((a - sp, b - lp)); print(y, "surface ici", round(a), "article", round(sp), "| lit ici", round(b), "article", round(lp))
    e = np.array(e); print("écart surface : moyenne", e[:, 0].mean().round(1), "RMS", np.sqrt((e[:, 0] ** 2).mean()).round(1), "| lit : moyenne", e[:, 1].mean().round(1), "RMS", np.sqrt((e[:, 1] ** 2).mean()).round(1))
    for z in (2000, 2400, 2800, 3000, 3200, 3600): print(z, "bilan m glace/an 1926-57 / 1957-80 / 1980-2000 / 2000-12", [round(float(np.mean([balance(z, y) for y in range(a, b)])), 2) for a, b in ((1926, 1957), (1957, 1980), (1980, 2000), (2000, 2013))])
