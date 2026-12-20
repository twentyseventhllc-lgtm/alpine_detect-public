"""Suivi de la glace : déplacement de surface entre deux campagnes, par corrélation d'images.

    python -m alpdet.icetrack --bbox 2626000,1091000,2627000,1092000          # un carreau
    python -m alpdet.icetrack --bbox 2623000,1091000,2628000,1092000          # toute la rangée

Principe : autour de chaque point d'une grille, on découpe un motif dans l'image ancienne et on le
cherche dans l'image récente, dans une large fenêtre. Le recalage habituel (coreg.py) suppose un sol
fixe et s'arrête à 5 m ; ici on cherche jusqu'à SEARCH_M_YR mètres par an.

Garde-fous, tous nécessaires pour qu'un vecteur soit gardé :
- corrélation du pic et écart avec le deuxième pic ;
- aller-retour : en repartant de l'arrivée, on doit retomber sur le départ ;
- accord avec les voisins (médiane locale).
Le décalage médian du rocher, hors glacier, est retiré : c'est l'erreur de calage entre campagnes.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .tiles import ROOT

RES = 0.5            # m par pixel de travail
TEMPLATE_M = 80.0    # côté du motif
STEP_M = 20.0        # pas de la grille
SEARCH_M_YR = 35.0   # déplacement maximal cherché, en m/an
MIN_NCC = 0.20       # bas, mais l'aller-retour et les voisins font le tri (voir icetrack_test null)
MIN_PEAK_GAP = 0.02  # écart de corrélation avec le deuxième pic
GUIDED_R_M = 10.0    # 2e passe : rayon de recherche autour du déplacement des voisins
GUIDED_NEIGH_M = 2.5 # 2e passe : tolérance aux voisins, plus stricte
MAX_FB_M = 2.0       # tolérance de l'aller-retour
MAX_NEIGH_M = 4.0    # écart toléré à la médiane des voisins
MIN_ISLAND = 25      # points ; plus petit, un groupe isolé est jugé non fiable
BUFFER_M = 120.0     # bande écartée autour de la glace (moraine, glace couverte)
OUT = ROOT / "outputs" / "glacier"


def mosaic(year: int, bbox, res: float = RES) -> np.ndarray:
    """RGB uint8 de l'emprise (e0, n0, e1, n1) ; 0 là où il n'y a pas de carreau."""
    e0, n0, e1, n1 = bbox
    out = np.zeros((int(round((n1 - n0) / res)), int(round((e1 - e0) / res)), 3), np.uint8)
    side = int(round(1000 / res))
    for e in range(int(e0 // 1000), int(np.ceil(e1 / 1000))):
        for n in range(int(n0 // 1000), int(np.ceil(n1 / 1000))):
            f = ROOT / "data" / "raw" / str(year) / f"swissimage_{year}_{e}-{n}.tif"
            j = ROOT / "data" / "wms" / str(year) / f"swissimage_{year}_{e}-{n}_50cm.jpg"
            if f.exists():
                with rasterio.open(f) as s:
                    a = np.moveaxis(s.read([1, 2, 3], out_shape=(3, side, side), resampling=Resampling.average), 0, -1)
            elif j.exists():   # même image servie à 50 cm (voir wms.py), écart de position mesuré : 1 cm au plus
                a = cv2.resize(cv2.imread(str(j))[..., ::-1], (side, side), interpolation=cv2.INTER_AREA)
            else:
                continue
            x0, y0 = int(round((e * 1000 - e0) / res)), int(round((n1 - (n + 1) * 1000) / res))
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, out.shape[1]), min(y0 + side, out.shape[0])
            if xa < xb and ya < yb:
                out[ya:yb, xa:xb] = a[ya - y0:yb - y0, xa - x0:xb - x0]
    return out


def feature(rgb: np.ndarray) -> np.ndarray:
    """Texture locale normalisée : enlève l'éclairage et la teinte, garde crevasses, chenaux et blocs."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    s = 8.0 / RES
    hp = g - cv2.GaussianBlur(g, (0, 0), s)
    sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 2 * s)) + 2.0
    return np.clip(hp / sd, -3, 3).astype(np.float32)


def ice_mask(rgb: np.ndarray, res: float = RES) -> np.ndarray:
    """Glace nue : claire et neutre à bleutée. Le talus de moraine est presque aussi clair, mais jaunâtre.

    La glace couverte de débris est ratée. Seuils fixés sur des zones repères de 2017, 2020 et 2023.
    """
    f = cv2.resize(rgb, None, fx=res / 2, fy=res / 2, interpolation=cv2.INTER_AREA)   # 2 m par pixel
    f = cv2.GaussianBlur(f, (0, 0), 3).astype(np.float32)
    lo, b_r = f.min(-1), f[..., 2] - f[..., 0]
    m = ((lo > 170) & (b_r > -2.0)) | (lo > 208)
    el = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, el(9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(15))
    lab, n = ndi.label(m)
    if n:
        size = ndi.sum(m, lab, range(1, n + 1))
        m = ndi.binary_fill_holes(np.isin(lab, 1 + np.flatnonzero(size > 0.05 * size.max()))).astype(np.uint8)
    return cv2.resize(m.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def _subpix(c, y, x):
    """Sommet d'une parabole autour du pic entier."""
    def v(a, b, d):
        q = a - 2 * b + d
        return 0.0 if abs(q) < 1e-9 else float(np.clip(0.5 * (a - d) / q, -0.5, 0.5))
    dy = v(c[y - 1, x], c[y, x], c[y + 1, x]) if 0 < y < c.shape[0] - 1 else 0.0
    dx = v(c[y, x - 1], c[y, x], c[y, x + 1]) if 0 < x < c.shape[1] - 1 else 0.0
    return y + dy, x + dx


def match(A, B, cy, cx, half, R, gy=0.0, gx=0.0):
    """Motif de A centré en (cy, cx) cherché dans B à ± R px autour de (cy+gy, cx+gx). -> dy, dx, ncc, écart."""
    h, w = A.shape
    iy, ix, oy, ox = int(round(cy)), int(round(cx)), int(round(cy + gy)), int(round(cx + gx))
    if iy - half < 0 or ix - half < 0 or iy + half > h or ix + half > w:
        return None
    y0, x0, y1, x1 = max(oy - half - R, 0), max(ox - half - R, 0), min(oy + half + R, h), min(ox + half + R, w)
    if y1 - y0 < 2 * half + 3 or x1 - x0 < 2 * half + 3:
        return None
    t = np.ascontiguousarray(A[iy - half:iy + half, ix - half:ix + half])
    if t.std() < 0.05:
        return None
    c = cv2.matchTemplate(np.ascontiguousarray(B[y0:y1, x0:x1]), t, cv2.TM_CCOEFF_NORMED)
    py, px = np.unravel_index(int(c.argmax()), c.shape)
    border = py in (0, c.shape[0] - 1) or px in (0, c.shape[1] - 1)
    best = float(c[py, px])
    r = int(8 / RES)
    c2 = c.copy(); c2[max(py - r, 0):py + r + 1, max(px - r, 0):px + r + 1] = -1
    sy, sx = _subpix(c, py, px)
    return sy + y0 + half - iy, sx + x0 + half - ix, best, best - float(c2.max()), border


_G = {}


def _init(fa, fb):
    cv2.setNumThreads(1)
    _G["A"], _G["B"] = np.load(fa, mmap_mode="r"), np.load(fb, mmap_mode="r")   # partagé entre processus


def _one(a):
    cy, cx, half, R, gy, gx = a
    m = match(_G["A"], _G["B"], cy, cx, half, R, gy, gx)
    if m is None:
        return None
    dy, dx, ncc, gap, border = m
    b = match(_G["B"], _G["A"], cy + dy, cx + dx, half, R, -dy, -dx)
    # l'aller-retour part d'un pixel entier : on corrige de l'arrondi
    fb = np.nan if b is None else float(np.hypot(b[0] + dy, b[1] + dx))
    return cy, cx, dy, dx, ncc, gap, fb, border


def track(rgb0, rgb1, bbox, years: float, workers: int = 8, guide: pd.DataFrame | None = None,
          search: float | None = None) -> pd.DataFrame:
    """Vecteurs bruts (m) sur la grille, avec les indicateurs de qualité.

    `guide` (colonnes y, x, dy, dx) : 2e passe, recherche limitée à GUIDED_R_M autour d'un déplacement attendu.
    """
    A, B = feature(rgb0), feature(rgb1)
    half, R, st = int(TEMPLATE_M / RES / 2), int((search or SEARCH_M_YR) * years / RES), int(STEP_M / RES)
    h, w = A.shape
    if guide is None:
        pts = [(y, x, half, R, 0.0, 0.0) for y in range(half, h - half + 1, st) for x in range(half, w - half + 1, st)]
    else:
        pts = [(int(q.y), int(q.x), half, int(GUIDED_R_M / RES), q.dy, q.dx) for q in guide.itertuples()]
    # pas de motif à cheval sur une zone sans image : son bord, immobile, donnerait de fausses vitesses nulles
    void = cv2.boxFilter((rgb0.max(-1) == 0).astype(np.float32), -1, (2 * half + 33, 2 * half + 33), borderType=cv2.BORDER_REPLICATE)
    pts = [q for q in pts if void[q[0], q[1]] < 0.002]
    with tempfile.TemporaryDirectory() as td:
        fa, fb = f"{td}/a.npy", f"{td}/b.npy"
        np.save(fa, A); np.save(fb, B)
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(fa, fb)) as ex:
            r = [q for q in ex.map(_one, pts, chunksize=32) if q is not None]
    d = pd.DataFrame(r, columns=["y", "x", "dy", "dx", "ncc", "gap", "fb", "border"])
    d["E"], d["N"] = bbox[0] + d.x * RES, bbox[3] - d.y * RES
    d["dE"], d["dN"], d["fb_m"] = d.dx * RES, -d.dy * RES, d.fb * RES
    return d


def classify(d: pd.DataFrame, ice0: np.ndarray, ice1: np.ndarray) -> pd.DataFrame:
    """Surface : glace (dans l'image ancienne), rocher (loin de toute glace), bordure (entre les deux)."""
    iy, ix = d.y.astype(int).clip(0, ice0.shape[0] - 1), d.x.astype(int).clip(0, ice0.shape[1] - 1)
    far = ndi.distance_transform_edt(~(ice0 | ice1)) * RES
    d["surface"] = np.where(ice0[iy, ix], "glace", np.where(far[iy, ix] > BUFFER_M, "rocher", "bordure"))
    return d


def quality(d: pd.DataFrame) -> pd.DataFrame:
    ok = (d.ncc >= MIN_NCC) & (d.gap >= MIN_PEAK_GAP) & (d.fb_m <= MAX_FB_M) & ~d.border.astype(bool)
    d["ok_pic"] = ok
    d["ecart_voisins"] = np.nan
    # la comparaison se fait entre points d'une même surface : le rocher ne doit pas tirer la glace vers 0
    for _, g in d[ok].groupby("surface"):
        if len(g) < 5:
            continue
        idx = cKDTree(g[["E", "N"]].to_numpy()).query_ball_point(g[["E", "N"]].to_numpy(), 3 * STEP_M)
        v = g[["dE", "dN"]].to_numpy()
        e = [np.hypot(*(v[i] - np.median(v[j], 0))) if len(j) >= 5 else np.nan for i, j in enumerate(idx)]
        d.loc[g.index, "ecart_voisins"] = e
    d["ok"] = ok & (d.ecart_voisins <= MAX_NEIGH_M)
    return d


def guided_pass(d: pd.DataFrame, a, b, bbox, years, workers=8) -> pd.DataFrame:
    """Reprend les points de glace rejetés, en cherchant près du déplacement médian des voisins gardés."""
    d["passe"] = 1
    for _ in range(3):   # les points gardés servent de voisins au tour suivant
        good, bad = d[d.ok & (d.surface == "glace")], d[~d.ok & (d.surface == "glace")]
        if len(good) < 10 or not len(bad):
            break
        idx = cKDTree(good[["E", "N"]].to_numpy()).query_ball_point(bad[["E", "N"]].to_numpy(), 4 * STEP_M)
        v = good[["dy", "dx"]].to_numpy()
        pred = np.array([np.median(v[j], 0) if len(j) >= 4 else (np.nan, np.nan) for j in idx])
        g = bad[["y", "x"]].assign(dy=pred[:, 0], dx=pred[:, 1]).dropna()
        if not len(g):
            break
        r = track(a, b, bbox, years, workers, guide=g).merge(g, on=["y", "x"], suffixes=("", "_p"))
        r["ecart_voisins"] = np.hypot(r.dy - r.dy_p, r.dx - r.dx_p) * RES
        r = r[(r.ncc >= MIN_NCC) & (r.gap >= MIN_PEAK_GAP) & (r.fb_m <= MAX_FB_M) & ~r.border.astype(bool)
              & (r.ecart_voisins <= GUIDED_NEIGH_M)]
        if not len(r):
            break
        r["ok_pic"], r["ok"], r["passe"], r["surface"] = True, True, 2, "glace"
        key = pd.MultiIndex.from_frame(r[["y", "x"]])
        d = pd.concat([d[~pd.MultiIndex.from_frame(d[["y", "x"]]).isin(key)], r[d.columns]], ignore_index=True)
    return d.sort_values(["y", "x"], ignore_index=True)


def drop_islands(d: pd.DataFrame) -> pd.DataFrame:
    """Retire les petits groupes isolés : les motifs se recouvrent, donc de faux voisins peuvent s'accorder entre eux."""
    i, j = ((d.E - d.E.min()) / STEP_M).round().astype(int), ((d.N - d.N.min()) / STEP_M).round().astype(int)
    g = np.zeros((j.max() + 1, i.max() + 1), bool); g[j[d.ok], i[d.ok]] = True
    lab, n = ndi.label(g, np.ones((3, 3)))
    size = np.r_[0, ndi.sum(g, lab, range(1, n + 1))] if n else np.zeros(1)
    d["ok"] = d.ok & (size[lab[j, i]] >= MIN_ISLAND)
    return d


def remove_rock_offset(d: pd.DataFrame) -> dict:
    r = d[d.ok & (d.surface == "rocher")]
    if len(r) < 20:
        d["dE_c"], d["dN_c"] = d.dE, d.dN
        return dict(n_rocher=int(len(r)), corrige=False)
    oE, oN = float(r.dE.median()), float(r.dN.median())
    d["dE_c"], d["dN_c"] = d.dE - oE, d.dN - oN
    res = np.hypot(r.dE - oE, r.dN - oN)
    return dict(n_rocher=int(len(r)), corrige=True, decalage_E_m=round(oE, 3), decalage_N_m=round(oN, 3),
                residu_median_m=round(float(res.median()), 3), residu_p90_m=round(float(res.quantile(.9)), 3))


def pair(y0: int, y1: int, bbox, years: float | None = None, workers: int = 8, search: float | None = None):
    years = years or float(y1 - y0)
    a, b = mosaic(y0, bbox), mosaic(y1, bbox)
    d = quality(classify(track(a, b, bbox, years, workers, search=search), ice_mask(a), ice_mask(b)))
    d = drop_islands(guided_pass(d, a, b, bbox, years, workers))
    rock = remove_rock_offset(d)
    d["dep_m"] = np.hypot(d.dE_c, d.dN_c)
    d["v_m_an"] = d.dep_m / years
    g = d[d.surface == "glace"]; k = g[g.ok]
    s = dict(paire=f"{y0}-{y1}", intervalle_ans=round(years, 3), rocher=rock, n_glace=int(len(g)), n_glace_ok=int(len(k)),
             n_passe2=int((k.passe == 2).sum()), part_ok=round(len(k) / max(len(g), 1), 3))
    if len(k):
        s |= dict(v_mediane=round(float(k.v_m_an.median()), 2), v_p10=round(float(k.v_m_an.quantile(.1)), 2),
                  v_p90=round(float(k.v_m_an.quantile(.9)), 2))
    return d, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", default="2623000,1091000,2628000,1092000")
    ap.add_argument("--pairs", default="2017-2020,2020-2023,2017-2023")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--search", type=float, default=SEARCH_M_YR, help="vitesse maximale cherchée, m/an")
    a = ap.parse_args()
    bbox = tuple(float(v) for v in a.bbox.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    fd = OUT / "dates_vol.json"
    dates = json.loads(fd.read_text()) if fd.exists() else {}
    res = []
    for p in a.pairs.split(","):
        y0, y1 = (int(v) for v in p.split("-"))
        yrs = None
        if str(y0) in dates and str(y1) in dates:
            yrs = (pd.Timestamp(dates[str(y1)]) - pd.Timestamp(dates[str(y0)])).days / 365.25
        d, s = pair(y0, y1, bbox, yrs, a.workers, a.search)
        d.drop(columns=["y", "x", "dy", "dx", "fb"]).round(3).to_csv(OUT / f"vecteurs{a.tag}_{p}.csv", index=False)
        print(json.dumps(s, ensure_ascii=False)); res.append(s)
    (OUT / f"resume{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
