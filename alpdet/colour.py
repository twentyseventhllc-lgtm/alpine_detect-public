"""Détecteur de couleur (rouge / orange / bleu...) sur les vrais carreaux, avec contrôle de l'autre année.

Pour chaque carreau et chaque année :
  1. image 25 cm avec marge ; l'année la plus ancienne est recalée sur la plus récente
     (champ de déplacement déjà mesuré par process.py, work/tiles/<E-N>/field_*_x16.npy) ;
  2. écart de chrominance au fond local (detect.chroma_deviation), composantes par hystérésis (5 / 8) ;
  3. teinte et chroma de l'objet au pixel le plus anormal, teinte et chroma du fond ;
     le bleu exige une chroma >= 28 (sinon : ombre éclairée par le ciel, « bleu_faible ») ;
  4. l'autre année au même endroit : candidat couleur à moins de 1 m ? écart de chrominance maximal
     dans un disque de 0,5 m ? contexte 10 x 10 m ressemblant ?
     -> pour chaque autre année : présent / absent / incertain ; puis statut global :
        « une_seule_annee » (absent toutes les autres années), « persistant » (présent toutes),
        « partiel » (présent certaines, absent d'autres) ou « incertain ».

Écrit work/tiles/<E-N>/colour.csv et work/colour_summary.json.
    python -m alpdet.colour --tiles 2623-2627x1091-1094 --years 2020,2023 --workers 4
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .change import CTX_MIN_NCC, MATCH_R, _max_in_disk, _ncc_context
from .coreg import warp
from .detect import color_anomaly_candidates, local_z
from .imio import luminance, to_effective
from .process import WORK, _geo, _inside, read_with_margin, tile_dir
from .tiles import Tile, parse_tiles

LOW, HIGH = 5.0, 8.0     # seuils d'hystérésis (mêmes valeurs que le test d'injection)
ABSENT_D = 3.0           # écart de chrominance maximal l'autre année pour dire « absent »
PRESENT_D = LOW          # au-dessus : l'anomalie est encore là l'autre année
C_MIN = 20.0             # chroma minimale de l'objet (unités a*b* OpenCV 8 bits) pour parler de couleur vive
# teinte Lab (degrés) : rouge pur ~36°, orange ~59°, jaune ~97°, herbe ~120°, bleu ~297°, violet ~315°, rose ~352°
HUES = [("rouge", 15, 50), ("orange", 50, 80), ("jaune", 80, 110), ("vert", 110, 200),
        ("bleu", 200, 330), ("rose", 330, 375)]
TARGET = ("rouge", "orange", "bleu")
# Les ombres de rochers sont éclairées par le ciel, donc bleutées (chroma 20-27 sur moraine et glacier).
# Calibré par injection : C >= 28 garde 99-100 % des objets bleus détectés de 1 m et plus,
# et écarte 94 % des « bleus » réels de la rangée N 1091 (moraine / glacier) en 2023. En dessous : « bleu_faible ».
C_MIN_BLUE = 28.0


def hue_class(h: np.ndarray, C: np.ndarray) -> np.ndarray:
    out = np.full(len(h), "terne", dtype=object)
    hh = np.where(h < 15, h + 360, h)
    for name, lo, hi in HUES:
        out[(C >= C_MIN) & (hh >= lo) & (hh < hi)] = name
    out[(out == "bleu") & (C < C_MIN_BLUE)] = "bleu_faible"
    return out


def shadow_features(zL: np.ndarray, xs: np.ndarray, ys: np.ndarray, sdir) -> tuple[np.ndarray, np.ndarray]:
    """Luminance locale (z) au pic et z maximal côté soleil (0,25 à 2 m en remontant vers le soleil).

    Une ombre portée est sombre (z < 0) et touche, côté soleil, l'objet clair qui la projette.
    """
    z0 = ndi.map_coordinates(zL, [ys, xs], order=1, mode="nearest")
    if sdir is None:
        return z0, np.full(len(xs), np.nan)
    dx, dy = sdir
    side = [ndi.map_coordinates(zL, [ys - k * dy, xs - k * dx], order=1, mode="nearest") for k in range(1, 9)]
    return z0, np.max(side, 0)


def _field(t_ref: Tile, mov_y: int, shape) -> tuple[np.ndarray, np.ndarray] | None:
    f = tile_dir(t_ref) / f"field_{mov_y}_to_{t_ref.year}_x16.npy"
    if not f.exists():
        return None
    fy, fx = np.load(f)
    h, w = shape
    up = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    # la version 1/16 garde un point sur 16 : on la réétire sur la grille complète
    return up(np.ascontiguousarray(fy)), up(np.ascontiguousarray(fx))


def process_colour_tile(e: int, n: int, years: list[int]) -> dict:
    years = sorted(years)
    ref_y = years[-1]
    imgs, trs = {}, {}
    for y in years:
        rgb10, tr10 = read_with_margin(Tile(y, e, n))
        rgb = to_effective(rgb10)
        trs[y] = tr10 * rasterio.Affine.scale(rgb10.shape[1] / rgb.shape[1], rgb10.shape[0] / rgb.shape[0])
        imgs[y] = rgb
        del rgb10
    summary = dict(tile=f"{e}-{n}", years=years, coregistered={})
    for mov_y in years[:-1]:
        f = _field(Tile(ref_y, e, n), mov_y, imgs[ref_y].shape[:2])
        summary["coregistered"][mov_y] = f is not None
        if f is not None:
            imgs[mov_y] = warp(imgs[mov_y], *f)   # tout est exprimé dans le repère de l'année récente
    sun = json.loads((tile_dir(Tile(ref_y, e, n)) / "summary.json").read_text()).get("sun", {}) \
        if (tile_dir(Tile(ref_y, e, n)) / "summary.json").exists() else {}
    res = {}
    for y in years:
        df, lab, (d, a8, b8, ma, mb) = color_anomaly_candidates(imgs[y], low=LOW, high=HIGH, return_maps=True)
        if len(df):
            pk = np.array(ndi.maximum_position(d, lab, df.comp.values), dtype=int).reshape(-1, 2)
            py, px = pk[:, 0], pk[:, 1]
            ao, bo = a8[py, px].astype(float) - 128, b8[py, px].astype(float) - 128
            ab, bb = ma[py, px] - 128, mb[py, px] - 128
            df["d_peak"] = d[py, px]
            df["chroma"] = np.hypot(ao, bo)
            df["hue_deg"] = np.degrees(np.arctan2(bo, ao)) % 360
            df["chroma_bg"] = np.hypot(ab, bb)
            df["hue_bg_deg"] = np.degrees(np.arctan2(bb, ab)) % 360
            df["L_peak"] = cv2.cvtColor(imgs[y][py, px][None], cv2.COLOR_RGB2LAB)[0, :, 0].astype(float)
            df["colour"] = hue_class(df.hue_deg.values, df.chroma.values)
            sy = sun.get(str(y), {})
            sdir = (sy["dx"], sy["dy"]) if "dx" in sy else None
            zL = local_z(luminance(imgs[y]))[0]
            df["zL_peak"], df["zL_sun_side"] = shadow_features(zL, px.astype(float), py.astype(float), sdir)
        res[y] = (df, d)
    out = []
    for y in years:
        df, d = res[y]
        if not len(df):
            continue
        if len(years) >= 2:
            per = []
            for o in [k for k in years if k != y]:
                dfo, do = res[o]
                if len(dfo):
                    dist, j = cKDTree(dfo[["cx", "cy"]].values).query(df[["cx", "cy"]].values, k=1)
                    hue_o = dfo.hue_deg.values[np.minimum(j, len(dfo) - 1)]
                else:
                    dist, hue_o = np.full(len(df), np.inf), np.full(len(df), np.nan)
                dh = np.abs((df.hue_deg.values - hue_o + 180) % 360 - 180)
                dmax = _max_in_disk(do, df.cx.values, df.cy.values, r=2)
                ncc = _ncc_context(luminance(imgs[y]), luminance(imgs[o]), df.cx.values, df.cy.values)
                same = (dist <= MATCH_R) & (dh < 45)
                gone = (dist > MATCH_R) & (dmax < ABSENT_D) & (ncc >= CTX_MIN_NCC)
                st = np.where(same | (dmax >= PRESENT_D), "present", np.where(gone, "absent", "incertain"))
                df[f"status_{o}"], df[f"dist_{o}_px"], df[f"d_max_{o}"], df[f"ncc_{o}"] = st, dist, dmax, ncc
                per.append(st)
            per = np.stack(per, 1)
            # absent toutes les autres années = objet d'une seule année (il bouge, apparaît ou disparaît)
            df["status"] = np.where((per == "absent").all(1), "une_seule_annee",
                            np.where((per == "present").all(1), "persistant",
                            np.where((per == "absent").any(1) & (per == "present").any(1), "partiel", "incertain")))
            df["other_year"] = max(k for k in years if k != y)
            # compatibilité avec la version 2 années
            df["dist_other_px"] = df[f"dist_{df.other_year.iloc[0]}_px"]
            df["d_other_max"] = df[f"d_max_{df.other_year.iloc[0]}"]
            df["ctx_ncc"] = df[f"ncc_{df.other_year.iloc[0]}"]
        else:
            df["status"] = "une_annee_disponible"
        df = _inside(df, imgs[ref_y].shape[:2])
        df = _geo(df, Tile(y, e, n), trs[ref_y])
        df["year"] = y
        out.append(df)
    allc = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    allc.to_csv(tile_dir(Tile(ref_y, e, n)) / "colour.csv", index=False)
    summary["n"] = {int(y): int((allc.year == y).sum()) for y in years} if len(allc) else {}
    return summary


def main(tiles_spec: str, years: list[int], workers: int = 4) -> list[dict]:
    from concurrent.futures import ProcessPoolExecutor
    pairs = sorted({(t.e, t.n) for t in parse_tiles(tiles_spec, years[:1])})
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(process_colour_tile, e, n, years) for e, n in pairs]
        for f in futs:
            s = f.result()
            res.append(s)
            print(f"{s['tile']}  couleur={s['n']}  recalé={s['coregistered']}  ({time.time() - t0:.0f}s)", flush=True)
    (WORK / "colour_summary.json").write_text(json.dumps(dict(seconds=round(time.time() - t0, 1), tiles=res), indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default="2623-2627x1091-1094")
    ap.add_argument("--years", default="2020,2023")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    main(a.tiles, [int(y) for y in a.years.split(",")], a.workers)
