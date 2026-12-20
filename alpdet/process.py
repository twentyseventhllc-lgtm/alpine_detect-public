"""Traitement d'un carreau (une ou deux années) : lecture avec marge, soleil, candidats, recalage, changements."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge

from .change import find_changes
from .coreg import coregister
from .detect import detect, estimate_shadow_direction, local_z, local_z_gauss
from .imio import FACTOR, NATIVE_GSD, luminance, to_effective
from .tiles import ROOT, Tile, lv95_to_wgs84

WORK = ROOT / "work"
MARGIN25 = 64                       # marge autour du carreau, px à 25 cm (16 m)
MARGIN10 = int(MARGIN25 * FACTOR)   # 160 px à 10 cm


def read_with_margin(t: Tile) -> tuple[np.ndarray, rasterio.Affine]:
    """Carreau + marge lue dans les carreaux voisins disponibles (gris neutre sinon). Grille 10 cm."""
    m = MARGIN10 * NATIVE_GSD
    bounds = (t.e * 1000 - m, t.n * 1000 - m, (t.e + 1) * 1000 + m, (t.n + 1) * 1000 + m)
    srcs = []
    for de in (-1, 0, 1):
        for dn in (-1, 0, 1):
            nb = Tile(t.year, t.e + de, t.n + dn)
            if nb.path.exists():
                srcs.append(rasterio.open(nb.path))
    try:
        arr, tr = merge(srcs, bounds=bounds, res=NATIVE_GSD, nodata=0, indexes=[1, 2, 3])
    finally:
        for s in srcs:
            s.close()
    rgb = np.ascontiguousarray(arr.transpose(1, 2, 0))
    empty = (rgb == 0).all(-1)
    rgb[empty] = 127
    return rgb, tr


def sharpness(rgb: np.ndarray) -> float:
    """Gradient moyen / écart-type de la luminance (sans unité, plus grand = plus net)."""
    L = luminance(rgb)
    gy, gx = np.gradient(L)
    return float(np.hypot(gx, gy).mean() / (L.std() + 1e-6))


def match_sharpness(a: np.ndarray, b: np.ndarray):
    """Floute la plus nette des deux images pour égaler la netteté de l'autre (sigma cherché par dichotomie)."""
    import cv2
    sa, sb = sharpness(a), sharpness(b)
    info = dict(sharpness_ref=round(sa, 4), sharpness_other=round(sb, 4), blurred="none", sigma=0.0)
    if abs(sa - sb) / max(sa, sb) < 0.05:
        return a, b, info
    sharp, target = (a, sb) if sa > sb else (b, sa)
    lo, hi = 0.0, 3.0
    for _ in range(12):
        mid = (lo + hi) / 2
        s = sharpness(cv2.GaussianBlur(sharp, (0, 0), mid))
        lo, hi = (mid, hi) if s > target else (lo, mid)
    sig = (lo + hi) / 2
    blurred = cv2.GaussianBlur(sharp, (0, 0), sig)
    info.update(blurred="ref" if sa > sb else "other", sigma=round(sig, 3))
    return (blurred, b, info) if sa > sb else (a, blurred, info)


def tile_dir(t: Tile) -> Path:
    return WORK / "tiles" / t.name


def _geo(df: pd.DataFrame, tile: Tile, tr25: rasterio.Affine, frame_shift=None) -> pd.DataFrame:
    """Ajoute pixels (grille 10 cm du carreau), E/N LV95, lat/lon."""
    df = df.copy()
    E = tr25.c + (df.cx.values + 0.5) * tr25.a
    N = tr25.f + (df.cy.values + 0.5) * tr25.e
    df["E"], df["N"] = E, N
    lat, lon = lv95_to_wgs84(E, N)
    df["lat"], df["lon"] = lat, lon
    df["tile"] = tile.name
    df["x_px"] = np.round((E - tile.e * 1000) / NATIVE_GSD - 0.5, 1)
    df["y_px"] = np.round(((tile.n + 1) * 1000 - N) / NATIVE_GSD - 0.5, 1)
    return df


def _inside(df: pd.DataFrame, shape) -> pd.DataFrame:
    h, w = shape
    m = MARGIN25
    return df[(df.cx >= m) & (df.cx < w - m) & (df.cy >= m) & (df.cy < h - m)]


def annotate_multi_year(changes: pd.DataFrame, years: list[int], r_px: float = 4.0) -> pd.DataFrame:
    """Pour chaque changement (présent en `year`, absent en `other_year`), liste toutes les années où ce même
    objet (à moins de 1 m, même polarité, même année de présence) est absent. Avec 3 années :
    absent des 2 autres -> « une seule année » (objet qui bouge, apparaît ou disparaît)."""
    from scipy.spatial import cKDTree
    changes = changes.copy()
    absent = [set([int(o)]) for o in changes.other_year]
    for (y, pol), g in changes.groupby(["year", "polarity"]):
        idx = g.index.values
        if len(idx) < 2:
            continue
        pairs = cKDTree(g[["cx", "cy"]].values).query_pairs(r_px, output_type="ndarray")
        oy = g.other_year.values.astype(int)
        for i, j in pairs:
            if oy[i] != oy[j]:
                absent[idx[i]].add(int(oy[j])); absent[idx[j]].add(int(oy[i]))
    changes["absent_in"] = [";".join(str(a) for a in sorted(s)) for s in absent]
    changes["n_absent"] = [len(s) for s in absent]
    changes["single_year"] = changes.n_absent >= len(years) - 1
    return changes


def process_tile(e: int, n: int, years: list[int], sun_fallback: dict | None = None,
                 save_arrays: bool = True) -> dict:
    """Traite un carreau pour 1 ou 2 années. Écrit work/tiles/<E-N>/... et renvoie un résumé."""
    years = sorted(years)
    out = tile_dir(Tile(years[0], e, n))
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(tile=f"{e}-{n}", years=years, sun={}, n_blob={}, coreg=None, n_change={})
    imgs, zs, dets, trs = {}, {}, {}, {}
    for y in years:
        t = Tile(y, e, n)
        rgb10, tr10 = read_with_margin(t)
        rgb = to_effective(rgb10)
        tr25 = tr10 * rasterio.Affine.scale(rgb10.shape[1] / rgb.shape[1], rgb10.shape[0] / rgb.shape[0])
        z, _ = local_z(luminance(rgb))
        sun = estimate_shadow_direction(local_z_gauss(luminance(rgb))[0], rgb)
        sun["source"] = "image"
        far = (sun_fallback and y in sun_fallback and sun.get("ok")
               and abs((sun["shadow_azimuth_deg"] - sun_fallback[y]["shadow_azimuth_deg"] + 180) % 360 - 180) > 25)
        if (not sun.get("ok") or sun["n_pairs"] < 60 or sun["frac_within_30deg"] < 0.35 or far) and sun_fallback \
                and y in sun_fallback:
            sun = dict(sun_fallback[y], source="médiane des autres carreaux", local_estimate=sun)
        summary["sun"][y] = sun
        sdir = (sun["dx"], sun["dy"]) if "dx" in sun else None
        det, _ = detect(rgb, sdir)
        imgs[y], zs[y], trs[y] = rgb, z, tr25
        dets[y] = det
        summary["n_blob"][y] = int(len(_inside(det, rgb.shape[:2])))
        del rgb10

    blobs = []
    for y in years:
        d = _geo(_inside(dets[y], imgs[y].shape[:2]), Tile(y, e, n), trs[y])
        d["year"] = y
        blobs.append(d)
    blobs = pd.concat(blobs, ignore_index=True)
    blobs.to_csv(out / "blobs.csv", index=False)

    changes = pd.DataFrame()
    if len(years) >= 2:
        # Toutes les années sont ramenées dans le repère de la plus récente (le sol de référence).
        ref_y = years[-1]
        warped, fields = {ref_y: imgs[ref_y]}, {}
        summary["coreg_by_year"] = {}
        for mov_y in years[:-1]:
            w, (fy, fx), cstats, _ = coregister(imgs[ref_y], imgs[mov_y])
            warped[mov_y], fields[mov_y] = w, (fy, fx)
            summary["coreg_by_year"][mov_y] = cstats
            if save_arrays:
                # champ lisse par construction (grille de 128 px) : une version 1/16 suffit pour le retrouver
                np.save(out / f"field_{mov_y}_to_{ref_y}_x16.npy", np.stack([fy, fx])[:, ::16, ::16].astype(np.float32))
        summary["coreg"] = summary["coreg_by_year"][years[-2]]   # paire la plus récente (compatibilité)
        sdir = {y: ((summary["sun"][y]["dx"], summary["sun"][y]["dy"]) if "dx" in summary["sun"][y] else None)
                for y in years}
        summary["sharpness_by_pair"], allc = {}, []
        for i, a in enumerate(years):          # a : plus ancienne, b : plus récente de la paire
            for b in years[i + 1:]:
                # même calcul que la version 2 années quand b est l'année de référence
                ref_img, mov_img, blur = match_sharpness(warped[b], warped[a])
                summary["sharpness_by_pair"][f"{a}-{b}"] = blur
                own = (b == ref_y and blur["blurred"] != "ref")
                det_r = dets[b] if own else detect(ref_img, sdir[b])[0]
                z_r = zs[b] if own else local_z(luminance(ref_img))[0]
                z_w, _ = local_z(luminance(mov_img))
                det_w, _ = detect(mov_img, sdir[a])
                ch_ref = find_changes(det_r, det_w, z_r, z_w, ref_img, mov_img)
                ch_ref["year"], ch_ref["other_year"] = b, a
                ch_mov = find_changes(det_w, det_r, z_w, z_r, mov_img, ref_img)
                ch_mov["year"], ch_mov["other_year"] = a, b
                fy, fx = fields[a]
                for ch in (ch_ref, ch_mov):
                    ch = _inside(ch, imgs[ref_y].shape[:2])
                    if len(ch):
                        iy = np.clip(ch.cy.values.astype(int), 0, fy.shape[0] - 1)
                        ix = np.clip(ch.cx.values.astype(int), 0, fy.shape[1] - 1)
                        ch = ch.assign(shift_dx=fx[iy, ix], shift_dy=fy[iy, ix])
                        ch = _geo(ch, Tile(int(ch.year.iloc[0]), e, n), trs[ref_y])
                        allc.append(ch)
        summary["sharpness"] = summary["sharpness_by_pair"][f"{years[-2]}-{ref_y}"]
        changes = pd.concat(allc, ignore_index=True) if allc else pd.DataFrame()
        if len(changes):
            changes = annotate_multi_year(changes, years)
        changes.to_csv(out / "changes.csv", index=False)
        summary["n_change"] = ({f"{int(y)}|{int(o)}": int(v) for (y, o), v in
                                changes.groupby(["year", "other_year"]).size().items()} if len(changes) else {})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary
