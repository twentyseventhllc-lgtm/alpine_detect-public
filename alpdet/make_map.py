"""Carte locale des animaux, personnes et objets, sur fond SWISSIMAGE de chaque année.

    python -m alpdet.make_map     # écrit outputs/carte.html et outputs/carte/fond_<année>.jpg

Fond : les carreaux traités, réduits à 1 m par pixel (lecture des aperçus du GeoTIFF).
Points :
- étiquettes (labels/labels.csv, avec leur provenance IA ou humaine) : animal, personne, objet ;
- en option, les détections du classifieur « vivant » (p >= 0,5) qui n'ont pas été vérifiées.
Ouvrir via le serveur local (python -m alpdet.label_server) : http://127.0.0.1:8765/outputs/carte.html
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling

from .export import OUT, load_candidates, read_labels

from .tiles import ROOT, map_geo_admin_url

PX_M = 1.0  # taille d'un pixel du fond, en mètres


def _tif(year: int, e: int, n: int) -> Path | None:
    for pat in (f"*{year}_{e}-{n}*.tif",):
        hits = sorted((ROOT / "data" / "raw" / str(year)).glob(pat))
        if hits:
            return hits[0]
    return None


def basemaps(tiles: list[str], years: list[int]) -> dict:
    es = sorted({int(t[:4]) for t in tiles})
    ns = sorted({int(t[5:]) for t in tiles})
    e0, n1 = es[0] * 1000, (ns[-1] + 1) * 1000
    w, h = len(es) * 1000, len(ns) * 1000
    side = int(1000 / PX_M)
    (OUT / "carte").mkdir(parents=True, exist_ok=True)
    for y in years:
        img = np.full((int(h / PX_M), int(w / PX_M), 3), 128, np.uint8)
        for t in tiles:
            e, n = int(t[:4]), int(t[5:])
            f = _tif(y, e, n)
            if f is None:
                continue
            with rasterio.open(f) as s:
                a = s.read([1, 2, 3], out_shape=(3, side, side), resampling=Resampling.average)
            x0 = int((e * 1000 - e0) / PX_M)
            y0 = int((n1 - (n + 1) * 1000) / PX_M)
            img[y0:y0 + side, x0:x0 + side] = np.moveaxis(a, 0, -1)
        cv2.imwrite(str(OUT / "carte" / f"fond_{y}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
    return dict(e0=e0, n1=n1, width_m=w, height_m=h, px_m=PX_M)


def points(geo: dict) -> list[dict]:
    cand = load_candidates()
    cols = ["id", "year", "tile", "source", "E", "N", "colour", "status"]
    cand = cand[[c for c in cols if c in cand.columns]].drop_duplicates("id")
    lab = read_labels()
    lab = lab[lab.label.isin(["animal", "personne", "objet"])]
    d = lab.merge(cand, on="id", how="inner").assign(cat=lambda x: x.label, verif="etiquette",
                                                     prov=lambda x: x.time.astype(str))
    rows = [d]
    f = OUT / "classifier_scores_vivant.csv.gz"
    if f.exists():
        sc = pd.read_csv(f)
        sc = sc[(sc.p_vivant >= 0.5) & ~sc.id.isin(read_labels().id)]
        k = sc.merge(cand, on="id", how="inner").assign(cat="vivant_non_verifie", verif="classifieur",
                                                        prov=lambda x: "p=" + x.p_vivant.round(2).astype(str))
        rows.append(k)
    p = pd.concat(rows, ignore_index=True)
    # seulement l'emprise de la carte (les candidats de la marge prise sur les carreaux voisins sont écartés)
    p = p[(p.E >= geo["e0"]) & (p.E < geo["e0"] + geo["width_m"]) & (p.N <= geo["n1"]) & (p.N > geo["n1"] - geo["height_m"])]
    chips = ROOT / "work" / "chips"
    out = []
    for r in p.itertuples():
        out.append(dict(id=r.id, cat=r.cat, year=int(r.year), E=round(float(r.E), 1), N=round(float(r.N), 1),
                        source=r.source, prov=r.prov, colour=getattr(r, "colour", None) if isinstance(getattr(r, "colour", None), str) else None,
                        chip=(chips / f"{r.id}.jpg").exists(), url=map_geo_admin_url(float(r.E), float(r.N), int(r.year))))
    return out


def main() -> Path:
    s = json.loads((OUT / "stats.json").read_text())
    tiles = s["tiles"]
    years = [int(y) for y in s["years"]]
    geo = basemaps(tiles, years)
    pts = points(geo)
    html = (Path(__file__).with_name("map_page.html").read_text()
            .replace("/*GEO*/null", json.dumps(geo))
            .replace("/*YEARS*/null", json.dumps(years))
            .replace("/*POINTS*/null", json.dumps(pts, ensure_ascii=False)))
    out = OUT / "carte.html"
    out.write_text(html)
    n = pd.Series([p["cat"] for p in pts]).value_counts().to_dict()
    print("carte :", out, "| points :", n)
    return out


if __name__ == "__main__":
    main()
