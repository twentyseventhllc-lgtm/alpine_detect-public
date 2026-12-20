#!/usr/bin/env python
"""Relance toute la chaîne sur une liste de carreaux, en une commande.

    .venv/bin/python run_pipeline.py --tiles 2623-2627x1091-1094 --years 2017,2020,2023
    .venv/bin/python run_pipeline.py --tiles 2625-1092 --years 2017,2020,2023          # un seul carreau

Étapes : téléchargement (budget 5 Go, rien n'est supprimé) -> candidats blob + ombre -> recalage et
changements -> détecteur couleur (rouge / orange / bleu, contrôle de l'autre année) -> classifieur (seulement s'il y a assez d'étiquettes) -> file d'étiquetage -> vignettes ->
outputs/detections.csv, outputs/gallery.html, outputs/carte.html, outputs/stats.json.
Ensuite : `.venv/bin/python -m alpdet.label_server` puis http://127.0.0.1:8765/work/label/ pour étiqueter
(galerie : http://127.0.0.1:8765/outputs/gallery.html).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from alpdet import classify, colour, export, run_tiles, tiles  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", default="2623-2627x1091-1094", help="ex. 2623-2627x1091-1094 ou 2625-1092,2626-1092")
    ap.add_argument("--years", default="2017,2020,2023")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-processing", action="store_true", help="réutiliser work/tiles/* déjà calculés")
    ap.add_argument("--new-queue", action="store_true", help="reconstruire la file d'étiquetage (sinon on la garde)")
    ap.add_argument("--no-classifier", action="store_true")
    a = ap.parse_args()
    years = [int(y) for y in a.years.split(",")]
    t0 = time.time()

    print("1. Téléchargement", flush=True)
    for t in tiles.parse_tiles(a.tiles, years):
        tiles.ensure_tile(t)

    names = sorted({t.name for t in tiles.parse_tiles(a.tiles, years[:1])})
    if not a.skip_processing:
        print("2. Candidats, recalage, changements", flush=True)
        run_tiles.main(a.tiles, years, a.workers)
        print("2b. Détecteur couleur", flush=True)
        colour.main(a.tiles, years, a.workers)

    print("3. Assemblage", flush=True)
    cand = export.load_candidates(names)
    clf_det = None
    if not a.no_classifier:
        res = classify.train()
        if res is not None:
            sc = classify.predict()
            cand = cand.merge(sc, on="id", how="left")
            pos = cand[cand.p_animal >= 0.5].copy()
            pos["source"], pos["score"] = "classifieur", pos.p_animal
            pos["id"] = pos.id.str.replace("_b", "_k", regex=False).str.replace("_c", "_k", regex=False)
            clf_det = pos.drop_duplicates("id")

    qfile = export.WORK / "label" / "candidates.json"
    if a.new_queue or not qfile.exists():
        queue = export.build_label_queue(cand)
        export.make_chips(queue)
        export.write_label_page(queue)
    else:  # on garde la file existante telle quelle (les étiquettes déjà posées restent valables)
        n_add = export.append_to_queue(export.colour_queue_items(cand))  # candidats couleur absents : ajoutés à la fin
        if n_add:
            print(f"   {n_add} candidats couleur ajoutés à la fin de la file d'étiquetage", flush=True)
        have_years = {d["year"] for d in json.loads(qfile.read_text()) if not str(d.get("queue", "")).startswith("couleur")}
        for y in years:  # année ajoutée après coup (ex. 2017) : ses candidats rejoignent la fin de la file
            if y not in have_years:
                n_add = export.append_to_queue(export.year_queue_items(cand, y))
                print(f"   {n_add} candidats {y} ajoutés à la fin de la file d'étiquetage", flush=True)
        queue = pd.DataFrame(json.loads(qfile.read_text()))
    det = export.select_detections(cand, clf_det)
    gallery_rows = pd.concat([g.sort_values("score", ascending=False).head(600) for _, g in det.groupby("source")])
    print(f"   {len(cand)} candidats, {len(det)} détections, {len(queue)} vignettes à étiqueter", flush=True)
    export.make_chips(gallery_rows)
    export.OUT.mkdir(exist_ok=True)
    labels = export.read_labels()
    det = det.merge(labels[["id", "label", "time"]].rename(columns={"time": "label_source"}), on="id", how="left")
    export.write_detections_csv(det, export.OUT / "detections.csv")
    export.write_gallery(det, labels, export.OUT / "gallery.html")

    stats = dict(
        tiles=names, years=years, area_km2=len(names),
        n_candidates={f"{s}|{y}": int(n) for (s, y), n in cand.groupby(["source", "year"]).size().items()},
        n_detections={f"{s}|{y}": int(n) for (s, y), n in det.groupby(["source", "year"]).size().items()},
        labels=labels.label.value_counts().to_dict(),
        labels_by_source=({f"{s}|{l}": int(n) for (s, l), n in
                           cand.merge(labels, on="id").groupby(["source", "label"]).size().items()} if len(labels) else {}),
        minutes=round((time.time() - t0) / 60, 1))
    summ = json.loads((export.WORK / "tiles_summary.json").read_text())
    stats["per_tile"] = [dict(tile=s["tile"], sun={y: (v.get("sun_azimuth_deg"), v.get("source")) for y, v in s["sun"].items()},
                              coreg=s.get("coreg", {}).get("verification"), sharpness=s.get("sharpness"),
                              n_blob=s["n_blob"], n_change=s["n_change"]) for s in summ if s["tile"] in names]
    (export.OUT / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False, default=str))
    from alpdet import make_map   # carte : animaux, personnes, objets sur le fond de chaque année
    make_map.main()
    print(json.dumps({k: v for k, v in stats.items() if k != "per_tile"}, indent=1, ensure_ascii=False))
    print("Terminé. Étiquetage : .venv/bin/python -m alpdet.label_server  ->  http://127.0.0.1:8765/work/label/")


if __name__ == "__main__":
    main()
