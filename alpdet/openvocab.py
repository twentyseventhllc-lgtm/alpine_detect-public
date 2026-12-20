"""Détecteur « open-vocabulary » OWLv2 sur les mêmes candidats que l'étiquetage.

    .venv/bin/python -m alpdet.openvocab run      # calcule les scores (télécharge ~0.6 Go de poids la 1re fois)
    .venv/bin/python -m alpdet.openvocab eval     # compare aux étiquettes de labels/labels.csv

Pour chaque candidat : fenêtre de 38,4 m (384 px natifs 10 cm), agrandie par OWLv2 à 960 px
(un mouton de ~1,2 m fait alors ~30 px). Score retenu = meilleur score d'une boîte qui contient le point
candidat (à 1,5 m près), pour chaque requête.
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch

from .chips import crop
from .export import OUT, load_candidates, read_labels
from .process import MARGIN10, read_with_margin
from .tiles import Tile, ROOT

MODEL = "google/owlv2-base-patch16-ensemble"
QUERIES = ["sheep", "cow", "goat", "animal", "an aerial photo of a sheep", "an aerial photo of a cow",
           "a person"]
WIN = 384
TOL_M = 1.5


def _load():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    proc = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        model = model.to(dev)
    except Exception:
        dev = "cpu"
    model.eval()
    return proc, model, dev


@torch.no_grad()
def score_windows(windows: list[np.ndarray], proc, model, dev, bs=4):
    """Renvoie pour chaque fenêtre la liste (requête, score, boîte en px de la fenêtre)."""
    out = []
    for i in range(0, len(windows), bs):
        imgs = windows[i:i + bs]
        inp = proc(text=[QUERIES] * len(imgs), images=imgs, return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items()}
        try:
            res = model(**inp)
        except Exception:
            model.to("cpu"); dev = "cpu"
            inp = {k: v.to("cpu") for k, v in inp.items()}
            res = model(**inp)
        # OWLv2 rembourre en carré puis redimensionne : fenêtres déjà carrées -> target = taille d'origine
        post = proc.post_process_grounded_object_detection(res, threshold=0.0,
                                                  target_sizes=torch.tensor([[WIN, WIN]] * len(imgs)))
        for p in post:
            out.append([(QUERIES[int(l)], float(s), b.tolist()) for s, l, b in
                        zip(p["scores"].cpu(), p["labels"].cpu(), p["boxes"].cpu())])
    return out


def run(ids: list[str] | None = None, limit: int | None = None):
    cand = load_candidates()
    lab = read_labels()
    qfile = ROOT / "work" / "label" / "candidates.json"
    queue_ids = [d["id"] for d in json.loads(qfile.read_text())] if qfile.exists() else []
    want = ids or list(dict.fromkeys(list(lab.id) + queue_ids))
    sel = cand[cand.id.isin(want)]
    if limit:
        sel = sel.head(limit)
    proc, model, dev = _load()
    print("OWLv2 sur", dev, "-", len(sel), "candidats", flush=True)
    rows, t0 = [], time.time()
    tol = TOL_M / 0.1
    for (tile, year), g in sel.groupby(["tile", "year"]):
        e, n = map(int, tile.split("-"))
        img = read_with_margin(Tile(int(year), e, n))[0]
        wins = [crop(img, r.x_px + MARGIN10, r.y_px + MARGIN10, WIN) for r in g.itertuples()]
        dets = score_windows(wins, proc, model, dev)
        c = WIN / 2
        for r, d in zip(g.itertuples(), dets):
            row = dict(id=r.id)
            for q in QUERIES:
                sc_any = [s for qq, s, b in d if qq == q]
                sc_ctr = [s for qq, s, b in d if qq == q and b[0] - tol <= c <= b[2] + tol and b[1] - tol <= c <= b[3] + tol]
                row[f"{q}|centre"] = max(sc_ctr, default=0.0)
                row[f"{q}|partout"] = max(sc_any, default=0.0)
            rows.append(row)
        print(tile, year, len(g), f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "owlv2_scores.csv", index=False)
    return df


def evaluate():
    sc = pd.read_csv(OUT / "owlv2_scores.csv")
    lab = read_labels()
    lab = lab[lab.label.isin(["animal", "pas_animal", "personne", "objet"])]
    df = sc.merge(lab[["id", "label"]], on="id")
    res = dict(n_scored=len(sc), n_labeled=len(df), n_animal=int((df.label == "animal").sum()))
    if res["n_animal"] < 3:
        res["status"] = "non mesuré : moins de 3 animaux étiquetés parmi les vignettes notées par OWLv2"
    else:
        from .classify import metrics
        y = (df.label == "animal").astype(int).values
        res["status"] = "mesuré"
        res["par_requete"] = {}
        for q in QUERIES:
            p = df[f"{q}|centre"].values
            m = metrics(y, p, thr=0.1)
            m["score_moyen_animaux"] = round(float(p[y == 1].mean()), 3)
            m["score_moyen_non_animaux"] = round(float(p[y == 0].mean()), 3)
            res["par_requete"][q] = m
    # personnes : « a person » contre les vignettes étiquetées « personne »
    res["n_personne"] = int((df.label == "personne").sum())
    if res["n_personne"] >= 3:
        from .classify import metrics
        y = (df.label == "personne").astype(int).values
        p = df["a person|centre"].values
        m = metrics(y, p, thr=0.1)
        m["score_moyen_personnes"] = round(float(p[y == 1].mean()), 3)
        m["score_moyen_autres"] = round(float(p[y == 0].mean()), 3)
        res["personne_a_person"] = m
    # scores bruts, indépendamment des étiquettes
    res["score_max_par_requete"] = {q: round(float(sc[f"{q}|centre"].max()), 3) for q in QUERIES}
    res["n_au_dessus_0.1"] = {q: int((sc[f"{q}|centre"] >= 0.1).sum()) for q in QUERIES}
    (OUT / "owlv2_metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def overlay(ids: list[str], path, thr=0.05):
    """Planche de contrôle : fenêtres avec les boîtes OWLv2 au-dessus du seuil."""
    cand = load_candidates().set_index("id")
    proc, model, dev = _load()
    tiles = []
    for i in ids:
        r = cand.loc[i]
        e, n = map(int, r.tile.split("-"))
        img = read_with_margin(Tile(int(r.year), e, n))[0]
        w = crop(img, r.x_px + MARGIN10, r.y_px + MARGIN10, WIN).copy()
        d = score_windows([w], proc, model, dev)[0]
        for q, s, b in d:
            if s >= thr:
                cv2.rectangle(w, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 1)
                cv2.putText(w, f"{q[:10]} {s:.2f}", (int(b[0]), max(10, int(b[1]) - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (255, 255, 0), 1)
        cv2.circle(w, (WIN // 2, WIN // 2), 20, (255, 0, 255), 1)
        tiles.append(w)
    rows = [np.hstack(tiles[k:k + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[k:k + 4]))) for k in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.vstack(rows)[..., ::-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(limit=a.limit) if a.cmd == "run" else evaluate()
