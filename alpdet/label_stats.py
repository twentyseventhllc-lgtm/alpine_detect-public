"""Résultats mesurés à partir des étiquettes (labels/labels.csv), en gardant leur provenance.

    python -m alpdet.label_stats      # écrit outputs/label_stats.json et outputs/confirmed.csv

- part de chaque étiquette par rubrique de la file (blob_top, changement_aleatoire, couleur_rouge...) ;
- précision du détecteur couleur par teinte et par année (vrai positif = personne ou objet humain),
  sur les seuls tirages non biaisés (tous les candidats, ou un tirage au hasard) ;
- animaux, personnes et objets confirmés, avec coordonnées, année et provenance de l'étiquette.
"""
from __future__ import annotations

import json

import pandas as pd

from .classify import wilson
from .export import OUT, WORK, load_candidates, read_labels

DECIDED = ["animal", "personne", "objet", "pas_animal"]


def main() -> dict:
    lab = read_labels()
    if not len(lab):
        res = dict(status="non mesuré : aucune étiquette")
        (OUT / "label_stats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        return res
    q = pd.DataFrame(json.loads((WORK / "label" / "candidates.json").read_text()))[["id", "queue"]]
    cand = load_candidates()
    keep = [c for c in ["id", "year", "tile", "source", "x_px", "y_px", "E", "N", "lat", "lon", "colour", "status",
                        "chroma", "single_year", "absent_in", "polarity", "length"] if c in cand.columns]
    df = lab.merge(q, on="id", how="left").merge(cand[keep], on="id", how="left")
    df["provenance"] = df.time.astype(str)
    res = dict(n_labels=int(len(df)), provenance=df.provenance.value_counts().to_dict(),
               labels=df.label.value_counts().to_dict())
    res["labels_par_annee"] = {int(y): g.label.value_counts().to_dict() for y, g in df.groupby("year")}
    res["labels_par_rubrique"] = {k: g.label.value_counts().to_dict() for k, g in df.groupby("queue")}
    res["labels_par_source"] = {k: g.label.value_counts().to_dict() for k, g in df.groupby("source")}

    # précision couleur : vrai positif = personne ou objet ; « incertain » exclu du dénominateur et compté à part
    col = df[df.source == "couleur"]
    prec = {}
    for (y, c), g in col.groupby(["year", "colour"]):
        d = g[g.label.isin(DECIDED)]
        tp = int(d.label.isin(["personne", "objet"]).sum())
        prec[f"{int(y)}|{c}"] = dict(n=int(len(g)), n_tranchees=int(len(d)), n_incertain=int((g.label == "incertain").sum()),
                                     personne=int((d.label == "personne").sum()), objet=int((d.label == "objet").sum()),
                                     animal=int((d.label == "animal").sum()), pas_animal=int((d.label == "pas_animal").sum()),
                                     precision=round(tp / len(d), 3) if len(d) else None,
                                     ic95=wilson(tp, len(d)) if len(d) else None)
    res["precision_couleur"] = prec
    for c, g in col.groupby("colour"):
        d = g[g.label.isin(DECIDED)]
        tp = int(d.label.isin(["personne", "objet"]).sum())
        res["precision_couleur"][f"toutes|{c}"] = dict(n_tranchees=int(len(d)), vrais=tp,
                                                       precision=round(tp / len(d), 3) if len(d) else None,
                                                       ic95=wilson(tp, len(d)) if len(d) else None)
    # couleur et statut multi-années : les « une seule année » sont-ils plus souvent humains ?
    if "status" in col.columns:
        res["couleur_par_statut"] = {s: g.label.value_counts().to_dict() for s, g in col.groupby("status")}

    # changements : présents une seule année contre absents d'une seule autre
    ch = df[df.source == "changement"]
    if "single_year" in ch.columns and len(ch):
        res["changement_une_seule_annee"] = {str(bool(k)): g.label.value_counts().to_dict()
                                             for k, g in ch.groupby(ch.single_year.astype(bool))}

    conf = df[df.label.isin(["animal", "personne", "objet"])].sort_values(["label", "year", "tile"])
    conf[[c for c in ["id", "label", "provenance", "year", "tile", "source", "queue", "E", "N", "lat", "lon", "colour",
                      "status"] if c in conf.columns]].to_csv(OUT / "confirmed.csv", index=False)
    res["confirmes"] = {f"{k}|{int(y)}": int(len(g)) for (k, y), g in conf.groupby(["label", "year"])}
    res["animaux_par_km2_borne_basse"] = {int(y): round(len(g) / 20.0, 2)
                                          for y, g in conf[conf.label == "animal"].groupby("year")}
    (OUT / "label_stats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, ensure_ascii=False, default=str))
