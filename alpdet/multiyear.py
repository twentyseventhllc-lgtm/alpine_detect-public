"""Ce qui bouge et ce qui ne bouge pas, sur toutes les années disponibles.

Pour chaque carreau, les taches (blob) de chaque année sont ramenées dans le repère de l'année la plus récente
(champ de recalage déjà mesuré), puis on compte dans combien d'années une tache de même polarité existe
à moins de 1 m. Une tache présente toutes les années au même endroit est fixe (rocher, buisson, objet fixe) ;
une tache d'une seule année est un candidat « mobile » (animal, personne, véhicule, neige, ombre qui tourne...).

    python -m alpdet.multiyear        # écrit outputs/multiyear_summary.json
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .export import OUT, load_candidates, primary_changes
from .process import MARGIN25, WORK

R_PX = 4.0  # 1 m


def _to_ref(df: pd.DataFrame, field: np.ndarray | None, shape) -> np.ndarray:
    """Position d'une tache (repère de son année) dans le repère de référence : p_ref = p + champ(p)."""
    xy = df[["cx", "cy"]].values.astype(np.float64)
    if field is None:
        return xy
    fy, fx = field
    del shape
    gy = np.clip(xy[:, 1] / 16.0, 0, fy.shape[0] - 1)
    gx = np.clip(xy[:, 0] / 16.0, 0, fy.shape[1] - 1)
    dy = cv2.remap(fy.astype(np.float32), gx.astype(np.float32)[None], gy.astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    dx = cv2.remap(fx.astype(np.float32), gx.astype(np.float32)[None], gy.astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    return xy + np.stack([dx, dy], 1)


def tile_persistence(tdir) -> pd.DataFrame:
    b = pd.read_csv(tdir / "blobs.csv")
    years = sorted(b.year.unique())
    ref = years[-1]
    shape = (4000 + 2 * MARGIN25, 4000 + 2 * MARGIN25)
    pos = {}
    for y in years:
        f = tdir / f"field_{y}_to_{ref}_x16.npy"
        field = np.load(f) if (y != ref and f.exists()) else None
        g = b[b.year == y]
        pos[y] = (g, _to_ref(g, field, shape))
    rows = []
    for y in years:
        g, xy = pos[y]
        n_present = np.ones(len(g), int)
        for o in years:
            if o == y:
                continue
            go, xyo = pos[o]
            for pol in (-1, 1):
                m, mo = (g.polarity == pol).values, (go.polarity == pol).values
                if m.any() and mo.any():
                    d, _ = cKDTree(xyo[mo]).query(xy[m])
                    n_present[np.flatnonzero(m)] += (d <= R_PX).astype(int)
        rows.append(g.assign(n_years_present=n_present))
    return pd.concat(rows, ignore_index=True)


def main() -> dict:
    res = []
    for tdir in sorted((WORK / "tiles").iterdir()):
        if (tdir / "blobs.csv").exists():
            res.append(tile_persistence(tdir))
    b = pd.concat(res, ignore_index=True)
    n_years = int(b.year.nunique())
    out = dict(n_years=n_years, rayon_m=R_PX * 0.25,
               taches_par_annee={int(k): int(v) for k, v in b.year.value_counts().sort_index().items()},
               presence_taches={f"{int(y)}": {f"{k} an(s)": int(v) for k, v in g.n_years_present.value_counts().sort_index().items()}
                                for y, g in b.groupby("year")})
    # les meilleures taches (score heuristique >= 0,6) : fixes ou non ?
    top = b[b.score_blob >= 0.6]
    out["presence_taches_score_0.6"] = {f"{int(y)}": {f"{k} an(s)": int(v) for k, v in g.n_years_present.value_counts().sort_index().items()}
                                        for y, g in top.groupby("year")}
    # changements : présents une seule année / absents d'une seule autre année
    cand = load_candidates()
    ch = cand[cand.source == "changement"]
    if "single_year" in ch.columns:
        out["changements_objets"] = {f"{int(y)}": dict(total=int(len(g)), une_seule_annee=int(g.single_year.astype(bool).sum()),
                                                       absent_d_une_seule_autre=int((~g.single_year.astype(bool)).sum()))
                                     for y, g in ch.groupby("year")}
    k = cand[cand.source == "couleur"]
    if len(k):
        t = k[k.colour.isin(["rouge", "orange", "bleu"])]
        out["couleur_statut"] = {f"{int(y)}": {s: int(v) for s, v in g.status.value_counts().items()} for y, g in t.groupby("year")}
        out["couleur_teinte"] = {f"{int(y)}": {s: int(v) for s, v in g.colour.value_counts().items()} for y, g in t.groupby("year")}
    OUT.mkdir(exist_ok=True)
    (OUT / "multiyear_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    b[["year", "tile", "cx", "cy", "polarity", "n_years_present", "score_blob"]].to_csv(WORK / "blob_persistence.csv.gz", index=False)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, ensure_ascii=False))
