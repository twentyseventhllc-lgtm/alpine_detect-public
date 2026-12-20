"""Contrôles du suivi de la glace : déplacement artificiel connu, fermeture 2017->2020->2023.

    python -m alpdet.icetrack_test synth
    python -m alpdet.icetrack_test closure
    python -m alpdet.icetrack_test null       # image brouillée : combien de faux vecteurs passent les filtres ?
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .icetrack import OUT, RES, classify, drop_islands, guided_pass, ice_mask, mosaic, quality, track


def synth(bbox=(2626000, 1091000, 2627000, 1092000), tE=-41.3, tN=12.7, seed=0) -> dict:
    """Image 2017 déplacée de (tE, tN) m, éclairage changé, bruit et flou ajoutés : retrouve-t-on le déplacement ?"""
    a = mosaic(2017, bbox)
    M = np.float32([[1, 0, tE / RES], [0, 1, -tN / RES]])
    b = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0.8, 1.1, a.shape[1])[None, :, None]
    b = np.clip(cv2.GaussianBlur(b, (0, 0), 0.8) * ramp + rng.normal(0, 6, b.shape), 0, 255).astype(np.uint8)
    d = track(a, b, bbox, 3.0); d["surface"] = "glace"; d = quality(d)
    # on écarte les points dont l'arrivée sort de l'image
    d = d[(d.E + tE > bbox[0] + 45) & (d.N + tN < bbox[3] - 45)]
    k = d[d.ok]; e = np.hypot(k.dE - tE, k.dN - tN)
    return dict(impose_m=[tE, tN], n=int(len(d)), gardes=int(len(k)), erreur_mediane_m=round(float(e.median()), 3),
                erreur_p95_m=round(float(e.quantile(.95)), 3), part_fausse_sup_2m=round(float((e > 2).mean()), 4))


def null(bbox=(2626000, 1091000, 2627000, 1092000)) -> dict:
    """La glace de 2020 est remplacée par la même glace retournée de 180° : tout vecteur gardé est faux."""
    a, b = mosaic(2017, bbox), mosaic(2020, bbox)
    m = ice_mask(a); m1 = ice_mask(b)
    ys, xs = np.nonzero(m1); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    b2 = b.copy(); b2[y0:y1, x0:x1] = b[y0:y1, x0:x1][::-1, ::-1]
    d = quality(classify(track(a, b2, bbox, 3.0), m, m1)); d = d[d.surface == "glace"].reset_index(drop=True)
    n1 = int(d.ok.sum()); d = drop_islands(guided_pass(d, a, b2, bbox, 3.0))
    return dict(n_glace=int(len(d)), passent_le_pic=int(d.ok_pic.sum()), gardes_passe1=n1, gardes_total=int(d.ok.sum()),
                part_fausse=round(float(d.ok.mean()), 4))


def closure(tag="") -> dict:
    """Trajet en deux étapes (2017->2020 puis 2020->2023) contre trajet direct 2017->2023, sur la glace."""
    r = {p: pd.read_csv(OUT / f"vecteurs{tag}_{p}.csv") for p in ("2017-2020", "2020-2023", "2017-2023")}
    r = {k: v[v.ok & (v.surface == "glace")] for k, v in r.items()}
    a, b, c = r["2017-2020"], r["2020-2023"], r["2017-2023"]
    dist, j = cKDTree(b[["E", "N"]].to_numpy()).query(np.c_[a.E + a.dE_c, a.N + a.dN_c])
    a = a.assign(sE=a.dE_c.to_numpy() + b.dE_c.to_numpy()[j], sN=a.dN_c.to_numpy() + b.dN_c.to_numpy()[j])[dist <= 15]
    m = a.merge(c[["E", "N", "dE_c", "dN_c"]], on=["E", "N"], suffixes=("", "_d"))
    e = np.hypot(m.sE - m.dE_c_d, m.sN - m.dN_c_d); L = np.hypot(m.dE_c_d, m.dN_c_d)
    if not len(m):
        return dict(n=0)
    return dict(n=int(len(m)), deplacement_direct_median_m=round(float(L.median()), 2), ecart_median_m=round(float(e.median()), 2),
                ecart_p90_m=round(float(e.quantile(.9)), 2), part_sous_5m=round(float((e < 5).mean()), 3))


if __name__ == "__main__":
    f = {"synth": synth, "closure": closure, "null": null}[sys.argv[1]]
    out = f(*sys.argv[2:])
    print(json.dumps(out, ensure_ascii=False))
    (OUT / f"controle_{'_'.join(sys.argv[1:])}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
