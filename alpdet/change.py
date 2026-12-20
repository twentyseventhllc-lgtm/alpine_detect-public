"""Petits objets présents une année et absents l'autre au même endroit (après recalage)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .imio import luminance

MATCH_R = 4.0       # px (1 m) : un objet de même polarité dans ce rayon = « toujours là »
ABSENT_Z = 1.5      # |z| maximal (même polarité) au même endroit l'autre année pour dire « absent »
CTX_R = 20          # demi-taille de la fenêtre de contexte (5 m)
CTX_MIN_NCC = 0.4   # le contexte doit se ressembler (sinon : neige, nuage, chantier...)


def _ncc_context(La: np.ndarray, Lb: np.ndarray, xs: np.ndarray, ys: np.ndarray, hole: int = 5) -> np.ndarray:
    """Corrélation normalisée des fenêtres 41x41 autour du point, centre (11x11) exclu."""
    h, w = La.shape
    out = np.full(len(xs), np.nan)
    mask = np.ones((2 * CTX_R + 1,) * 2, bool)
    mask[CTX_R - hole:CTX_R + hole + 1, CTX_R - hole:CTX_R + hole + 1] = False
    for i, (x, y) in enumerate(zip(np.round(xs).astype(int), np.round(ys).astype(int))):
        if x < CTX_R or y < CTX_R or x >= w - CTX_R or y >= h - CTX_R:
            continue
        a = La[y - CTX_R:y + CTX_R + 1, x - CTX_R:x + CTX_R + 1][mask]
        b = Lb[y - CTX_R:y + CTX_R + 1, x - CTX_R:x + CTX_R + 1][mask]
        if a.std() < 1 or b.std() < 1:
            out[i] = 1.0 if abs(a.mean() - b.mean()) < 15 else 0.0
            continue
        out[i] = np.corrcoef(a, b)[0, 1]
    return out


def _max_in_disk(img: np.ndarray, xs, ys, r=2) -> np.ndarray:
    vals = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                vals.append(ndi.map_coordinates(img, [ys + dy, xs + dx], order=1, mode="nearest"))
    return np.max(vals, 0)


def find_changes(det_a: pd.DataFrame, det_b: pd.DataFrame, z_a: np.ndarray, z_b: np.ndarray,
                 rgb_a: np.ndarray, rgb_b: np.ndarray) -> pd.DataFrame:
    """Candidats de A sans équivalent dans B (même repère, B déjà recalé sur A)."""
    La, Lb = luminance(rgb_a), luminance(rgb_b)
    out = []
    for pol in (+1, -1):
        a = det_a[det_a.polarity == pol]
        b = det_b[det_b.polarity == pol]
        if not len(a):
            continue
        if len(b):
            d, _ = cKDTree(b[["cx", "cy"]].values).query(a[["cx", "cy"]].values, k=1)
        else:
            d = np.full(len(a), np.inf)
        zb_here = _max_in_disk(z_b * pol, a.cx.values, a.cy.values, r=2)
        cand = a[(d > MATCH_R) & (zb_here < ABSENT_Z)].copy()
        cand["z_other_year"] = zb_here[(d > MATCH_R) & (zb_here < ABSENT_Z)]
        out.append(cand)
    if not out:
        return det_a.iloc[:0].copy()
    ch = pd.concat(out, ignore_index=True)
    ch["ctx_ncc"] = _ncc_context(La, Lb, ch.cx.values, ch.cy.values)
    ch = ch[ch.ctx_ncc >= CTX_MIN_NCC].copy()
    # une tache sombre collée (côté soleil) à un objet clair présent les deux années = ombre qui a bougé
    persist = det_a[det_a.polarity == 1]
    if len(persist) and len(det_b):
        dpb, _ = cKDTree(det_b[det_b.polarity == 1][["cx", "cy"]].values).query(persist[["cx", "cy"]].values, k=1) \
            if (det_b.polarity == 1).any() else (np.full(len(persist), np.inf), None)
        stable_bright = persist[dpb <= MATCH_R]
        if len(stable_bright):
            dd, _ = cKDTree(stable_bright[["cx", "cy"]].values).query(ch[["cx", "cy"]].values, k=1)
            ch["near_stable_bright_px"] = dd
            ch = ch[~((ch.polarity == -1) & (dd < 6))]
    ch["score_change"] = np.clip(ch.zpeak / 8, 0, 1) * np.clip(ch.ctx_ncc, 0, 1)
    return ch.reset_index(drop=True)
