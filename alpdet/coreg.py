"""Recalage 2020 -> 2023 : champ de décalages par corrélation de phase sous-pixel, puis vérification."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from .imio import luminance

BLOCK = 256   # px à 25 cm = 64 m
STEP = 128
UPSAMPLE = 20  # précision 1/20 px


def _feature(rgb: np.ndarray) -> np.ndarray:
    """Image de travail peu sensible à l'éclairage : module du gradient du log-luminance."""
    L = np.log1p(luminance(rgb))
    L = ndi.gaussian_filter(L, 1.0)
    gx, gy = ndi.sobel(L, 1), ndi.sobel(L, 0)
    return np.hypot(gx, gy).astype(np.float32)


def block_shifts(ref_rgb: np.ndarray, mov_rgb: np.ndarray, block=BLOCK, step=STEP):
    """Décalage (dy, dx) à appliquer à `mov` pour qu'il se superpose à `ref`, bloc par bloc."""
    fr, fm = _feature(ref_rgb), _feature(mov_rgb)
    h, w = fr.shape
    win = np.outer(np.hanning(block), np.hanning(block)).astype(np.float32)
    out = []
    for y in range(0, h - block + 1, step):
        for x in range(0, w - block + 1, step):
            a, b = fr[y:y + block, x:x + block], fm[y:y + block, x:x + block]
            if a.std() < 1e-3 or b.std() < 1e-3:
                continue
            shift, err, _ = phase_cross_correlation(a * win, b * win, upsample_factor=UPSAMPLE, normalization=None)
            # qualité : corrélation normalisée après application du décalage entier
            bb = np.roll(b, (int(round(shift[0])), int(round(shift[1]))), (0, 1))
            m = slice(8, block - 8)
            q = np.corrcoef(a[m, m].ravel(), bb[m, m].ravel())[0, 1]
            out.append((y + block / 2, x + block / 2, shift[0], shift[1], q, err))
    return np.array(out)  # cy, cx, dy, dx, corr, err


def fit_field(shifts: np.ndarray, shape, min_corr=0.3, max_shift=20.0):
    """Champ de décalage lisse : filtrage robuste des blocs puis interpolation (plus proche + lissage)."""
    good = (shifts[:, 4] >= min_corr) & (np.abs(shifts[:, 2:4]).max(1) < max_shift)
    s = shifts[good]
    if len(s) < 4:
        raise RuntimeError("trop peu de blocs fiables pour le recalage")
    # rejet des valeurs aberrantes par rapport à la médiane
    med = np.median(s[:, 2:4], 0)
    mad = np.median(np.abs(s[:, 2:4] - med), 0) * 1.4826 + 0.1
    inl = (np.abs(s[:, 2:4] - med) <= 4 * mad).all(1)
    s = s[inl]
    h, w = shape
    gy, gx = np.mgrid[0:h:STEP, 0:w:STEP]
    # interpolation inverse-distance sur une grille grossière, puis agrandissement
    d2 = (gy[..., None] - s[:, 0]) ** 2 + (gx[..., None] - s[:, 1]) ** 2
    wgt = 1.0 / (d2 + (BLOCK / 2) ** 2)
    fy = (wgt * s[:, 2]).sum(-1) / wgt.sum(-1)
    fx = (wgt * s[:, 3]).sum(-1) / wgt.sum(-1)
    fy = cv2.resize(fy.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    fx = cv2.resize(fx.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    stats = dict(n_blocks=int(len(shifts)), n_used=int(len(s)),
                 median_dy=float(np.median(s[:, 2])), median_dx=float(np.median(s[:, 3])),
                 p90_abs_shift=float(np.percentile(np.hypot(s[:, 2], s[:, 3]), 90)),
                 spread_std_px=float(np.hypot(*s[:, 2:4].std(0))))
    return fy, fx, stats


def warp(mov: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    """Applique le champ : sortie(y, x) = mov(y - dy, x - dx)."""
    h, w = fy.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(mov, xx - fx, yy - fy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def verify(ref_rgb: np.ndarray, warped_rgb: np.ndarray, min_corr=0.3) -> dict:
    """Décalages résiduels après recalage (devraient être << 1 px)."""
    s = block_shifts(ref_rgb, warped_rgb)
    s = s[s[:, 4] >= min_corr]
    r = np.hypot(s[:, 2], s[:, 3])
    return dict(n_blocks=int(len(s)), residual_median_px=float(np.median(r)),
                residual_p90_px=float(np.percentile(r, 90)), residual_max_px=float(r.max()),
                residual_median_cm=float(np.median(r) * 25), residual_p90_cm=float(np.percentile(r, 90) * 25))


def coregister(ref_rgb: np.ndarray, mov_rgb: np.ndarray):
    sh = block_shifts(ref_rgb, mov_rgb)
    fy, fx, stats = fit_field(sh, ref_rgb.shape[:2])
    warped = warp(mov_rgb, fy, fx)
    stats["verification"] = verify(ref_rgb, warped)
    return warped, (fy, fx), stats, sh
