"""Lecture des carreaux et passage à la résolution effective de 25 cm."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rasterio

NATIVE_GSD = 0.10   # m, grille livrée
EFFECTIVE_GSD = 0.25  # m, résolution réelle en haute montagne
FACTOR = EFFECTIVE_GSD / NATIVE_GSD  # 2.5


def read_rgb(path: Path | str) -> tuple[np.ndarray, rasterio.Affine]:
    """Carreau complet en uint8 HxWx3 (grille 10 cm) + transformée affine."""
    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3])
        tr = src.transform
    return np.ascontiguousarray(arr.transpose(1, 2, 0)), tr


def to_effective(rgb10: np.ndarray) -> np.ndarray:
    """10 cm -> 25 cm par moyenne de surface (10000 px -> 4000 px)."""
    h, w = rgb10.shape[:2]
    return cv2.resize(rgb10, (int(round(w / FACTOR)), int(round(h / FACTOR))), interpolation=cv2.INTER_AREA)


def load_effective(path: Path | str) -> tuple[np.ndarray, rasterio.Affine]:
    """Carreau à 25 cm (uint8 4000x4000x3) et sa transformée affine (pixels de 25 cm)."""
    rgb10, tr = read_rgb(path)
    rgb = to_effective(rgb10)
    tr25 = tr * rasterio.Affine.scale(rgb10.shape[1] / rgb.shape[1], rgb10.shape[0] / rgb.shape[0])
    return rgb, tr25


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def excess_green(rgb: np.ndarray) -> np.ndarray:
    """ExG normalisé : >0 ~ végétation verte (pas de proche infrarouge dans SWISSIMAGE RGB)."""
    f = rgb.astype(np.float32) + 1.0
    s = f.sum(-1)
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    return 2 * g - r - b


def effective_resolution_check(rgb10: np.ndarray, size: int = 2000) -> dict:
    """Mesure la part d'énergie spatiale au-delà de la fréquence de Nyquist d'une grille 25 cm.

    Si l'image est vraiment à 10 cm, une part notable de l'énergie (hors basses fréquences)
    se trouve entre 1/(2*0.25 m) et 1/(2*0.10 m). Si elle est rééchantillonnée depuis 25 cm,
    cette bande est presque vide.
    """
    h, w = rgb10.shape[:2]
    y0, x0 = (h - size) // 2, (w - size) // 2
    g = luminance(rgb10[y0:y0 + size, x0:x0 + size])
    g = g - g.mean()
    win = np.outer(np.hanning(size), np.hanning(size))
    p = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(size, d=NATIVE_GSD))
    fr = np.hypot(*np.meshgrid(fy, fy))  # cycles / m
    nyq25 = 1 / (2 * EFFECTIVE_GSD)  # 2 cycles/m
    band_low = (fr > 0.2) & (fr <= nyq25)
    band_high = (fr > nyq25) & (fr <= 1 / (2 * NATIVE_GSD))
    return {
        "energy_ratio_above_25cm_nyquist": float(p[band_high].sum() / (p[band_low].sum() + p[band_high].sum())),
        "mean_power_ratio_high_vs_low": float(p[band_high].mean() / p[band_low].mean()),
    }
