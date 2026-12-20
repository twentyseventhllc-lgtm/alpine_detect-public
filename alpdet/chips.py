"""Extraction de vignettes depuis la grille native 10 cm."""
from __future__ import annotations

import cv2
import numpy as np

from .imio import FACTOR


def crop(img: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray:
    """Recadrage size x size centré sur (cx, cy), complété par du gris hors image."""
    h, w = img.shape[:2]
    x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
    out = np.full((size, size) + img.shape[2:], 127, img.dtype)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + size, w), min(y0 + size, h)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out


def label_chip(rgb10: np.ndarray, cx25: float, cy25: float, size: int = 256, ring: bool = True) -> np.ndarray:
    """Vignette 256x256 px de la grille 10 cm (25.6 m de côté) avec un repère discret autour du candidat."""
    cx, cy = (cx25 + 0.5) * FACTOR - 0.5, (cy25 + 0.5) * FACTOR - 0.5
    c = crop(rgb10, cx, cy, size).copy()
    if ring:
        m = size // 2
        for (a, b) in (((m - 34, m), (m - 22, m)), ((m + 22, m), (m + 34, m)),
                       ((m, m - 34), (m, m - 22)), ((m, m + 22), (m, m + 34))):
            cv2.line(c, a, b, (255, 0, 255), 2)
    return c


def zoom_chip(rgb10: np.ndarray, cx25: float, cy25: float, native: int = 96, out: int = 256) -> np.ndarray:
    """Zoom : 96 px natifs (9.6 m) agrandis à 256 px, sans repère."""
    cx, cy = (cx25 + 0.5) * FACTOR - 0.5, (cy25 + 0.5) * FACTOR - 0.5
    return cv2.resize(crop(rgb10, cx, cy, native), (out, out), interpolation=cv2.INTER_CUBIC)


def cls_chip(rgb10: np.ndarray, cx25: float, cy25: float, size: int = 64) -> np.ndarray:
    """Vignette 64x64 de la grille 10 cm (6.4 m) pour le classifieur."""
    cx, cy = (cx25 + 0.5) * FACTOR - 0.5, (cy25 + 0.5) * FACTOR - 0.5
    return crop(rgb10, cx, cy, size)


def contact_sheet(chips: list[np.ndarray], captions: list[str], cols: int = 8) -> np.ndarray:
    s = chips[0].shape[0]
    rows = (len(chips) + cols - 1) // cols
    sheet = np.full((rows * (s + 18), cols * s, 3), 255, np.uint8)
    for i, (c, t) in enumerate(zip(chips, captions)):
        r, k = divmod(i, cols)
        sheet[r * (s + 18) + 18:(r + 1) * (s + 18), k * s:(k + 1) * s] = c
        cv2.putText(sheet, t, (k * s + 3, r * (s + 18) + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return sheet
