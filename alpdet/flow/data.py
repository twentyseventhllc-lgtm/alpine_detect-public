"""Grille commune du modèle (50 m, LV95) : lit rocheux, surfaces de 1982 et ~2015, vitesses mesurées.

Sources : ETH SwissGlacierThickness-R2020 (Grab et al. 2021) ; swisstopo DHM25, aperçu à 50 m ; icetrack.
Tableaux orientés comme une image : ligne 0 au nord.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

from ..tiles import ROOT

DX = 50.0
E0, N1, NX, NY = 2623000.0, 1093000.0, 240, 170      # coin nord-ouest, taille
TR = from_origin(E0, N1, DX, DX)
X, Y = E0 + (np.arange(NX) + .5) * DX, N1 - (np.arange(NY) + .5) * DX
ETH = ROOT / "data" / "eth_thickness"
CACHE = ROOT / "work" / "flow_grids.npz"


def _to_grid(a, tr, resampling, nodata=np.nan):
    out = np.full((NY, NX), np.nan, np.float64)
    reproject(a.astype(np.float64), out, src_transform=tr, dst_transform=TR, src_crs="EPSG:2056", dst_crs="EPSG:2056",
              src_nodata=nodata, dst_nodata=np.nan, resampling=resampling)
    return out


def _eth(name, resampling=Resampling.average):
    with rasterio.open(ETH / f"B56-07_{name}.tif") as s:
        a = s.read(1).astype(np.float64); a[a <= -9999] = np.nan
        return a, s.transform


def dhm25(shift=(0.0, 0.0)):
    """Surface 1981-82 (entiers, au mètre). Coordonnées LV03 décalées de +2 000 000 / +1 000 000."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(ROOT / "data" / "dhm25" / "dhm25_50m_overview.tif") as s:
            a = s.read(1).astype(np.float64)
    a[a == -9999] = np.nan
    w, n = 479987.5 + 2e6, 73987.5 + 9121 * 25 + 1e6
    # L'aperçu couvre 15401 x 9121 mailles de 25 m avec 7701 x 4561 pixels : la maille vaut 49,995 m, pas 50
    px, py = 15401 * 25 / a.shape[1], 9121 * 25 / a.shape[0]
    return _to_grid(a, from_origin(w + shift[0], n + shift[1], px, py), Resampling.bilinear)


# Calage de 1982 sur ~2015, mesuré sur le rocher (n = 5 665 mailles) : résidu NMAD 4,9 m après calage
SHIFT_1982, BIAS_1982 = (-6.7, 12.8), 2.0


def build(shift=SHIFT_1982, bias=BIAS_1982) -> dict:
    s15, tr = _eth("SwissALTI3D_r2019"); th, _ = _eth("IceThickness"); bd, _ = _eth("GlacierBed")
    s2015, H = _to_grid(s15, tr, Resampling.average), np.nan_to_num(_to_grid(np.nan_to_num(th), tr, Resampling.average))
    s1982 = dhm25(shift) - bias
    s2015 = np.where(np.isnan(s2015), s1982, s2015)
    out = dict(s2015=s2015, H2015=H, bed=s2015 - H, s1982=s1982, connu=~np.isnan(_to_grid(s15, tr, Resampling.average)))
    for k in ("Minus", "Plus"):
        u, _ = _eth(f"IceThicknessUncertainty{k}"); out[f"u{k}"] = np.nan_to_num(_to_grid(u, tr, Resampling.average))
    return out


def speeds(pair: str, tag="_tronc", min_n=3) -> dict:
    """Vitesses mesurées (m/an), médiane par maille ; seulement la glace."""
    d = pd.read_csv(ROOT / "outputs" / "glacier" / f"vecteurs{tag}_{pair}.csv")
    d = d[d.ok & (d.surface == "glace")]
    k = d.v_m_an / d.dep_m.clip(lower=1e-6)
    d = d.assign(u=d.dE_c * k, v=d.dN_c * k, c=((d.E - E0) // DX).astype(int), r=((N1 - d.N) // DX).astype(int))
    g = d.groupby(["r", "c"]).agg(u=("u", "median"), v=("v", "median"), n=("u", "size")).reset_index(); g = g[g.n >= min_n]
    U = np.full((NY, NX), np.nan); V = U.copy(); U[g.r, g.c], V[g.r, g.c] = g.u, g.v
    return dict(u=U, v=V)
