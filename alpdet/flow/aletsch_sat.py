"""Vitesses de surface de l'Aletsch mesurées par satellite (TanDEM-X, 2011-2019, médianes), Leinss et Bernhard 2021, ETH, CC BY 4.0."""
import functools

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from . import aletsch as L

D = L.ROOT / "data/aletsch/tandemx"


@functools.lru_cache(None)
def sat():
    def g(n, k=1.0):
        with rasterio.open(D / n) as s:
            o = np.full((L.NY, L.NX), np.nan); reproject(s.read(1).astype(float) * k, o, src_transform=s.transform, src_crs=s.crs, dst_transform=L.TR, dst_crs="EPSG:2056", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear); return o
    return dict(u=g("vel_median-x.tiff", 365.25), v=g("vel_median-y.tiff", 365.25), a=g("vel_abs-median.tiff", 365.25), hiver=g("vel_abs-winter-median.tiff", 365.25), ete=g("vel_abs-summer-median.tiff", 365.25), sx=g("vel_stddev-x.tiff", 365.25), sy=g("vel_stddev-y.tiff", 365.25), n=g("N_samples_vel-abs-median.tiff"))
