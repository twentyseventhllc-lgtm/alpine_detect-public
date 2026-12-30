"""Writes what the moving-surface model (alpdet/flow/evolue.py) needs for one area: bed, ice of the start year, balance.  python -m case_search.flow.b2_prep AREA..."""
import sys
import numpy as np
from scipy import ndimage as ndi
from . import model, smb
from .grids import OUT


def prep(area, t0=None):
    s = model.Ice(area); f = s.fields; t0 = t0 or dict(ALE=1916, MOR=1955, COR=1965, TSF=1935, CHE=1963, OGH=1980, SAS=1980, STE=1990, WEN=1965, GAU=1940, HUF=1955, MAT=1960).get(area, 1950); m = ndi.binary_opening(s.thick(t0) > 5); r = [int(np.argmin(abs(model.EPOCHS - v))) for v in (1980, 2020)]
    np.savez_compressed(OUT / f"b2in_{area}.npz", bed=np.where(s.m73, s.bed, s.z24), z0=s.surf(t0), H0=np.where(m, s.thick(t0), 0), z80=s.surf(s.t80), H80=np.where(s.m73, s.thick(s.t80), 0), t80=s.t80, z24=s.z24, H24=np.where(s.m73, s.thick(s.t24), 0), t24=s.t24, t0=t0, mask=s.m73 | s.raw31 if hasattr(s, "raw31") else s.m73, P=s.P, sh=s.sh, y0=s.years[0], zg=smb.ZG, its=s.its[2], fast=s.its_fast, us80=f[r[0]]["us"], x=s.x, y=s.y); print(area, "start", t0, "ice cells", int(m.sum()))


if __name__ == "__main__":
    for a in sys.argv[1:]: prep(a)
