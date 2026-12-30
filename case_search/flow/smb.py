"""Yearly mass balance (m of ice per year) as a function of height, for any glacier: GLAMOS height bins, long series for early years, shifted to the measured volume change."""
import collections, functools
import numpy as np
from .grids import ROOT

RHO = 0.9
# area -> {glacier id: sources of the height profile}; None = every other glacier of the area
SRC = dict(ALE=["B36-26"], MOR=["E22-03", "E22-16"], COR=["B83-03"], MAT=["B56-03"], TSF=["B22-01"], SAS=["B52-32", "B51-41"], CHE=["B52-29", "B52-32"], OGH=["B56-03"], WEN=["B43-03", "A54g-03"],
           STE=["B43-03", "A54g-03"], GAU=["A54g-03", "B43-03"], HUF=["B43-03", "A54g-03"], WEI=["B56-03"], PIG=["B82-14", "B82-27"])
LONG = {"ALE": "B36-26", "MOR": "A10g-05", "WEN": "B43-03", "STE": "B43-03", "GAU": "B43-03", "HUF": "B43-03"}      # long series used for years without own data; default Aletsch
ZG = np.arange(1500., 4601., 50.)


@functools.lru_cache(None)
def bins():
    L = open(ROOT / "data/glamos/massbalance_fixdate_elevationbins.csv", encoding="utf8", errors="replace").read().split("\n"); i = next(n for n, l in enumerate(L) if l.startswith("glacier name")); d = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in L[i + 3:]:
        q = l.split(",")
        if len(q) > 10: d[q[1]][int(q[4][:4])].append(((float(q[9]) + float(q[10])) / 2, float(q[7]) / 1000 / RHO))
    out = {}
    for g, y in d.items():
        out[g] = {}
        for t, v in y.items():
            v = np.array(sorted(v)); z, b = v[:, 0], v[:, 1]
            if len(z) < 3: continue
            p = np.interp(ZG, z, b); s = np.polyfit(z[:4], b[:4], 1)[0]; s = np.clip(s, .003, .012); lo = ZG < z[0]; p[lo] = b[0] + s * (ZG[lo] - z[0]); out[g][t] = p
    return out


@functools.lru_cache(None)
def geodetic():
    L = open(ROOT / "data/glamos/volumechange.csv").read().split("\n"); i = next(n for n, l in enumerate(L) if l.startswith("SGI-ID")); d = collections.defaultdict(list)
    yr = lambda s: int(s[:4]) + (0.75 if s[4:6] == "99" else (int(s[4:6]) - 1) / 12)
    for l in L[i + 3:]:
        q = l.split(",")
        if len(q) > 11 and q[11]: d[q[0]].append(dict(s0=q[1], s1=q[2], t0=yr(q[3]), t1=yr(q[4]), b=float(q[11]) / RHO, dh=float(q[10]) if q[10] else np.nan, sigma=float(q[12] or "nan"), a=float(q[7] or "nan")))
    return d


def profile(area, years):
    """b[year, height] before the shift to the volume change."""
    B = bins(); src = [B[s] for s in SRC[area] if s in B]; ref = B[LONG.get(area, "B36-26")]; out = []
    own = {t: np.mean([s[t] for s in src if t in s], 0) for t in years if any(t in s for s in src)}
    ov = [t for t in own if t in ref]; mo, mr = np.mean([own[t] for t in ov], 0), np.mean([ref[t] for t in ov], 0)
    for t in years:
        if t in own: out.append(own[t])
        else:
            r = ref.get(t); r = mr if r is None else r; out.append(mo + (r - mr))
    return np.array(out)
