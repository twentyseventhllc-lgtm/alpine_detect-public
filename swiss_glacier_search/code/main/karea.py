"""karea.py AREA YEARS COLOURS [workers] [minutes]: coloured spots of a whole search area on the yearly glacier flights (averaged to 20 cm: that is the colour detail of these files anyway).
Work goes cell by cell (500 m), every finished cell is kept in search/out/kc/, so the program can be stopped and started again."""
import sys, os, time, json, glob, pickle; S = "/data/glacier_work"; sys.path[:0] = [S + "/search", S + "/tools"]; sys.dont_write_bytecode = True; os.environ.setdefault("FINDER_SITES", S + "/search/sites_all.json")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from kscan import items, scan_box
OUT = S + "/search/out/kc/"; os.makedirs(OUT, exist_ok=True); C = 500
EXTRA = {"brz": (2624200, 1087200, 2625900, 1090800)}
def shape(area):
    from finder.area import area_of
    return area_of(area)
def cells(area):
    from shapely.geometry import box
    g = box(*EXTRA[area]) if area in EXTRA else shape(area); E0, N0, E1, N1 = (int(v) for v in g.bounds)
    return [(e, n) for e in range(E0 // C * C, E1 + 1, C) for n in range(N0 // C * C, N1 + 1, C) if g.intersects(box(e, n, e + C, n + C))]
def one(a):
    import cv2; cv2.setNumThreads(1); f, k, e, n, cols = a; p = f"{OUT}{f['id']}_{k}_{'-'.join(cols)}_{e}_{n}.pkl"
    if os.path.exists(p): return 0, 0.
    t, km2 = scan_box(f, e, n, e + C, n + C, cols, kind=k, step=250., half=True); t = t[t.contrast > 6] if len(t) else t; pickle.dump(dict(t=t, km2=km2), open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); return len(t), km2
def table(area, year, cols=("red",)):
    """All spots of one area on the flights of one year; the same place on two flights of that year stands twice."""
    R, km2 = [], {}; L = {(e, n) for e, n in cells(area)}
    for p in glob.glob(f"{OUT}kry-{year}*_{'-'.join(cols)}_*.pkl"):
        b = os.path.basename(p)[:-4].split("_"); e, n = int(b[-2]), int(b[-1])
        if (e, n) in L: d = pickle.load(open(p, "rb")); km2[b[0]] = km2.get(b[0], 0) + d["km2"]; (R.append(d["t"].assign(kind=b[1])) if len(d["t"]) else None)
    return (pd.concat(R, ignore_index=True) if R else pd.DataFrame()), km2
if __name__ == "__main__":
    area = sys.argv[1]; years = sys.argv[2].split(","); cols = tuple(sys.argv[3].split(",")); nw = int(sys.argv[4]) if len(sys.argv) > 4 else 2; only = len(sys.argv) > 5 and sys.argv[5] == "rgb"; t0 = time.time(); L = cells(area); E = [c[0] for c in L]; N = [c[1] for c in L]; import rasterio
    F = [f for f in items(min(E), min(N), max(E) + C, max(N) + C) if f["id"].startswith("kry") and f["day"][:4] in years and (f["rgb"] or not only)]; J = []
    from shapely.geometry import shape as geo, box; from shapely.ops import transform; from kry import opened, T
    for f in F:
        k = "rgb" if f["rgb"] else "nrgb"; r = opened(f[k]); f["res"] = r.transform.a; b = r.bounds; g = transform(lambda x, y: T.transform(x, y, direction="INVERSE"), geo(f["geometry"])); f = dict(f); f.pop("geometry")
        J += [(f, k, e, n, cols) for e, n in L if e < b.right and e + C > b.left and n < b.top and n + C > b.bottom and g.intersects(box(e, n, e + C, n + C))]
    J.sort(key=lambda j: (years.index(j[0]["day"][:4]), j[0]["id"], j[2], j[3])); print(area, years, len(L), "cells,", len(J), "to do on flights", sorted({j[0]["id"] for j in J}), flush=True); tot = 0.; m = 0
    with ProcessPoolExecutor(nw) as p:
        for i, q in enumerate(as_completed([p.submit(one, j) for j in J]), 1):
            try: a = q.result(); m += a[0]; tot += a[1]
            except Exception as x: print("ERR", str(x)[:200], flush=True)
            if i % 20 == 0 or i == len(J): print(time.strftime("%H:%M:%S"), f"{i} of {len(J)} cells, {tot:.1f} km2 with a picture, {m} spots, {time.time()-t0:.0f} s", flush=True)
    print("done", flush=True)
