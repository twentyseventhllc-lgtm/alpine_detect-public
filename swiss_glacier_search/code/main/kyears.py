"""kyears.py NAME E0 N0 E1 N1 COLOURS [years] [workers]: coloured spots of a rectangle on every yearly glacier flight; one table per flight is kept in search/out/ky_NAME_<flight>.pkl and not made twice."""
import sys, os, time; S = "/data/glacier_work"; sys.path[:0] = [S + "/search", S + "/tools"]; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from kscan import items, scan_box
def path(name, f, k): return f"{S}/search/out/ky_{name}_{f['id']}_{k}.pkl"
def one(a):
    name, box, cols, f, k = a; import cv2; cv2.setNumThreads(1); p = path(name, f, k)
    if os.path.exists(p): return p, "kept"
    t0 = time.time(); t, km2 = scan_box(f, *box, cols, kind=k); keep = t[(t.contrast > 6)] if len(t) else t; tmp = p + f".{os.getpid()}"; pickle.dump(dict(flight=f, kind=k, box=box, km2=km2, colours=cols, t=keep), open(tmp, "wb")); os.replace(tmp, p); return p, f"{km2:.3f} km2, {len(t)} spots, {time.time()-t0:.0f} s"
def load(name, years=None):
    import glob; R = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{S}/search/out/ky_{name}_*.pkl"))]; return [r for r in R if years is None or r["flight"]["day"][:4] in years]
if __name__ == "__main__":
    name = sys.argv[1]; box = tuple(float(v) for v in sys.argv[2:6]); cols = tuple(sys.argv[6].split(",")); years = sys.argv[7].split(",") if len(sys.argv) > 7 and sys.argv[7] != "all" else None; n = int(sys.argv[8]) if len(sys.argv) > 8 else 2
    F = [f for f in items(*box) if f["id"].startswith("kry") and (years is None or f["day"][:4] in years)]; J = [(name, box, cols, f, "rgb" if f["rgb"] else "nrgb") for f in F]
    with ProcessPoolExecutor(n) as p:
        for q in as_completed([p.submit(one, j) for j in J]): print(time.strftime("%H:%M:%S"), *q.result(), flush=True)
    print("done", flush=True)
