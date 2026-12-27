"""inside.py AREA YEAR COLOUR [n]: the best spots with the official glacier (2016 outline) each lies in, and picture sheets for a chosen glacier."""
import sys, json, pickle
S = "/data/glacier_work"; sys.path[:0] = [S + "/tools", S + "/search"]; sys.dont_write_bytecode = True
import shapely, numpy as np, pandas as pd
O = json.load(open(S + "/search/out/outlines2016.json"))
def glacier_of(area, t, near=60.):
    g = [(o["name"] or o["sgi"], o["sgi"], shapely.from_wkt(o["wkt"])) for o in O[area] if o["area"] > 5000]; out = np.full(len(t), "", object); d = np.full(len(t), np.inf); p = shapely.points(t.E.to_numpy(), t.N.to_numpy())
    for n, s, w in g: v = shapely.distance(p, w); m = v < d; d[m] = v[m]; out[m] = f"{n} [{s}]"
    return out, d
if __name__ == "__main__":
    area, y, c = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 150
    t = pickle.load(open(f"{S}/search/out/{area}_{y}.pkl", "rb")); t = t[t.colour == c].reset_index(drop=True); t["rank"] = range(1, len(t) + 1); u = t.head(n).copy(); u["glacier"], u["dist"] = glacier_of(area, u)
    for g, k in u.groupby("glacier"): print(f"{g}: {len(k)} of the first {n}; inside {int((k.dist == 0).sum())}; ranks", k["rank"].tolist()[:40])
