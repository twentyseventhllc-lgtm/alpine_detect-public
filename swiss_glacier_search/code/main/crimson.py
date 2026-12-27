"""crimson.py AREA YEAR... : spots whose own colour is crimson or pink (hue -40 to 22 degrees), a colour iron-stained rock (hue 35 to 80) does not have; map and list."""
import sys, pickle, os
S = "/data/glacier_work"; sys.path[:0] = [S + "/tools", S + "/search"]; sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from inside import glacier_of
def crimson(area, y, rate=40.):
    t = pickle.load(open(f"{S}/search/out/{area}_{y}.pkl", "rb")); t = t[t.colour == "red"].reset_index(drop=True); t["rank"] = range(1, len(t) + 1); h = (t.hue + 180) % 360 - 180
    u = t[h.between(-40, 22) & (t.chroma > 4.5) & (t.contrast > 8) & (t.L > 30) & (t.rate_general < rate)].copy(); u["h"] = h[u.index]; u["glacier"], u["dist"] = glacier_of(area, u); return u.reset_index(drop=True)
if __name__ == "__main__":
    for y in sys.argv[2:]:
        u = crimson(sys.argv[1], y); print("==", sys.argv[1], y, len(u), "crimson spots"); print(u[["rank", "E", "N", "length_m", "width_m", "rate_general", "h", "chroma", "L", "contrast", "glacier", "dist"]].round(1).head(60).to_string(index=False))
