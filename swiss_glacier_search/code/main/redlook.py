"""redlook.py AREA YEAR OUT [n] : pictures of the spots whose own colour is cloth-like red (hue -18..25), bright enough to have a colour, and not a crevasse or shadow edge.
An edge spot has much darker ground on one side: the darkest tenth within 0.8 m is below half of the spot's own lightness."""
import sys, pickle, os
S = "/data/glacier_work"; sys.path[:0] = [S + "/tools", S + "/search"]; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, cv2
from look import panel
from inside import glacier_of
def table(area, y, lo=-18, hi=25, L=33, chroma=4.5, contrast=8, rate=60):
    t = pickle.load(open(f"{S}/search/out/{area}_{y}.pkl", "rb")); t = t[t.colour == "red"].reset_index(drop=True); t["rank"] = range(1, len(t) + 1); t["h"] = (t.hue + 180) % 360 - 180
    u = t[t.h.between(lo, hi) & (t.chroma > chroma) & (t.contrast > contrast) & (t.L > L) & (t.rate_general < rate)].copy(); u["glacier"], u["dist"] = glacier_of(area, u); return u.reset_index(drop=True)
def pictures(u, y, out, n=48, size=10, cols=8, px=330):
    P = []
    for r in u.head(n).itertuples():
        a = panel(y, r.E, r.N, size, .1, px=px); cv2.rectangle(a, (px - 78, px - 34), (px - 6, px - 8), (255, 255, 255), -1); cv2.putText(a, f"#{r.rank}", (px - 74, px - 14), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA); P.append(a)
    while len(P) % cols: P.append(np.full((px, px, 3), 255, np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(P[i:i + cols]) for i in range(0, len(P), cols)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); return out
if __name__ == "__main__":
    area, y, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 48; u = table(area, y); print(area, y, len(u), "cloth-like red spots, pictures of", min(n, len(u)))
    print(u[["rank", "E", "N", "length_m", "width_m", "rate_general", "h", "chroma", "L", "contrast", "glacier", "dist"]].head(n).round(1).to_string(index=False)); pictures(u, y, out, n)
