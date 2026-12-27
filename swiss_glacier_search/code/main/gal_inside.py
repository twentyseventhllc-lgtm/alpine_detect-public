"""gal_inside.py AREA YEAR COLOUR SGI OUT [n from the ranked table] [n shown] [size]: gallery of the spots on one official glacier (within 60 m)."""
import os, sys, pickle
S = "/data/glacier_work"; os.environ.setdefault("FINDER_SITES", S + "/search/sites_all.json"); os.environ.setdefault("FINDER_LIMIT_GB", "25"); sys.path[:0] = [S + "/tools", S + "/search"]; sys.dont_write_bytecode = True
from finder import gallery
from inside import glacier_of
area, y, c, sgi, out = sys.argv[1:6]; n = int(sys.argv[6]) if len(sys.argv) > 6 else 3000; m = int(sys.argv[7]) if len(sys.argv) > 7 else 60; size = float(sys.argv[8]) if len(sys.argv) > 8 else 12
t = pickle.load(open(f"{S}/search/out/{area}_{y}.pkl", "rb")); t = t[t.colour == c].reset_index(drop=True); t["rank"] = range(1, len(t) + 1); u = t.head(n).copy(); u["glacier"], u["dist"] = glacier_of(area, u)
u = u[u.glacier.str.contains(sgi, regex=False) & (u.dist <= 60)].head(m); gallery(u, int(y), out, n=m, size_m=size, px=250, cols=8); print(len(u), "spots, ranks", u["rank"].tolist())
