"""First contact with the real photo servers: is the picture right, how fine is it, how many bytes, how fast? Compared with a photo of the same flight that is on disk."""
import os, sys, time
S = "/data/glacier_work"; os.environ["FINDER_SITES"] = S + "/search/sites_all.json"; os.environ["FINDER_LIMIT_GB"] = "25"; sys.dont_write_bytecode = True; sys.path.insert(0, S + "/tools")
import cv2, numpy as np
from finder import photo, find_colour, bytes_total
R = "/data/alpine_detect/"
E, N = 2625304.6, 1092561.0                       # known place: red-clothed hiker(s) at a path junction
for y in (2017, 2020, 2023):
    for src in ("geotiff", "wms"):
        t = time.time(); b = bytes_total()
        try: p = photo(y, E - 12.8, N - 12.8, E + 12.8, N + 12.8, res=.1, source=src, on_missing="mark")
        except Exception as e: print(y, src, type(e).__name__, str(e)[:300]); continue
        cv2.imwrite(f"{S}/search/out/first_{y}_{src}.png", cv2.resize(p.img[..., ::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)); c = find_colour(p, colours=("red",))
        print(y, src, p.img.shape, f"valid {p.valid.mean():.2f}, {time.time() - t:.1f} s, {(bytes_total() - b) / 1e6:.2f} MB; best red spots:", [(round(r.E - E, 1), round(r.N - N, 1), round(r.length_m, 2), round(r.rate_km2, 1)) for r in c.head(3).itertuples()])
b = R + "data/wms25/2023/2627500-1089500.jpg"
if os.path.exists(b):
    a = cv2.imread(b)[..., ::-1]
    for src in ("geotiff", "wms"):
        t = time.time(); b0 = bytes_total(); p = photo(2023, 2627500, 1089500, 2627750, 1089750, res=.25, source=src, on_missing="mark"); d = np.abs(p.img.astype(int) - a.astype(int)); g0, g1 = (cv2.cvtColor(v, cv2.COLOR_RGB2GRAY).astype(np.float32) for v in (a, p.img)); sh, q = cv2.phaseCorrelate(g0, g1, cv2.createHanningWindow(g0.shape[::-1], cv2.CV_32F))
        print(f"block of 250 m, 2023, {src}: mean difference to the picture on disk {d.mean():.2f} of 255, 99 % below {np.percentile(d, 99):.0f}; shift {sh[0] * .25:.2f}, {sh[1] * .25:.2f} m (quality {q:.2f}); {time.time() - t:.1f} s, {(bytes_total() - b0) / 1e6:.2f} MB")
