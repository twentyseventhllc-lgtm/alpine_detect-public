"""motion.py: how far did the ice move between two flights? Brightness patterns of patches are searched on the other photo.
    track(imgA, imgB, points, patch_m, reach_m) with pictures from grid(flight or year, E0, N0, E1, N1, res) -> table E, N, dE, dN, match, gap (match of the best place minus the best other place)"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, pandas as pd
from kry import items, read
from kscan import rgb8
def grid(f, E0, N0, E1, N1, res=.25, kind=None):
    """brightness of the ground on a grid of res metres; f: a flight of kry.items, or a year of the standard photos"""
    if isinstance(f, int):
        from finder import read_window
        p = read_window(f, E0, N0, E1, N1); img, r0, v, x0, y0 = p.img, p.res, p.valid, p.transform.c, p.transform.f
    else:
        k = kind or ("rgb" if f["rgb"] else "nrgb"); d = read(f[k], E0, N0, E1, N1); img, r0, v, x0, y0 = rgb8(f, d) if d["img"].dtype != np.uint8 else d["img"], d["res"], d["valid"], d["E0"], d["N1"]
    g = img[..., :3].astype(np.float32).mean(2); w, h = int(round((E1 - E0) / res)), int(round((N1 - N0) / res)); k = r0 / res; M = np.float32([[k, 0, (x0 - E0) / res + .5 * k - .5], [0, k, (N1 - y0) / res + .5 * k - .5]])
    if r0 < res * .8: g = cv2.GaussianBlur(g, (0, 0), .45 * res / r0)
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR), cv2.warpAffine(v.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
def flat(g, s):
    m = cv2.GaussianBlur(g, (0, 0), s); d = np.sqrt(cv2.GaussianBlur((g - m) ** 2, (0, 0), s) + 4); return (g - m) / d
def track(A, B, E0, N1, points, res=.25, patch=40., reach=60., guess=(0, 0), s=6., va=None, vb=None):
    a, b = flat(A, s / res), flat(B, s / res); p, q = int(patch / res / 2), int(reach / res); R = []
    for E, N in points:
        x, y = int((E - E0) / res), int((N1 - N) / res); gx, gy = int(guess[0] / res), int(-guess[1] / res); x2, y2 = x + gx, y + gy
        if x - p < 0 or y - p < 0 or x + p >= a.shape[1] or y + p >= a.shape[0] or x2 - p - q < 0 or y2 - p - q < 0 or x2 + p + q >= b.shape[1] or y2 + p + q >= b.shape[0]: continue
        if va is not None and va[y - p:y + p, x - p:x + p].mean() < .95: continue
        if vb is not None and vb[y2 - p:y2 + p, x2 - p:x2 + p].mean() < .95: continue
        m = cv2.matchTemplate(b[y2 - p - q:y2 + p + q, x2 - p - q:x2 + p + q], a[y - p:y + p, x - p:x + p], cv2.TM_CCOEFF_NORMED); _, v, _, o = cv2.minMaxLoc(m); m2 = m.copy(); r = max(3, int(3 / res)); m2[max(0, o[1] - r):o[1] + r + 1, max(0, o[0] - r):o[0] + r + 1] = -1; v2 = m2.max()
        R.append(dict(E=E, N=N, dE=(o[0] - q + gx) * res, dN=-(o[1] - q + gy) * res, match=v, gap=v - v2))
    return pd.DataFrame(R)
def mosaic(f, E0, N0, E1, N1, res=.5, step=250., kind=None, workers=4):
    """like grid, for large rectangles: read tile by tile"""
    from concurrent.futures import ThreadPoolExecutor
    w, h, s = int(round((E1 - E0) / res)), int(round((N1 - N0) / res)), int(round(step / res)); G, V = np.zeros((h, w), np.float32), np.zeros((h, w), bool)
    def one(c):
        e, n = c; m = 2.; e2, n2 = min(e + step, E1), min(n + step, N1); g, v = grid(f, e - m, n - m, e2 + m, n2 + m, res, kind); k = int(m / res); return e, n, e2, n2, g[k:-k, k:-k], v[k:-k, k:-k]
    with ThreadPoolExecutor(workers) as p:
        for e, n, e2, n2, g, v in p.map(one, [(e, n) for e in np.arange(E0, E1, step) for n in np.arange(N0, N1, step)]):
            x, y = int(round((e - E0) / res)), int(round((N1 - n2) / res)); hh, ww = min(g.shape[0], h - y), min(g.shape[1], w - x); G[y:y + hh, x:x + ww] = g[:hh, :ww]; V[y:y + hh, x:x + ww] = v[:hh, :ww]
    return G, V
if __name__ == "__main__":
    E, N = 2625000., 1089850.; H = 260.; F = {f["id"]: f for f in items(E - 200, N - 150, E + 200, N + 150)}; box = (E - H, N - H, E + H, N + H); P = [(E + i, N + j) for i in range(-80, 81, 20) for j in range(-80, 81, 20)]
    a23 = F["kry-2023-08-21t09070000"]; a24 = F["kry-2024-08-20t10560000"]; a25 = F["kry-2025-09-06t10400000"]; G = {}
    for k, f in (("Aug 2023", a23), ("Sep 2023", 2023), ("2024", a24), ("2025", a25)): G[k] = grid(f, *box)
    for a, b, patch, reach in (("Aug 2023", "Sep 2023", 30, 12), ("Aug 2023", "2024", 50, 70), ("Sep 2023", "2024", 50, 70), ("2024", "2025", 50, 70)):
        t = track(G[a][0], G[b][0], E - H, N + H, P, patch=patch, reach=reach, va=G[a][1], vb=G[b][1]); g = t[(t.match > .3) & (t.gap > .06)]; t["L"] = np.hypot(t.dE, t.dN)
        print("==", a, "->", b, len(t), "patches, clear:", len(g), "median shift", g[["dE", "dN"]].median().round(2).to_dict(), "match", round(g.match.median(), 2) if len(g) else None); print(g.round(2).head(24).to_string(index=False))
