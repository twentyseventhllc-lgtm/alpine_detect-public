"""kscan.py: search coloured spots on the yearly glacier flights (kry), any rectangle or outline.
    scan_box(flight, E0, N0, E1, N1, colours) -> table; the pictures are read at the file's own pixel size, blurred to 0.1 m pixels where they are finer
Command line: kscan.py E N half YEAR OUT.jpg [colour]  -> table and gallery of the cloth-like spots of all flights of that year"""
import sys, os; S = "/data/glacier_work"; sys.path[:0] = [S + "/tools", S + "/search"]; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, cv2, rasterio
from affine import Affine
from finder.colour import find_colour
from kry import flights, items, read, tile
_LUT = {}
def rgb8(f, d):
    """8 bit RGB in the usual sRGB curve. 16 bit files hold linear light (N, R, G, B): each band is scaled so that its 50 and 99.5 % points match a neutral ground."""
    a = d["img"]
    if a.dtype == np.uint8: return a[..., :3]
    b = a[..., 1:4].astype(np.float32); v = d["valid"]; hi = np.percentile(b[v], 99, axis=0); md = np.percentile(b[v], 50, axis=0); g = md / md.mean() * hi.mean() / 1.0; x = np.clip(b / (g[None, None] * 1.0), 0, 1.0) if False else np.clip(b * (md.mean() / md)[None, None] / np.percentile(b[v] * (md.mean() / md)[None], 99.5), 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-6), 1 / 2.4) - .055).__mul__(255).clip(0, 255).astype(np.uint8)
def scan_box(f, E0, N0, E1, N1, colours=("red",), kind=None, step=200., pad=6., verbose=False, half=False, keep=None):
    kind = kind or ("rgb" if f["rgb"] else "nrgb"); R = []; km2 = 0.
    for e in np.arange(E0, E1, step):
        for n in np.arange(N0, N1, step):
            if keep is not None and not keep(e, n, min(e + step, E1), min(n + step, N1)): continue
            d = read(f[kind], e - pad, n - pad, min(e + step, E1) + pad, min(n + step, N1) + pad)
            if not d["valid"].any(): continue
            a, v, res = rgb8(f, d), d["valid"], d["res"]
            if half and res < .15:      # average 2 x 2 pixels; the smaller copies inside the files must not be used: they have lost the colours of small things
                h, w = a.shape[0] // 2, a.shape[1] // 2; a = cv2.resize(a[:h * 2, :w * 2], (w, h), interpolation=cv2.INTER_AREA); v = v[:h * 2:2, :w * 2:2]; res = res * 2
            elif res < .095: k = .1 / res; h, w = int(a.shape[0] / k), int(a.shape[1] / k); a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA); v = cv2.resize(v.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; res = .1 if abs(d["img"].shape[0] * d["res"] / h - .1) < 1e-3 else d["img"].shape[0] * d["res"] / h
            t = find_colour(a, res=res, transform=Affine(res, 0, d["E0"], 0, -res, d["N1"]), valid=v, colours=colours, fine=True); t = t[(t.E >= e) & (t.E < min(e + step, E1)) & (t.N >= n) & (t.N < min(n + step, N1))]; R.append(t); km2 += v.mean() * (min(e + step, E1) - e) * (min(n + step, N1) - n) / 1e6
    if not R: return pd.DataFrame(), 0.
    t = pd.concat(R, ignore_index=True).sort_values("score", ascending=False, ignore_index=True); t["flight"] = f["id"]; t["h"] = (t.hue + 180) % 360 - 180; return t, km2
def gallery(f, t, out, n=40, size=6, px=300, cols=8, kind=None):
    kind = kind or ("rgb" if f["rgb"] else "nrgb"); P = []
    for i, r in enumerate(t.head(n).itertuples()):
        d = read(f[kind], r.E - size / 2 - .3, r.N - size / 2 - .3, r.E + size / 2 + .3, r.N + size / 2 + .3); d["img"] = rgb8(f, d); a = tile(d, r.E, r.N, size, px, f"{f['day'][:4]} #{getattr(r, 'k', i)} E{r.E:.0f} N{r.N:.0f}"); P.append(a)
    while len(P) % cols: P.append(np.full((px, px, 3), 255, np.uint8))
    if P: cv2.imwrite(out, np.vstack([np.hstack(P[i:i + cols]) for i in range(0, len(P), cols)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
def cloth(t, lo=-18, hi=25, L=30, chroma=5, contrast=8): return t[t.h.between(lo, hi) & (t.L > L) & (t.chroma > chroma) & (t.contrast > contrast)]
if __name__ == "__main__":
    E, N, h, y, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]; col = sys.argv[6] if len(sys.argv) > 6 else "red"
    for f in items(E - h, N - h, E + h, N + h):
        if f["day"][:4] != y: continue
        t, km2 = scan_box(f, E - h, N - h, E + h, N + h, (col,)); print("==", f["id"], "kind", "rgb" if f["rgb"] else "nrgb", f"{km2:.3f} km2 with a picture", len(t), "spots")
        if not len(t): continue
        u = cloth(t).sort_values("contrast", ascending=False).reset_index(drop=True) if col == "red" else t.sort_values("contrast", ascending=False).head(60).reset_index(drop=True); u["d"] = np.hypot(u.E - E, u.N - N); print(u[["E", "N", "length_m", "width_m", "h", "chroma", "L", "contrast", "rate_km2", "d"]].head(30).round(1).to_string()); u.to_pickle(out.replace(".jpg", f"_{f['id']}.pkl")); gallery(f, u, out.replace(".jpg", f"_{f['id']}.jpg"))
