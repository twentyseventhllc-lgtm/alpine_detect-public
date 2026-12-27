"""kry.py: the yearly glacier flights of swisstopo (collection "special flights", 2012 to 2026, pixels of about 10 cm), read by rectangle from the files on the server.
    flights(E, N) -> list of dict(id, day, time, rgb=address, nrgb=address or None, dsm=address)          one per flight that covers the point
    read(address, E0, N0, E1, N1) -> dict(img, valid, res, E0, N1) in the pixels of the file itself (nothing resampled)
    row(out, E, N, size, ids or None, px)  : the same place on all flights in one picture"""
import sys, os, json, threading
S = "/data/glacier_work"; sys.path[:0] = [S + "/search"]; sys.dont_write_bytecode = True
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="1", CURL_CA_BUNDLE="/root/.ccr/ca-bundle.crt", GDAL_HTTP_MULTIPLEX="NO", GDAL_CACHEMAX="256", VSI_CACHE="TRUE", VSI_CACHE_SIZE="50000000")
import numpy as np, rasterio, cv2
from rasterio.windows import Window
from pyproj import Transformer
T = Transformer.from_crs(2056, 4326, always_xy=True); API = "https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.spezialbefliegungen/items"; _F = {}
def items(E0, N0, E1, N1):
    from place import W
    a = T.transform([E0, E1, E0, E1], [N0, N0, N1, N1]); url = API; p = {"bbox": f"{min(a[0]):.6f},{min(a[1]):.6f},{max(a[0]):.6f},{max(a[1]):.6f}", "limit": 100}; F = []
    while url:
        j = W.get(url, params=p, timeout=60).json(); p = None; F += j.get("features", []); url = next((k["href"] for k in j.get("links", []) if k.get("rel") == "next"), None)
    out = []
    for f in F:
        A = {k.split(f["id"] + "-")[-1]: v["href"] for k, v in f["assets"].items()}
        if not any(k.endswith("rgb-mosaic.tif") or "nrgb" in k or "rgbn" in k for k in A): continue
        out.append(dict(id=f["id"], day=f["properties"]["datetime"][:10], time=f["properties"]["datetime"][11:16], rgb=next((v for k, v in A.items() if k.endswith("rgb-mosaic.tif")), None), nrgb=next((v for k, v in A.items() if "nrgb" in k or "rgbn" in k), None), dsm=next((v for k, v in A.items() if "dsm-raster" in k), None), geometry=f["geometry"]))
    return sorted(out, key=lambda d: (d["day"], d["time"]))
def flights(E, N): return items(E - .5, N - .5, E + .5, N + .5)
def opened(address, level=None):
    """level 0: the half size copy inside the file (20 cm pixels from a 10 cm photo); None: the photo itself."""
    k = (address, threading.get_ident(), level)
    if k not in _F: _F[k] = rasterio.open("/vsicurl/" + address, **({} if level is None else {"overview_level": level}))
    return _F[k]
def read(address, E0, N0, E1, N1, bands=None, level=None):
    r = opened(address, level); t = r.transform; c0, c1 = int(np.floor((E0 - t.c) / t.a)), int(np.ceil((E1 - t.c) / t.a)); r0, r1 = int(np.floor((N1 - t.f) / t.e)), int(np.ceil((N0 - t.f) / t.e)); w = Window(c0, r0, c1 - c0, r1 - r0)
    a = r.read(bands, window=w, boundless=True, fill_value=0); m = r.dataset_mask(window=w, boundless=True) if r.nodata is None else (a[0] != r.nodata).astype(np.uint8) * 255
    if m.max() and r.nodata is None and (a.max(0) == 0).any(): m = np.where(a.max(0) == 0, 0, m).astype(np.uint8)
    return dict(img=np.moveaxis(a, 0, -1), valid=m > 0, res=t.a, E0=t.c + c0 * t.a, N1=t.f + r0 * t.e)
def tile(d, E, N, size, px, label, cross=True, gain=None, marks=()):
    a = d["img"][..., :3]
    if a.dtype != np.uint8: a = np.clip(a / max(1., np.percentile(a, 99.5)) * 255, 0, 255).astype(np.uint8)
    if gain: a = np.clip(a.astype(float) * gain, 0, 255).astype(np.uint8)
    n = d["img"].shape[0]; k = px / size; M = np.float32([[d["res"] * k, 0, (d["E0"] - (E - size / 2)) * k], [0, d["res"] * k, ((N + size / 2) - d["N1"]) * k]]); M[:, 2] += .5 * d["res"] * k - .5
    a = cv2.warpAffine(a, M, (px, px), flags=cv2.INTER_NEAREST if d["res"] * k > 6 else cv2.INTER_AREA if d["res"] * k < 1 else cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    cv2.rectangle(a, (0, 0), (9 * len(label) + 8, 22), (255, 255, 255), -1); cv2.putText(a, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1, cv2.LINE_AA); bar = max(v for v in (.2, .5, 1, 2, 5, 10, 20, 50, 100, 200) if v <= size / 3.2); cv2.line(a, (8, px - 9), (8 + int(bar * k), px - 9), (255, 255, 255), 5); cv2.line(a, (8, px - 9), (8 + int(bar * k), px - 9), (0, 0, 0), 2); cv2.putText(a, f"{bar} m", (10, px - 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(a, f"{bar} m", (10, px - 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
    c = px // 2
    if cross:
        for p, q in (((c, 24), (c, int(.18 * px))), ((c, int(.82 * px)), (c, px)), ((0, c), (int(.15 * px), c)), ((int(.85 * px), c), (px, c))): cv2.line(a, p, q, (255, 0, 255), 1)
    for m in marks: q = (int((m[0] - E + size / 2) * k), int((N + size / 2 - m[1]) * k)); cv2.circle(a, q, 14, (255, 0, 255), 2, cv2.LINE_AA); cv2.putText(a, str(m[2]), (q[0] + 16, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 255), 2, cv2.LINE_AA)
    return a
def row(out, E, N, size, which=None, px=420, cols=5, kind="rgb", gain=None, marks=(), shifts={}):
    P = []; F = [f for f in flights(E, N) if f[kind] and (which is None or f["id"] in which or f["day"][:4] in which)]
    for f in F:
        e, n = E + shifts.get(f["id"], (0, 0))[0], N + shifts.get(f["id"], (0, 0))[1]
        try: d = read(f[kind], e - size / 2 - .3, n - size / 2 - .3, e + size / 2 + .3, n + size / 2 + .3)
        except Exception as x: print(f["id"], "ERR", str(x)[:150]); continue
        if not d["valid"].any(): print(f["id"], "no picture here"); continue
        P.append(tile(d, e, n, size, px, f"{f['day']} {f['time']} {d['res']*100:.0f}cm", gain=gain, marks=marks))
    while len(P) % cols: P.append(np.full((px, px, 3), 255, np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(P[i:i + cols]) for i in range(0, len(P), cols)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); return F
if __name__ == "__main__":
    E, N, size, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; F = row(out, E, N, size, sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "all" else None, kind=sys.argv[6] if len(sys.argv) > 6 else "rgb"); print(len(F), "flights:", *(f["id"] for f in F))
