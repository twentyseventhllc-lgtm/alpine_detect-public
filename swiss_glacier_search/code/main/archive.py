"""archive.py: single photos of the national photo archive (scanned film, 1950 to 2010) at one place.
    photos(E, N, collection="farbe") -> list of (day, id, {ending: address})
    window(address, E, N, half) -> RGB array, pixel size, E and N of the upper left corner (reads only the few blocks that are needed)"""
import sys, os
S = "/data/glacier_work"; sys.path[:0] = [S + "/search"]; sys.dont_write_bytecode = True
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", CURL_CA_BUNDLE="/root/.ccr/ca-bundle.crt", GDAL_HTTP_MULTIPLEX="NO")
import numpy as np, rasterio, cv2
from rasterio.windows import from_bounds
from pyproj import Transformer
from place import W
T = Transformer.from_crs(2056, 4326, always_xy=True)
def photos(E, N, collection="farbe"):
    lon, lat = T.transform(E, N); ids = []; url = f"https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.lubis-luftbilder_{collection}/items"; p = {"bbox": f"{lon-1e-5},{lat-1e-5},{lon+1e-5},{lat+1e-5}", "limit": 100}
    while url:
        j = W.get(url, params=p, timeout=60).json(); p = None; ids += j.get("features", []); url = next((k["href"] for k in j.get("links", []) if k.get("rel") == "next"), None)
    return sorted((f["properties"]["datetime"][:10], f["id"], {k.split(f["id"])[-1]: a["href"] for k, a in f["assets"].items()}) for f in ids)
def window(address, E, N, half):
    with rasterio.open("/vsicurl/" + address) as r:
        w = from_bounds(E - half, N - half, E + half, N + half, r.transform).round_offsets().round_lengths(); a = r.read(window=w, boundless=True, fill_value=0); t = r.window_transform(w)
        if a.dtype != np.uint8: a = np.clip(a / max(1, np.percentile(a, 99.8)) * 255, 0, 255).astype(np.uint8)
        return np.moveaxis(a[:3], 0, -1) if a.shape[0] >= 3 else np.repeat(np.moveaxis(a[:1], 0, -1), 3, 2), abs(t.a), t.c, t.f
if __name__ == "__main__":
    E, N, half, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; P = []
    for day, i, a in photos(E, N, sys.argv[5] if len(sys.argv) > 5 else "farbe"):
        k = "_op_2056.tif" if "_op_2056.tif" in a else "_2056.tif"
        try: im, px, x0, y0 = window(a[k], E, N, half)
        except Exception as e: print(day, i, k, "ERR", str(e)[:140]); continue
        print(day, i, k, im.shape, "pixel", round(px, 3), "m"); q = cv2.resize(im, (420, 420), interpolation=cv2.INTER_NEAREST if im.shape[0] < 140 else cv2.INTER_AREA); cv2.rectangle(q, (0, 0), (250, 24), (255, 255, 255), -1); cv2.putText(q, f"{day} {i[-7:]} {px:.2f}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
        c = 210; [cv2.line(q, a1, b1, (255, 0, 255), 1) for a1, b1 in (((c, 26), (c, 60)), ((c, 360), (c, 419)), ((0, c), (40, c)), ((380, c), (419, c)))]; P.append(q)
    while len(P) % 6: P.append(np.full((420, 420, 3), 255, np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(P[i:i + 6]) for i in range(0, len(P), 6)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
