"""swissALTI3D édition 2024 à basse résolution : on ne lit que les aperçus internes des fichiers distants (budget)."""
import concurrent.futures as cf, datetime, json, time, urllib.request
import numpy as np, rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling
from ..tiles import ROOT
from . import data as D

OUT = ROOT / "data" / "swissalti3d_2024_10m.npz"; RES = 10
W, NO = int(D.E0), int(D.N1)
NXK, NYK = 12, 9


def items():
    u = "https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.swissalti3d/items?bbox=7.735,45.915,7.90,46.005&limit=100"; out = {}
    while u:
        d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))
        for x in d["features"]:
            _, y, c = x["id"].split("_")[:3]
            if y == "2024":
                out[c] = next(a["href"] for k, a in x["assets"].items() if "_2_2056" in k and k.endswith(".tif"))
        u = next((l["href"] for l in d["links"] if l["rel"] == "next"), None)
    return out


def one(kv):
    c, u = kv; e, n = (int(v) for v in c.split("-"))
    for k in range(5):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="40"):
                with rasterio.open("/vsicurl/" + u) as s:
                    a = s.read(1, out_shape=(1000 // RES, 1000 // RES), resampling=Resampling.average).astype(np.float32)
                    return e, n, a, s.overviews(1), s.nodata
        except Exception as ex:
            err = ex; time.sleep(2)
    return e, n, None, repr(err), None


if __name__ == "__main__":
    I = items(); G = np.full((NYK * 1000 // RES, NXK * 1000 // RES), np.nan, np.float32); bad = []
    I = {c: u for c, u in I.items() if 2623 <= int(c[:4]) < 2635 and 1084 <= int(c[5:]) < 1093}
    with cf.ThreadPoolExecutor(6) as ex:
        for e, n, a, ov, nd in ex.map(one, I.items()):
            if a is None: bad.append((e, n, ov)); continue
            a[a < 0] = np.nan; r, c = (NO // 1000 - 1 - n) * 100, (e - W // 1000) * 100; G[r:r + 100, c:c + 100] = a
    np.savez_compressed(OUT, z=G); print(len(I), "carreaux, aperçus", ov, "échecs", bad, "couvert", np.isfinite(G).mean().round(3))
