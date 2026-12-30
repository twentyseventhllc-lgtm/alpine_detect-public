"""Data grids (50 m, LV95) for every case area: heights now and about 1980, ice outlines, measured speeds, radar thickness.

    python -m case_search.flow.grids AREA ...      writes work/case_search/AREA.npz
Sources: swissALTI3D (newest edition, read at 10 m), DHM25 (repo), ITS_LIVE v2 static map (120 m), GLAMOS radar points and SGI outlines (repo), outlines 2016 (api3.geo.admin.ch).
"""
import concurrent.futures as cf, io, json, sys, time, urllib.parse, urllib.request, zipfile
from pathlib import Path
import numpy as np, rasterio, shapefile
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform as tr
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "work" / "case_search"; DX = 50.
AREAS = dict(ALE=(2634000, 1136000, 2653000, 1160000), MOR=(2786000, 1136000, 2797000, 1148500), COR=(2583000, 1087000, 2594500, 1101500), MAT=(2608000, 1084000, 2631000, 1098000),
             TSF=(2578000, 1126000, 2590000, 1134000), SAS=(2638000, 1105000, 2648000, 1116000), CHE=(2634000, 1096000, 2644000, 1105000), OGH=(2611000, 1095500, 2620000, 1104000),
             WEN=(2671000, 1176000, 2681000, 1184000), STE=(2672000, 1171000, 2682000, 1180000), GAU=(2650000, 1159000, 2664000, 1168500), HUF=(2703000, 1183000, 2717000, 1194500),
             WEI=(2618000, 1103000, 2628000, 1111000), PIG=(2594000, 1087000, 2606000, 1097500))
ITS = "/vsicurl/https://its-live-data.s3.us-west-2.amazonaws.com/velocity_mosaic/v2/static/cog/ITS_LIVE_velocity_120m_RGI11A_0000_v02_"
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="40", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")


def rx(): return sum(int(l.split(":")[1].split()[0]) for l in open("/proc/net/dev") if ":" in l and not l.strip().startswith("lo"))
def ledger(item, n, phase):
    with open(ROOT / "case_search" / "download_ledger.csv", "a") as f: item = item.replace(",", ";"); f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},{item},{n},{phase}\n")


def grid(area):
    e0, n0, e1, n1 = AREAS[area]; nx, ny = int((e1 - e0) / DX), int((n1 - n0) / DX); return from_origin(e0, n1, DX, DX), nx, ny, e0 + (np.arange(nx) + .5) * DX, n1 - (np.arange(ny) + .5) * DX


def alti_items(b):
    lo, la = tr("EPSG:2056", "EPSG:4326", [b[0], b[2], b[0], b[2]], [b[1], b[3], b[3], b[1]]); u = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items?bbox=%f,%f,%f,%f&limit=100" % (min(lo), min(la), max(lo), max(la)); out = {}
    while u:
        d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))
        for x in d["features"]:
            _, y, c = x["id"].split("_")[:3]; h = next((a["href"] for k, a in x["assets"].items() if "_2_2056" in k and k.endswith(".tif")), None)
            if h and (c not in out or y > out[c][0]): out[c] = (y, h)
        u = next((l["href"] for l in d["links"] if l["rel"] == "next"), None)
    return out


def alti_one(kv):
    c, (y, u) = kv; e, n = (int(v) for v in c.split("-"))
    for _ in range(5):
        try:
            with rasterio.Env(**ENV), rasterio.open("/vsicurl/" + u) as s:
                a = s.read(1, out_shape=(100, 100), resampling=Resampling.average).astype(np.float32); a[a < 0] = np.nan; return e, n, int(y), a
        except Exception: time.sleep(2)
    return e, n, 0, None


def alti(area):
    e0, n0, e1, n1 = AREAS[area]; I = {c: v for c, v in alti_items((e0, n0, e1, n1)).items() if e0 // 1000 <= int(c[:4]) < e1 / 1000 and n0 // 1000 <= int(c[5:]) < n1 / 1000}
    G = np.full(((n1 - n0) // 10 + 100, (e1 - e0) // 10 + 100), np.nan, np.float32); Y = np.zeros(((n1 - n0) // 1000 + 1, (e1 - e0) // 1000 + 1), int); top = -(-n1 // 1000)
    with cf.ThreadPoolExecutor(8) as ex:
        for e, n, y, a in ex.map(alti_one, I.items()):
            if a is None: print("missing tile", e, n); continue
            r, c = (top - 1 - n) * 100, (e - e0 // 1000) * 100; q = G[r:r + 100, c:c + 100]; q[:] = a[:q.shape[0], :q.shape[1]]; Y[min(top - 1 - n, Y.shape[0] - 1), e - e0 // 1000] = y
    return G, from_origin(e0 // 1000 * 1000, top * 1000, 10, 10), Y


def outlines16(b):
    g = {}; E = np.arange(b[0], b[2], 5000); N = np.arange(b[1], b[3], 5000)
    for e in E:
        for n in N:
            w = (e, n, min(e + 5000, b[2]), min(n + 5000, b[3])); q = urllib.parse.urlencode(dict(geometryType="esriGeometryEnvelope", geometry=",".join(map(str, w)), sr=2056, layers="all:ch.swisstopo.geologie-gletscherausdehnung", tolerance=0, mapExtent=",".join(map(str, w)), imageDisplay="1000,1000,96", returnGeometry="true", geometryFormat="geojson", lang="en", limit=200))
            for r in json.load(urllib.request.urlopen("https://api3.geo.admin.ch/rest/services/all/MapServer/identify?" + q, timeout=60))["results"]:
                p = r["properties"]; g[r.get("id") or r.get("featureId")] = (p.get("sgi_id"), p.get("name"), shape(r["geometry"]))
    return list(g.values())


def old_outlines(year, b):
    s = shapefile.Reader(str(ROOT / f"data/glamos/sgi{year}/SGI_{year}"), encoding="latin1"); out = []
    for i in s.iterShapes(bbox=None):
        x0, y0, x1, y1 = i.bbox; k = (2e6, 1e6) if x1 < 1e6 else (0, 0)
        if x1 + k[0] < b[0] or x0 + k[0] > b[2] or y1 + k[1] < b[1] or y0 + k[1] > b[3]: continue
        from shapely.affinity import translate
        out.append(translate(shape(i.__geo_interface__), *k))
    return out


def dhm(T, nx, ny):
    with rasterio.open(ROOT / "data/dhm25/dhm25_50m_overview.tif") as s:
        w, n = 479987.5 + 2e6, 73987.5 + 9121 * 25 + 1e6; px, py = 15401 * 25 / s.width, 9121 * 25 / s.height; r0 = int((n - T.f) / py) - 3; c0 = int((T.c - w) / px) - 3
        a = s.read(1, window=((max(r0, 0), r0 + int(ny * DX / py) + 8), (max(c0, 0), c0 + int(nx * DX / px) + 8))).astype(float)
    a[a == -9999] = np.nan; o = np.full((ny, nx), np.nan); reproject(a, o, src_transform=from_origin(w + max(c0, 0) * px, n - max(r0, 0) * py, px, py), dst_transform=T, src_crs="EPSG:2056", dst_crs="EPSG:2056", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear); return o


def itslive(T, nx, ny):
    X, Y = np.meshgrid(T.c + (np.arange(nx) + .5) * DX, T.f - (np.arange(ny) + .5) * DX); r = {}
    xs, ys = (np.array(v).reshape(X.shape) for v in tr("EPSG:2056", "EPSG:32632", X.ravel(), Y.ravel())); from scipy.ndimage import map_coordinates
    with rasterio.Env(**ENV):
        for k in ("vx", "vy", "v", "v_error"):
            with rasterio.open(ITS + k + ".tif") as s:
                c, w = (xs - s.transform.c) / 120 - .5, (s.transform.f - ys) / 120 - .5; r0, c0 = int(w.min()) - 2, int(c.min()) - 2; a = s.read(1, window=((r0, int(w.max()) + 3), (c0, int(c.max()) + 3))).astype(float)
                if s.nodata is not None: a[a == s.nodata] = np.nan
                a[np.abs(a) > 5000] = np.nan; ok = np.isfinite(a); r[k] = map_coordinates(np.where(ok, a, 0), [w - r0, c - c0], order=1); m = map_coordinates(ok.astype(float), [w - r0, c - c0], order=1); r[k] = np.where(m > .6, r[k] / np.maximum(m, .01), np.nan)
    # rotate from UTM 32N grid north to LV95 grid north
    ax, ay = (np.array(v).reshape(X.shape) for v in tr("EPSG:32632", "EPSG:2056", (xs + 100).ravel(), ys.ravel())); ex, ey = (ax - X) / 100, (ay - Y) / 100; r["u"], r["w"] = r["vx"] * ex - r["vy"] * ey, r["vx"] * ey + r["vy"] * ex
    return r


def radar(b):
    z = zipfile.ZipFile(ROOT / "data/glamos/icethickness_2020_r2020.zip"); R = []
    for n in z.namelist():
        if not n.endswith(".txt") or "ReadMe" in n: continue
        # columns: profile, point, glacier, x, y, height model, surface at survey, bed, thickness, ...; first number of the profile name = date of the survey
        L = [l.split("\t") for l in z.read(n).decode("latin1").splitlines() if l and not l.startswith("#")]; q = L[0]
        if len(q) < 9 or not (b[0] - 2e4 < float(q[3]) < b[2] + 2e4 and b[1] - 2e4 < float(q[4]) < b[3] + 2e4): continue
        for q in L:
            try: R.append([float(q[3]), float(q[4]), float(q[6]), float(q[7]), float(q[0][:4]) if q[0][:4].isdigit() else np.nan])
            except (ValueError, IndexError): pass
    R = np.array(R); return R[(R[:, 0] > b[0]) & (R[:, 0] < b[2]) & (R[:, 1] > b[1]) & (R[:, 1] < b[3])] if len(R) else np.zeros((0, 5))


def build(area):
    b = AREAS[area]; T, nx, ny, X, Y = grid(area); r0 = rx(); G, TG, yr = alti(area); z = np.full((ny, nx), np.nan); reproject(G.astype(float), z, src_transform=TG, dst_transform=T, src_crs="EPSG:2056", dst_crs="EPSG:2056", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)
    v = itslive(T, nx, ny); o16 = outlines16(b); ids = sorted({s for s, _, _ in o16 if s}); lab = rasterize([(g, ids.index(s) + 1) for s, _, g in o16 if s], (ny, nx), transform=T, dtype="int32") if o16 else np.zeros((ny, nx), int)
    ras = lambda L: rasterize([(g, 1) for g in L], (ny, nx), transform=T).astype(bool) if L else np.zeros((ny, nx), bool)
    names = {s: n for s, n, _ in o16}; OUT.mkdir(parents=True, exist_ok=True); R = radar(b); zo = dhm(T, nx, ny)
    m16, m73, m31 = lab > 0, ras(old_outlines(1973, b)), ras(old_outlines(1931, b)); rock = ~(m16 | m73 | m31) & np.isfinite(z) & np.isfinite(zo); d = (zo - z)[rock]
    np.savez_compressed(OUT / f"{area}.npz", x=X, y=Y, z=z, z10=G, z10_origin=np.array([TG.c, TG.f]), zyear=yr, z80=zo, m16=m16, m73=m73, m31=m31, lab=lab, ids=np.array(ids), names=json.dumps(names), radar=R, **{"v_" + k: a for k, a in v.items()})
    n = rx() - r0; ledger(f"grids {area}: swissALTI3D 10 m, ITS_LIVE, outlines", n, 2)
    ice = m16; print(f"{area}: {nx}x{ny}, ice now {ice.sum() * .0025:.1f} km2, 1973 {m73.sum() * .0025:.1f}, height years {sorted(set(yr[yr > 0].tolist()))}, 1980 map minus now on rock: median {np.median(d):.1f} m, spread {1.4826 * np.median(np.abs(d - np.median(d))):.1f}; on ice {np.nanmedian((zo - z)[ice]):.1f}; speed known {np.isfinite(v['u'][ice]).mean():.2f}, median {np.nanmedian(v['v'][ice]):.0f} m/yr, error {np.nanmedian(v['v_error'][ice]):.1f}; radar points {len(R)}; {n / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:] or AREAS: build(a)
