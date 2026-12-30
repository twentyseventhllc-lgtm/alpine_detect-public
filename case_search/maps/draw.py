"""Map pictures and KML / GeoJSON of the zones. Background: swisstopo WMS (free)."""
import json, urllib.request
import numpy as np
from ..flow.grids import DX, ROOT


def background(box, w=1500, layer="ch.swisstopo.pixelkarte-farbe", time=None):
    import cv2
    e0, n0, e1, n1 = [int(v) for v in box]; h = int(round(w * (n1 - n0) / (e1 - e0))); u = f"https://wms.geo.admin.ch/?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS={layer}&STYLES=&CRS=EPSG:2056&BBOX={e0},{n0},{e1},{n1}&WIDTH={w}&HEIGHT={h}&FORMAT=image/jpeg" + (f"&TIME={time}" if time else ""); b = urllib.request.urlopen(u, timeout=60).read(); a = cv2.imdecode(np.frombuffer(b, np.uint8), 1); return a[..., ::-1]


def contours(ice, mask, tol=20.):
    """Outlines of a zone as LV95 polygons."""
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import unary_union
    T = from_origin(ice.x[0] - DX / 2, ice.y[0] + DX / 2, DX, DX); g = unary_union([shape(s) for s, v in shapes(mask.astype(np.uint8), transform=T) if v]); g = g.buffer(40).buffer(-40).simplify(tol); return [p for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.area > 5000]


def picture(path, ice, d, zones, title, points=(), lines=(), box=None, pad=700, note=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if box is None:
        i, j = np.nonzero(zones[.8]); q = [ice.x[j.min()], ice.y[i.max()], ice.x[j.max()], ice.y[i.min()]]
        for _, e, n, *_ in points: q = [min(q[0], e), min(q[1], n), max(q[2], e), max(q[3], n)]
        s = max(q[2] - q[0], q[3] - q[1]) / 2 + pad; ce, cn = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2; box = (ce - s, cn - s, ce + s, cn + s)
    b = background(box); f, ax = plt.subplots(figsize=(8, 8 * (box[3] - box[1]) / (box[2] - box[0]) + .5), dpi=150); ax.imshow(b, extent=(box[0], box[2], box[1], box[3]), alpha=.85)
    for p, c, lw in ((.8, "#1f5fbf", 2.), (.5, "#c2185b", 2.4)):
        for k, g in enumerate(contours(ice, zones[p])): x, y = g.exterior.xy; ax.fill(x, y, color=c, alpha=.13); ax.plot(x, y, color=c, lw=lw, label=f"{int(p * 100)} % zone" if k == 0 else None)
    for name, L in lines: L = np.array(L, float); ax.plot(L[:, 0], L[:, 1], color="#444444", lw=1.6, ls="--", label=name)
    for name, e, n, *m in points: ax.plot(e, n, m[0] if m else "k^", ms=9, mec="black" if m and m[0][0] == "w" else "white", mew=1.4, label=name)
    ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3]); ax.ticklabel_format(useOffset=False, style="plain"); ax.tick_params(labelsize=7); ax.set_title(title, fontsize=10, loc="left"); ax.legend(fontsize=7.5, loc="upper right", framealpha=.9); ax.text(.01, .01, "Map: swisstopo. LV95 metres. " + note, transform=ax.transAxes, fontsize=6.5, bbox=dict(fc="white", ec="none", alpha=.8)); f.tight_layout(); f.savefig(path); plt.close(f)


def wgs(e, n):
    from pyproj import Transformer
    global _T
    try: _T
    except NameError: _T = Transformer.from_crs(2056, 4326, always_xy=True)
    return _T.transform(e, n)


def export(path, items):
    """items: list of dict(name, text, kind='zone'|'point', geom=[polygons LV95] or (E, N), radius=None) -> path.kml and path.geojson (WGS84)."""
    F, K = [], []; esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for it in items:
        if it["kind"] == "point": lo, la = wgs(*it["geom"]); F.append(dict(type="Feature", properties=dict(name=it["name"], text=it["text"], E=it["geom"][0], N=it["geom"][1], radius_m=it.get("radius")), geometry=dict(type="Point", coordinates=[round(lo, 7), round(la, 7)]))); K.append(f"<Placemark><name>{esc(it['name'])}</name><description>{esc(it['text'])}</description><Point><coordinates>{lo:.7f},{la:.7f}</coordinates></Point></Placemark>"); continue
        rings = [[[round(v, 7) for v in wgs(e, n)] for e, n in g.exterior.coords] for g in it["geom"]]; F.append(dict(type="Feature", properties=dict(name=it["name"], text=it["text"]), geometry=dict(type="MultiPolygon", coordinates=[[r] for r in rings]))); K.append(f"<Placemark><name>{esc(it['name'])}</name><description>{esc(it['text'])}</description><Style><LineStyle><color>{it.get('color', 'ff5b18c2')}</color><width>2</width></LineStyle><PolyStyle><color>{it.get('color', 'ff5b18c2').replace('ff', '30', 1)}</color></PolyStyle></Style><MultiGeometry>" + "".join("<Polygon><outerBoundaryIs><LinearRing><coordinates>" + " ".join(f"{a},{b},0" for a, b in r) + "</coordinates></LinearRing></outerBoundaryIs></Polygon>" for r in rings) + "</MultiGeometry></Placemark>")
    json.dump(dict(type="FeatureCollection", features=F), open(str(path) + ".geojson", "w"), ensure_ascii=False); open(str(path) + ".kml", "w", encoding="utf8").write('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Search zones 2027</name>' + "".join(K) + "</Document></kml>")
