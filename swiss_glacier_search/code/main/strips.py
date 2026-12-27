"""strips.py E N : every swisstopo flight strip (2005 to 2025) that covers a point: day, start time of the strip (UTC, checked below against shadows), pixel size, purpose; and the sun at that moment.
    from strips import strips, sun"""
import sys, re, math, datetime as dt
S = "/data/glacier_work"; sys.path[:0] = [S + "/search"]; sys.dont_write_bytecode = True
from place import W
from pyproj import Transformer
T = Transformer.from_crs(2056, 4326, always_xy=True); L = "ch.swisstopo.lubis-bildstreifen"
def strips(E, N, time="all", b=100):
    r = W.get("https://wms.geo.admin.ch/", params=dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetFeatureInfo", LAYERS=L, QUERY_LAYERS=L, CRS="EPSG:2056", BBOX=f"{E-b},{N-b},{E+b},{N+b}", WIDTH=101, HEIGHT=101, I=50, J=50, INFO_FORMAT="text/plain", FEATURE_COUNT=200, **({"TIME": time} if time else {})), timeout=60); out = []
    for block in r.text.split("Feature ")[1:]:
        d = dict(re.findall(r"lubis-bildstreifen\.(\w+)\.name = '([^']*)'", block))
        if d: out.append(d)
    return sorted({d["id"]: d for d in out}.values(), key=lambda d: d["id"])
def sun(E, N, t):
    """Height and bearing of the sun (degrees, clockwise from grid north) at a UTC moment; good to about 0.05 degrees."""
    lon, lat = T.transform(E, N); d = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400; g = math.radians((357.529 + .98560028 * d) % 360); q = 280.459 + .98564736 * d
    lam = math.radians(q + 1.915 * math.sin(g) + .020 * math.sin(2 * g)); e = math.radians(23.439 - 3.6e-7 * d); ra = math.atan2(math.cos(e) * math.sin(lam), math.cos(lam)); dec = math.asin(math.sin(e) * math.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * d) % 24; h = math.radians(gmst * 15 + lon) - ra; p = math.radians(lat); alt = math.asin(math.sin(p) * math.sin(dec) + math.cos(p) * math.cos(dec) * math.cos(h)); az = math.atan2(-math.sin(h), math.tan(dec) * math.cos(p) - math.sin(p) * math.cos(h))
    conv = math.radians(lon - 7.439583) * math.sin(math.radians(lat)); return math.degrees(alt), (math.degrees(az) - math.degrees(conv)) % 360
def when(d):
    m = re.match(r"(\d{8})_(\d{2})(\d{2})", d["id"]); return dt.datetime.strptime(m[1] + m[2] + m[3], "%Y%m%d%H%M")
if __name__ == "__main__":
    E, N = map(float, sys.argv[1:3]); reach = float(sys.argv[3]) if len(sys.argv) > 3 else 5000   # the service finds strips by their line on the map, so ask within about 3 to 5 km
    for d in strips(E, N, "all", b=reach):
        t = when(d); a, z = sun(E, N, t); print(d["id"], "pixel", d.get("gsd"), d.get("goal"), f"length {d.get('toposhop_length')} km | sun height {a:.1f}, shadow towards {(z+180)%360:.1f}, 1 m throws {1/math.tan(math.radians(a)):.2f} m")
