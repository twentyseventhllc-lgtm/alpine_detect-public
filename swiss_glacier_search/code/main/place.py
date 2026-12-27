"""What the official map services know about one place: day (and hour) of each flight, height and slope of the ground.   place.py E N [years]

    from place import attributes, flight_days, ground_slope
"""
import json, math, sys, time
import numpy as np, requests
W = requests.Session(); W.headers["User-Agent"] = "finder/1.0"; API = "https://api3.geo.admin.ch/rest/services/"
def get(url, ok404=False, **params):
    for k in range(5):
        r = W.get(url, params=params, timeout=60)
        if r.status_code in (429, 500, 502, 503, 504): time.sleep(2 ** k); continue
        if ok404 and r.status_code in (400, 404): return None
        r.raise_for_status(); return r.json()
    raise SystemExit(f"{url}: answers {r.status_code}")
def layers(*words):
    """Names of all layers that contain one of the words."""
    return sorted(k for k in get(API + "all/MapServer/layersConfig", lang="en") if any(w in k for w in words))
def attributes(layer, E, N, year=None, tol_m=0):
    """Attribute tables of the features of a layer at a point."""
    d = 500.; p = dict(geometryType="esriGeometryPoint", geometry=f"{E},{N}", sr=2056, layers=f"all:{layer}", tolerance=int(tol_m), mapExtent=f"{E - d},{N - d},{E + d},{N + d}", imageDisplay="1000,1000,96", returnGeometry="false", geometryFormat="geojson", lang="en", limit=200)
    if year: p["timeInstant"] = year
    j = get(API + "all/MapServer/identify", ok404=True, **p)
    return None if j is None else [dict(id=r.get("id") or r.get("featureId"), **(r.get("properties") or r.get("attributes") or {})) for r in j.get("results", [])]
def height(E, N): j = get(API + "height", easting=round(E, 2), northing=round(N, 2), sr=2056); return float(j["height"])
def ground_slope(E, N, bearing, reach=6.0, step=2.0):
    """Slope in degrees along a direction (degrees clockwise from grid north), positive if the ground rises that way; from heights on a small cross of points; and its spread."""
    s, c = math.sin(math.radians(bearing)), math.cos(math.radians(bearing)); d = np.arange(-reach, reach + .1, step); z = np.array([height(E + t * s, N + t * c) for t in d]); a, b = np.polyfit(d, z, 1)
    local = np.degrees(np.arctan(np.diff(z) / step)); return math.degrees(math.atan(a)), float(local.std()), dict(zip(d.tolist(), z.round(2).tolist()))
if __name__ == "__main__":
    E, N = map(float, sys.argv[1:3]); print("height", height(E, N)); L = layers("swissimage", "lubis", "bildstreifen"); print("layers", L)
    for l in L:
        a = attributes(l, E, N)
        if a: print(l, len(a), *(json.dumps(x, ensure_ascii=False) for x in a[:12]), sep="\n   ")
