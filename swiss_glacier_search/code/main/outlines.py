"""Official outlines (2016) of the glaciers of interest from the map service, and whether the search areas (1973 outlines + 200 m) cover them."""
import sys, json
S = "/data/glacier_work"; sys.path.insert(0, S + "/search")
import place, shapely
from shapely.geometry import shape
from shapely.ops import unary_union
L = "ch.swisstopo.geologie-gletscherausdehnung"
sites = json.load(open(S + "/search/sites_all.json")); out = {}
def inside(b):
    j = place.get(place.API + "all/MapServer/identify", geometryType="esriGeometryEnvelope", geometry=",".join(map(str, b)), sr=2056, layers=f"all:{L}", tolerance=0, mapExtent=",".join(map(str, b)), imageDisplay="1000,1000,96", returnGeometry="true", geometryFormat="geojson", lang="en", limit=200)
    return [(r["properties"], shape(r["geometry"])) for r in j["results"]]
for k, a in sites.items():
    area = shapely.from_wkt(a["wkt"]).buffer(200); print("==", k, f"{area.area / 1e6:.1f} km2 with the margin"); seen = {}
    for p, g in inside(a["bounds"]):
        key = (p.get("sgi_id"), round(g.area)); seen.setdefault(key, (p, g))
    for (sgi, ar), (p, g) in sorted(seen.items(), key=lambda v: -v[0][1]):
        c = g.intersection(area).area / g.area if g.area else 0
        if ar > 20000: print(f"   {sgi} {p.get('name')} {p.get('year', '')} {ar / 1e6:.2f} km2, covered {100 * c:.0f} %")
        out.setdefault(k, []).append(dict(sgi=sgi, name=p.get("name"), area=ar, covered=c, wkt=g.wkt))
json.dump(out, open(S + "/search/out/outlines2016.json", "w"))
