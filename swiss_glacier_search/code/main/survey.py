"""First questions to the official servers: which glacier carries which name, which flights exist where, and on which day they were flown."""
import json, sys, time, requests
from pathlib import Path
from pyproj import Transformer
S = Path("/data/glacier_work"); OUT = S / "search/out"
W = requests.Session(); W.headers["User-Agent"] = "finder/1.0"; TO84 = Transformer.from_crs(2056, 4326, always_xy=True)
def get(url, **params):
    for k in range(5):
        r = W.get(url, params=params, timeout=60)
        if r.status_code in (429, 500, 502, 503, 504): time.sleep(2 ** k); continue
        r.raise_for_status(); return r.json()
    raise SystemExit(f"{url}: answers {r.status_code}")
def names(*words):
    out = {}
    for w in words:
        out[w] = [{k: r["attrs"].get(k) for k in ("label", "y", "x", "detail", "origin")} for r in get("https://api3.geo.admin.ch/rest/services/api/SearchServer", searchText=w, type="locations", origins="gazetteer", sr=2056, limit=50)["results"]]
    return out
def flights(area):
    """{year: [squares]} with a 10 cm photo that touch the area, from the catalogue."""
    x0, y0, x1, y1 = area["bounds"]; c = [TO84.transform(x, y) for x in (x0, x1) for y in (y0, y1)]; want = {f"{e}-{n}" for e, n in area["tiles"]}; res = {}
    j = get("https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.swissimage-dop10/items", bbox=",".join(f"{v:.5f}" for v in (min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c))), limit=100)
    while True:
        for f in j["features"]:
            _, y, sq = f["id"].split("_")[:3]
            if sq in want: res.setdefault(int(y), set()).add(sq)
        nxt = next((l["href"] for l in j.get("links", []) if l.get("rel") == "next"), None)
        if not nxt: return {y: sorted(v) for y, v in sorted(res.items())}
        j = get(nxt)
if __name__ == "__main__":
    sites = json.loads((S / "sites.json").read_text()) | json.loads((S / "sites_breithorn.json").read_text()); (S / "search/sites_all.json").write_text(json.dumps(sites))
    n = names("Breithorngletscher", "Triftgletscher", "Unteraargletscher", "Griesgletscher", "Glacier de la Plaine Morte", "Homattugletscher", "Alpjergletscher"); (OUT / "names.json").write_text(json.dumps(n, indent=1, ensure_ascii=False))
    for w, r in n.items(): print(w, *[f"   {a['label']}  E {a['y']} N {a['x']}  {a['detail']}" for a in r], sep="\n")
    fl = {k: flights(a) for k, a in sites.items()}; (OUT / "flights.json").write_text(json.dumps(fl, indent=1))
    for k, f in fl.items(): print(f"{k:24s} {len(sites[k]['tiles']):3d} squares | " + "  ".join(f"{y}: {len(v)}" for y, v in f.items()))
    lay = get("https://api3.geo.admin.ch/rest/services/all/MapServer/layersConfig", lang="en"); print("photo layers:", [k for k in lay if "swissimage" in k])
