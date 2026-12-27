"""Which real flight does the map service show in each year, square by square? And how fine is it really?"""
import sys, json, collections, os
from concurrent.futures import ThreadPoolExecutor
S = "/data/glacier_work"; sys.path.insert(0, S + "/search")
import place
sites = json.load(open(S + "/search/sites_all.json")); f = S + "/search/out/flights_real.json"
sites["breithorn_lauterbrunnen"] = {"tiles": [(e, n) for e in (2632, 2633, 2634, 2635) for n in (1147, 1148, 1149, 1150)]}
def one(a):
    k, e, n = a; r = place.attributes("ch.swisstopo.swissimage-product.metadata", e * 1000 + 500, n * 1000 + 500) or []
    return k, f"{e}-{n}", {int(x["bgdi_flugjahr"]): (int(x["flightyear"]), x["gsd"], x["colormode"]) for x in r if int(x["bgdi_flugjahr"]) >= 1990 and x["kbnum"].replace("_", "-") in (f"{e}-{n}",) or int(x["bgdi_flugjahr"]) in range(1990, 2017)}
jobs = [(k, *t) for k, a in sites.items() for t in a["tiles"]]
if not os.path.exists(f):
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(one, jobs))
    json.dump(R, open(f, "w"))
R = json.load(open(f)); by = collections.defaultdict(lambda: collections.Counter()); shown = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for k, sq, y in R:
    for a, (fy, gsd, col) in y.items(): shown[k][int(a)][(fy, gsd, col)] += 1
for k in shown:
    print("==", k, len([1 for r in R if r[0] == k]), "squares")
    fl = collections.defaultdict(set)
    for a in sorted(shown[k]):
        for (fy, gsd, col), c in shown[k][a].items(): fl[(fy, gsd, col)].add(a)
    for (fy, gsd, col), ys in sorted(fl.items()):
        sq = {r[1] for r in R if r[0] == k and any(tuple(v) == (fy, gsd, col) for v in r[2].values())}
        print(f"   flight {fy} at {gsd:6s} {col}: {len(sq):3d} squares, shown under the years {min(ys)}-{max(ys)}")
