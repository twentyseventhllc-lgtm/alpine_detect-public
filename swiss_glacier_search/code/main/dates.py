import sys, json, re
sys.path.insert(0, "/data/glacier_work/search")
import place
P = {"breithorn_zermatt": (2624977.5, 1088873.1), "breithorn_loetschental": (2635231, 1140900), "breithorn_simplon_homattu": (2649517.7, 1121140.2), "breithorn_simplon_alpjer": (2650676.2, 1121299.2), "breithorn_lauterbrunnen": (2633531.7, 1149230.7),
     "trift": (2671760.5, 1167817.0), "unteraar": (2659083.2, 1157594.7), "gries": (2668345.7, 1143151.1), "plaine_morte": (2605747.2, 1136876.6)}
for k, (E, N) in P.items():
    print("==", k, E, N)
    for l in ("ch.swisstopo.images-swissimage-dop10.metadata", "ch.swisstopo.swissimage-product.metadata"):
        a = place.attributes(l, E, N)
        print("  ", l, None if a is None else len(a))
        for x in (a or []): print("      ", json.dumps(x, ensure_ascii=False)[:420])
