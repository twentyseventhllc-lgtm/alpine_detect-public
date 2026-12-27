"""Colour search over named areas and flights: tables, pictures of the best spots.   run_scans.py trift:2021,2024:yellow gries:2023:red ...

For every area and flight, in search/out/:
  <area>_<year>.pkl            everything the search found (not repeated if it exists)
  <area>_<year>_<colour>.csv   the best 400 spots
  <area>_<year>_<colour>_1.jpg, _2.jpg   pictures of the best 120
  <area>_<year>_<colour>_strong.jpg      strongly coloured spots whatever their rank: large sheets rank badly in the normal list
  <area>_same_place.csv, <area>_same_place_<colour>.jpg   what lies at the same place on several flights
"""
import os, sys, time, pickle, traceback
S = "/data/glacier_work"; OUT = os.environ.get("SEARCH_OUT", S + "/search/out"); os.environ.setdefault("FINDER_SITES", S + "/search/sites_all.json"); os.environ.setdefault("FINDER_LIMIT_GB", "25"); sys.dont_write_bytecode = True; sys.path.insert(0, S + "/tools")
from finder import scan, gallery, persistent, bytes_total
MARGIN = 200.                       # m around the 1973 outline: ledges, moraines and things that slid off
def numbered(g): g = g.reset_index(drop=True); g["rank"] = range(1, len(g) + 1); return g
if __name__ == "__main__":
    bad = 0
    for job in sys.argv[1:]:
        area, years, colours = job.split(":"); colours = tuple(colours.split(",")); T = {}
        for y in map(int, years.split(",")):
            f = f"{OUT}/{area}_{y}.pkl"; t0 = time.time()
            try:
                if os.path.exists(f): t = pickle.load(open(f, "rb"))
                else:
                    t = scan(y, area, colours=colours, workers=2, margin_m=MARGIN); pickle.dump(t, open(f + ".part", "wb")); os.replace(f + ".part", f)
                T[y] = t; a = t.attrs
                print(f"{area} {y}: {a['km2']:.1f} of {a['km2_wanted']:.1f} km2 with a photo ({len(a['missing'])} cells without, {len(a['partly'])} cut), {len(t)} spots, {time.time() - t0:.0f} s, {bytes_total() / 1e9:.2f} GB so far", flush=True)
                for c in colours:
                    g = numbered(t[t.colour == c]); g.head(400).to_csv(f"{OUT}/{area}_{y}_{c}.csv", index=False, float_format="%.3f")
                    for p in range(2):
                        if len(g) > 60 * p: gallery(g.iloc[60 * p:60 * p + 60], y, f"{OUT}/{area}_{y}_{c}_{p + 1}.jpg")
                    big = g[(g.contrast >= 25) | (g.chroma >= 40)]; new = big[big["rank"] > 120]
                    print(f"   {c}: {len(g)} spots, {len(big)} strongly coloured, {len(new)} of them beyond the first 120", flush=True)
                    if len(new): gallery(new.sort_values("contrast", ascending=False).head(60), y, f"{OUT}/{area}_{y}_{c}_strong.jpg", size_m=12)
            except Exception as e: bad += 1; print(f"FAILED {area} {y}: {type(e).__name__} {e}", flush=True); traceback.print_exc()
        if len(T) > 1:
            j = persistent(T); j.head(400).to_csv(f"{OUT}/{area}_same_place.csv", index=False, float_format="%.3f")
            for c in colours:
                g = numbered(j[j.colour == c]) if len(j) else j
                if len(g): gallery(g, max(T), f"{OUT}/{area}_same_place_{c}.jpg")
    sys.exit(1 if bad else 0)
