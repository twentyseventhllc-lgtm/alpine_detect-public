"""Runs run_scans.py against the local stand-in server: two flights with three painted objects (a yellow bag, a red strip that stays, a red scrap that moves)."""
import os, sys, shutil, subprocess, json, math
S = "/data/glacier_work"; sys.dont_write_bytecode = True; sys.path[:0] = [S + "/tools", S + "/tools/finder/tests"]
import pandas as pd, fake_server as F, test_cli as C
from finder import source
F.build_all(); C.build(); sv = F.Server().start(); W = S + "/search/try"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W + "/out")
json.dump({"test": {"wkt": "POLYGON((2630250 1091300, 2630750 1091300, 2630750 1091750, 2630250 1091750, 2630250 1091300))"}}, open(W + "/sites.json", "w"))
env = {**os.environ, "HTTPS_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1", "FINDER_CACHE": W + "/cache", "FINDER_SITES": W + "/sites.json", "SEARCH_OUT": W + "/out",
       "FINDER_COG": sv.url + "/" + F.PATHT.replace("{y}", "{year}"), "FINDER_STAC": sv.url + "/api/stac/dop10_{year}_{e}-{n}", "FINDER_WMS": sv.url + "/?" + source.WMS_URL.split("?", 1)[1]}
for k in range(2):      # the second time everything comes from the saved tables
    r = subprocess.run([sys.executable, S + "/search/run_scans.py", "test:2021,2022,2019:red,yellow"], env=env, capture_output=True, text=True); print("exit", r.returncode); print(r.stdout); print(r.stderr[-1500:])
for f in sorted(os.listdir(W + "/out")): print(f, os.path.getsize(W + "/out/" + f))
j = pd.read_csv(W + "/out/test_same_place.csv"); print(j.head(6).to_string())
for k, (E1, N1, E2, N2, s) in C.THINGS.items():
    for y, E, N in ((2021, E1, N1), (2022, E2, N2)):
        d = pd.read_csv(f"{W}/out/test_{y}_{s['name']}.csv"); q = d[(d.E - E) ** 2 + (d.N - N) ** 2 < 1]; print(k, y, "rank", q["rank"].min() if len(q) else "not in the list", "of", len(d))
