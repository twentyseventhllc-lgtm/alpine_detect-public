"""Pass or fail on the held-out cases, by RULES.md.  python -m case_search.validation.summary   (written before the held-out cases were run)"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
V = Path(__file__).parent; C = json.load(open(V / "chosen_settings.json")); R = json.load(open(V / "results_heldout.json")); split = json.load(open(V / "split.json")); ORDER = ["B0", "B1", "B1m", "B2"]; AIR = {"GAU1946", "JFF1968"}; WEAK = {"P02", "P09"}
cp = lambda k, n: [round(float(beta.ppf(.05, k, n - k + 1)) if k else 0., 2), round(float(beta.ppf(.95, k + 1, n - k)) if k < n else 1., 2)]
def boot(x): r = np.random.default_rng(0); x = np.array(x); q = np.median(x[r.integers(0, len(x), (20000, len(x)))], 1); return [round(float(v), 3) for v in np.percentile(q, [5, 95])]
def table(R, skip=(), tau=C["tau"], wide=C["wide"]):
    T = {m: {r["case"]: r for r in R if r["method"] == m and r["case"] not in skip and (m == "B0" or (r["tau"], r["wide"]) == (tau, wide))} for m in ORDER}; O = {}
    for m, t in T.items():
        if not t: continue
        s = [r["share"] for r in t.values()]; n = len(s); k8 = sum(r["in80"] >= .5 for r in t.values()); k5 = sum(r["in50"] >= .5 for r in t.values()); o = dict(cases=n, median_share=round(float(np.median(s)), 3), median_90=boot(s), in80=k8, in80_share=round(k8 / n, 2), in80_90=cp(k8, n), in80_mean=round(float(np.mean([r["in80"] for r in t.values()])), 2), in50=k5, in50_90=cp(k5, n), size80=round(float(np.median([r["size80"] for r in t.values()])), 3), beats={})
        for q in ORDER[:ORDER.index(m)]:
            b = [c for c in t if c in T[q]]; w = sum(t[c]["share"] < T[q][c]["share"] for c in b)
            if b: o["beats"][q] = [w, len(b), cp(w, len(b))]
        if m != "B0": o["year_ok"] = [sum(.1 <= r["p_first_before"] <= .9 for r in t.values()), n]; o["first_before"] = {c: r["p_first_before"] for c, r in t.items()}
        o["pass"] = dict(median=o["median_share"] <= .10, better=all(w > n_ / 2 for w, n_, _ in o["beats"].values()), zone80=k8 / n >= .6); o["passed"] = m != "B0" and all(o["pass"].values()); O[m] = o
    return O, T
if __name__ == "__main__":
    out = {}
    for name, skip in (("all held-out", ()), ("without aircraft", AIR), ("without weak find places", WEAK), ("without both", AIR | WEAK)):
        O, T = table(R, skip); out[name] = O; print("\n==", name); [print(m, json.dumps(o)) for m, o in O.items()]
    O, T = table(R); print("\ncase", ORDER); [print(c, [None if c not in T[m] else (round(T[m][c]["share"], 3), round(T[m][c]["in50"], 2), round(T[m][c]["in80"], 2)) for m in ORDER], T["B0"][c]["area_km2"]) for c in T["B0"]]
    json.dump(out, open(V / "summary.json", "w"), indent=1)
