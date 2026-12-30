"""The raw colour and infrared lists inside the best zones: how likely is one entry the missing person?  chance = expected remains per km2 there (case map) x detection rate / entries per km2 there (measured false alarm rate).

    python -m case_search.rescore.raw_lists FOLDER     (FOLDER = search folder with score/colour/out and clust; only lists made from original photos, none with painted tests)
"""
import csv, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from ..flow.grids import ROOT
CASE = ROOT / "case_search"; H = Path(__file__).parent
COLOUR = ["km18", "kn22", "kn24", "kn25", "kn25rgb", "kn25sep19", "ns3_2022", "ns3_2023", "ns3_2024", "ns3_2024i", "ns3_2025", "ns3_2026", "gap_ns3_2022", "gap_ns3_2024", "gap_ns3_2024i", "gap_ns3_2025", "gap_ns3_2026"]


def lists(F):
    o = []
    for k in COLOUR:
        p = F / "score/colour/out" / f"{k}_colour.csv"
        if p.exists() and p.stat().st_size > 50: d = pd.read_csv(p); d["list"] = k; d["what"] = "colour"; o.append(d[["E", "N", "area", "length", "cls", "z", "flight", "list", "what"]])
    c = pd.concat(o); g = pd.read_csv(F / "clust/feat2.csv"); g = g.assign(what="infrared", cls="group", area=g.a_in, length=np.nan, z=g.qmax)[["E", "N", "area", "length", "cls", "z", "flight", "list", "what"]]; return pd.concat([c, g], ignore_index=True)


def main(F):
    d = lists(F); T = json.load(open(CASE / "maps/targets.json")); R = []; S = []
    for p in sorted((CASE / "maps/out").glob("T_*.json")):
        o = json.load(open(p)); m = np.load(ROOT / "work/case_search" / f"map_{o['case']}.npz"); x, y = m["x"], m["y"]; j = np.round((d.E - x[0]) / 50).astype(int); i = np.round((y[0] - d.N) / 50).astype(int); ok = (i >= 0) & (j >= 0) & (i < len(y)) & (j < len(x)); q = d[ok].copy(); i, j = i[ok].to_numpy(), j[ok].to_numpy(); q["in80"] = m["z80"][i, j]; q["density"] = m["now"][i, j] / .0025 * o["people"] * o["still_there_now"] * o["now"]["at_surface_and_findable"]; loss = o["loss_date"]; q["t"] = q.flight.astype(str).str.extract(r"(\d{4}-\d\d-\d\d)")[0]; q = q[(q.t.str[:4].astype(float) + q.t.str[5:7].astype(float) / 12) > loss]; km = float(m["z80"].sum() * .0025)
        for w, det in (("colour", .29 if o["kind"] == "torn" else .60), ("infrared", .29 if o["kind"] == "torn" else .60)):
            z = q[(q.what == w) & q.in80].copy(); n = len(z)
            if not n: S.append(dict(case=o["case"], what=w, zone80_km2=round(km, 2), entries=0)); continue
            fa = n / km; z["chance"] = z.density * det / (z.density * det + fa); S.append(dict(case=o["case"], what=w, zone80_km2=round(km, 2), entries=n, entries_per_km2=round(fa, 1), chance_best=round(float(z.chance.max()), 5), chance_middle=round(float(z.chance.median()), 5), chance_all_together=round(float(min(1, z.chance.sum())), 4))); z["case"] = o["case"]; R.append(z)
    r = pd.concat(R).sort_values("chance", ascending=False); r = r[["case", "what", "E", "N", "t", "area", "cls", "z", "list", "chance"]]; r.round(5).to_csv(H / "raw_entries_in_zones.csv", index=False); pd.DataFrame(S).to_csv(H / "raw_lists_summary.csv", index=False); print(pd.DataFrame(S).to_string()); print(r.head(40).to_string())


if __name__ == "__main__": main(Path(sys.argv[1]))
