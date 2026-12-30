"""The Trift signature as a scored test: a small group of infrared-bright pieces of different colours, alone on debris-covered ice. Counts how many places of the infrared lists pass = false alarms per km2.
One real example cannot prove a detector: the limits below were written after looking at that one example, so "it finds the Trift place" is not a test. Only the false alarm side is measured.

    python -m case_search.rescore.trift_test FOLDER      (FOLDER = search/clust of the work folder: feat2.csv, groups2.pkl)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

RULES = [("pieces", "3 or more infrared-bright pieces within 2.6 m", lambda d: d.n_in >= 3), ("size", "together 0.2 to 3 m2", lambda d: d.a_in.between(.2, 3)), ("colours", "pieces of clearly different colour (red/green or blue/green differ by 20 % or more)", lambda d: np.maximum(d.lrmax_y - d.lrmin_y, d.lbmax_y - d.lbmin_y) >= .2), ("bright", "strongest piece at least 1.5 times the infrared of the ground", lambda d: d.qmax >= 1.5), ("alone", "no other such piece between 3.6 and 8 m", lambda d: d.n_out == 0), ("no_plants", "no plant-green infrared-bright patch", lambda d: d.green <= .02), ("no_snow", "not on snow", lambda d: d.snow <= .05)]
KM2 = {"25": 241.9, "24": 88.5, "26": 56.0}   # infrared searched, swiss_glacier_search/coverage/summary.csv

if __name__ == "__main__":
    f = Path(sys.argv[1]); d = pd.read_csv(f / "feat2.csv"); g = pd.read_pickle(f / "groups2.pkl"); km = sum(KM2.values()); ok = pd.DataFrame({k: r(d) for k, _, r in RULES}); d["points"] = ok.sum(1); real = d.k_ == 613; out = dict(infrared_km2=km, groups_in_the_lists=len(g), strongest_groups_measured=len(d), rules={k: t for k, t, _ in RULES}, passed_alone={k: int(ok[k].sum()) for k in ok}, points_of_the_real_place=int(d.points[real].iloc[0])); out["places_with_at_least"] = {str(n): dict(places=int((d.points >= n).sum()), per_km2=round(float((d.points >= n).sum() / km), 3)) for n in range(3, 8)}
    c = np.ones(len(d), bool); s = []
    for k, t, _ in RULES: c &= ok[k].to_numpy(); s.append((k, int(c.sum())))
    out["one_after_the_other"] = s; full = d[d.points == len(RULES)].sort_values("iso", ascending=False); full[["E", "N", "flight", "n_in", "a_in", "qmax", "iso", "col", "points"]].round(2).to_csv(Path(__file__).parent / "trift_like_places.csv", index=False); json.dump(out, open(Path(__file__).parent / "trift_test.json", "w"), indent=1); print(json.dumps(out, indent=1)); print(full[["E", "N", "flight", "n_in", "a_in", "qmax", "iso"]].round(2).head(40).to_string())
