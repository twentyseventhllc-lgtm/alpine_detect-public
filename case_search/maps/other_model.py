"""The same maps with the other flow model (B1m, speeds from the mass budget), as a check of how much the answer depends on the model.  python -m case_search.maps.other_model   -> adds other_model_* to maps/out/*.json"""
import json, sys
import numpy as np
from . import predict
from ..flow.grids import ROOT
O = predict.CASE / "maps/out"; S = json.load(open(predict.CASE / "validation/chosen.json"))
for p in sorted(O.glob("T_*.json")):
    if sys.argv[1:] and p.stem not in sys.argv[1:]: continue
    if "cone" in json.load(open(predict.CASE / "maps/targets.json"))[p.stem]: continue      # done in cones.py
    T, L, f, (o, M, ice, C, W, ts) = predict.target(p.stem, "B1m", S["keep"], S["wide"]); q = json.load(open(p)); m = np.load(ROOT / "work/case_search" / f"map_{p.stem}.npz"); q["other_model_open_2027"] = round(predict.there(T, o) * o["2027"]["at_surface_and_findable"], 3); q["other_model_share_inside_our_80_zone"] = round(float(M["2027"][m["z80"]].sum()), 2); q["other_model_peak"] = o["2027"]["peak"]; q["other_model_first_day_10_50_90"] = o["first_day_10_50_90"]; json.dump(q, open(p, "w"), indent=1); print(p.stem, round(q["chance_lying_open_2027"], 3), q["other_model_open_2027"], q["other_model_share_inside_our_80_zone"], q["other_model_peak"], flush=True)
