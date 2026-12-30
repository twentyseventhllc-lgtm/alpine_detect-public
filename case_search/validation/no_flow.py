"""Added AFTER the test, on the advice of the independent reviewer: two baselines without any ice flow, scored like the methods.  They do not change the result of the test; they show what the ice model really adds.
  D   distance from the middle of the loss map (nearer = more likely)
  L   the loss map itself, widened by 1000 m
python -m case_search.validation.no_flow"""
import json
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from ..flow import lossmap, track
from ..flow.grids import DX, ROOT
from .score import N, V, cloudmap, domain, ice, rank
F = json.load(open(ROOT / "case_search/private/find_points.json")); sp = json.load(open(V / "split.json")); O = {}
for cid in sp["heldout"] + sp["tuning"]:
    L = lossmap.load(V / "loss" / f"{cid}.json"); f = F[sp["find_id"].get(cid, cid)]; s = ice(L["area"]); P = lossmap.sample(s, L, N, seed=1); c = track.cloud(s, P[:, 0], P[:, 1], L["date"], P[:, 2], [f["date"]], "B1", reals=300, seed=2); D, _ = domain(s, P, [(c["at"][0]["x"], c["at"][0]["y"], (c["at"][0]["state"] > 0).astype(float))]); X, Y = np.meshgrid(s.x, s.y); E = np.exp(-((X - f["E"]) ** 2 + (Y - f["N"]) ** 2) / 2 / max(f["sigma"], 40) ** 2) * binary_dilation(D, iterations=4)
    if (E * D).sum() / E.sum() < .02: D = D | (E > .1)
    mid = np.mean(P[:, :2], 0); d = 1 / (100 + np.hypot(X - mid[0], Y - mid[1])); l = gaussian_filter(track.density(s, P[:, 0], P[:, 1], np.ones(len(P)), 1.5), 1000 / DX); q = c["at"][0]["state"] > 0; go = float(np.median(np.hypot(c["at"][0]["x"][q] - P[q, 0], c["at"][0]["y"][q] - P[q, 1])))
    O[cid] = dict(set="held out" if cid in sp["heldout"] else "tuning", B1=round(rank(cloudmap(s, c, 0, np.inf, 1000), D, E)[0], 3), distance=round(rank(d, D, E)[0], 3), loss_map=round(rank(l, D, E)[0], 3), middle_travel_m=round(go)); print(cid, O[cid], flush=True)
h = [q for q in O.values() if q["set"] == "held out"]; S = {k: dict(median=round(float(np.median([q[k] for q in h])), 3), B1_better=[sum(q["B1"] < q[k] for q in h), len(h)]) for k in ("distance", "loss_map", "B1")}; print(S); json.dump(dict(cases=O, held_out=S), open(V / "no_flow.json", "w"), indent=1)
