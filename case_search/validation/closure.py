"""Check of the scoring program with invented finds (no real find is used): a body of the simulation itself is taken as "the find"; the 80 % zone must then hold it in about 80 % of the cases and the 50 % zone in about 50 %."""
import sys, json
import numpy as np
from . import score
from ..flow import lossmap, track

if __name__ == "__main__":
    out = {}
    for cid in sys.argv[1:]:
        L = lossmap.load(score.V / "loss" / f"{cid}.json"); s = score.ice(L["area"]); T = 2015.6; P = lossmap.sample(s, L, 12000, seed=1); c = track.cloud(s, P[:, 0], P[:, 1], L["date"], P[:, 2], [T], "B1m", seed=2); Q = lossmap.sample(s, L, 3000, seed=11); t = track.cloud(s, Q[:, 0], Q[:, 1], L["date"], Q[:, 2], [T], "B1m", seed=12); o = t["at"][0]; up = np.flatnonzero(o["state"] > 0); up = np.random.default_rng(0).choice(up, 60); D, ids = score.domain(s, P, [(c["at"][0]["x"], c["at"][0]["y"], (c["at"][0]["state"] > 0) * 1.)]); d = score.cloudmap(s, c, 0, np.inf, 0); X, Y = np.meshgrid(s.x, s.y); r = [score.rank(d, D, np.exp(-((X - o["x"][k]) ** 2 + (Y - o["y"][k]) ** 2) / 2 / 40 ** 2) * score.binary_dilation(D, iterations=4)) for k in up]
        out[cid] = dict(median_share=round(float(np.median([a for a, _, _ in r])), 3), in50=round(float(np.mean([b[.5] for _, b, _ in r])), 2), in80=round(float(np.mean([b[.8] for _, b, _ in r])), 2)); print(cid, out[cid], flush=True)
    json.dump(out, open(score.V / "closure.json", "w"), indent=1)
