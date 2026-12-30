"""Blind test of the method: loss map + day of the find  ->  map of where remains lie at the surface that day  ->  how much ice must be searched before the real find is reached.

    python -m case_search.validation.score tuning|heldout [B0 B1 B1m B2]
Rules: validation/RULES.md (fixed before the first run). Loss maps: validation/loss/*.json (drawn without the find places). Finds: private/find_points.json (drawn without the loss facts).
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation
from ..flow import lossmap, model, track
from ..flow.grids import DX, OUT, ROOT

V = ROOT / "case_search" / "validation"; N = 24000; TAU = (np.inf, 10., 3.); WIDE = (0, 250, 500, 1000)
_ice = {}


def ice(a):
    if a not in _ice: _ice[a] = model.Ice(a)
    return _ice[a]


def domain(s, L, clouds):
    """Ice of 1973 (plus 100 m) of every glacier that holds at least 2 % of the loss map or of any method's positions on the day of the find."""
    ids = set()
    for x, y, w in [(L[:, 0], L[:, 1], np.ones(len(L)))] + clouds:
        i, j = np.round((s.y[0] - y) / DX).astype(int).clip(0, s.m73.shape[0] - 1), np.round((x - s.x[0]) / DX).astype(int).clip(0, s.m73.shape[1] - 1); c = np.bincount(s.lab73[i, j], w, len(s.ids) + 1) / max(w.sum(), 1e-9); ids |= {k for k in range(1, len(c)) if c[k] >= .02}
    return binary_dilation(np.isin(s.lab73, sorted(ids)), iterations=2) & (s.m73 | binary_dilation(s.m73, iterations=2)), [str(s.ids[k - 1]) for k in sorted(ids)]


def melt(s, T, D):
    z = s.surf(T); b = np.mean([s.bal(y, z) for y in range(int(T) - 10, int(T) + 1)], 0); return D & ((b < 0) | ~(s.thick(T) > 5))


def cloudmap(s, c, k, tau, wide):
    """Density of what lies at the surface at time k; tau = years after which exposed remains are scattered and no longer found as one place."""
    o = c["at"][k]; up = o["state"] > 0; age = np.maximum(o["t"] - np.nan_to_num(c["first"], nan=o["t"]), 0); w = np.where(up, np.exp(-age / tau) if np.isfinite(tau) else 1., 0.); d = track.density(s, o["x"][up], o["y"][up], w[up], 1.5) if up.any() else np.zeros(s.m73.shape)
    return gaussian_filter(d, wide / DX) if wide else d


def rank(d, D, F):
    """Share of the area D with a higher density than at the find, averaged over the error F of the find place; ties count half. Also the chance that the 50 % and 80 % zones hold the find."""
    v = np.where(D, d, -1.); a = np.sort(v[D]); f = np.where(D, F, 0); f = f / f.sum(); w = f > 0; x = v[w]; lo, hi = np.searchsorted(a, x, "left"), np.searchsorted(a, x, "right"); s = 1 - (lo + hi) / 2 / len(a); dd = np.where(D, d, 0); z = {p: track.zone(dd / dd.sum(), p) & D for p in (.5, .8)} if dd.sum() > 0 else {p: D for p in (.5, .8)}
    return float((s * f[w]).sum()), {p: float((q * f).sum()) for p, q in z.items()}, {p: float(q.sum() / D.sum()) for p, q in z.items()}


def one(cid, methods, reals=300):
    L = lossmap.load(V / "loss" / f"{cid}.json"); f = json.load(open(ROOT / "case_search/private/find_points.json"))[json.load(open(V / "split.json"))["find_id"].get(cid, cid)]; s = ice(L["area"]); P = lossmap.sample(s, L, N, seed=1); T = f["date"]; C = {}
    for m in methods:
        if m == "B0" or (m == "B2" and not (OUT / f"evolue_{L['area']}.npz").exists()): continue
        C[m] = track.cloud(s, P[:, 0], P[:, 1], L["date"], P[:, 2], [T], m, reals=reals, seed=2)
    D, ids = domain(s, P, [(c["at"][0]["x"], c["at"][0]["y"], (c["at"][0]["state"] > 0).astype(float)) for c in C.values()]); X, Y = np.meshgrid(s.x, s.y); F = np.exp(-((X - f["E"]) ** 2 + (Y - f["N"]) ** 2) / 2 / max(f["sigma"], 40) ** 2) * binary_dilation(D, iterations=4)
    hit = (F * D).sum() / max(F.sum(), 1e-9); base = dict(case=cid, date=T, glaciers=ids, area_km2=round(float(D.sum() * .0025), 1), find_in_domain=round(float(hit), 2)); R = []
    if hit < .02: print(cid, "find place outside the glaciers of the loss map"); D = D | (F > .1)
    d0 = np.where(melt(s, T, D), 1., 0.); r, z, a = rank(d0, D, F); R.append(dict(base, method="B0", tau=None, wide=None, share=r, in50=z[.5], in80=z[.8], size50=a[.5], size80=a[.8]))
    for m, c in C.items():
        up = c["at"][0]["state"] > 0; first = c["first"]; q = dict(p_surface=round(float(up.mean()), 3), p_first_before=round(float((first <= T).mean()), 3), first_10_50_90=[round(float(v), 1) if v < 2028 else None for v in np.percentile(np.nan_to_num(first, nan=2099), [10, 50, 90])]); o = c["at"][0]; n = (np.hypot(o["x"] - f["E"], o["y"] - f["N"]) < 500 + f["sigma"]) & up; q["first_near_find"] = [round(float(v), 1) for v in np.percentile(first[n], [10, 50, 90])] if n.sum() > 20 else None
        for tau in TAU:
            for wd in WIDE: r, z, a = rank(cloudmap(s, c, 0, tau, wd), D, F); R.append(dict(base, method=m, tau=None if np.isinf(tau) else tau, wide=wd, share=r, in50=z[.5], in80=z[.8], size50=a[.5], size80=a[.8], **q))
    return R


if __name__ == "__main__":
    split = json.load(open(V / "split.json")); ids = split[sys.argv[1]]; ms = sys.argv[2:] or ["B0", "B1", "B1m", "B2"]; out = V / f"results_{sys.argv[1]}.json"; R = []
    for c in ids: t = time.time(); r = one(c, ms); R += r; print(c, f"{time.time() - t:.0f} s", {q["method"]: round(q["share"], 3) for q in r if q["tau"] is None and not q["wide"]}, flush=True)
    json.dump(R, open(out, "w"), indent=0)
