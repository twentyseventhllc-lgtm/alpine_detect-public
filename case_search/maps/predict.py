"""Where is the missing person now, and where in summer 2027?  Loss map -> ice model -> what the past searches would have shown -> zones and chances.

    python -m case_search.maps.predict T_BRE2001 ...      (settings from validation/chosen.json)
For partly solved cases the companion is simulated together with the person already found: same ice, same model errors, lost close together; only the runs that bring the first person to the find place on the find day count.
"""
import json, sys
from functools import lru_cache
import numpy as np, pandas as pd
from ..flow import lossmap, model, track
from ..flow.grids import DX, OUT, ROOT

CASE = ROOT / "case_search"; NOW, NEXT = 2026.70, 2027.65
# chance that a search would have shown remains lying in the open. 10 cm colour: measured with painted bodies ("torn" for old cases, whole for recent ones). The rest is judged from it: 25 cm = 10 cm x .40/.60; infrared has never been tested with painted bodies, taken as equal to colour.
SEEN = dict(torn=dict(c10=.29, c25=.19), whole=dict(c10=.60, c25=.40)); REPEAT = .5   # a second search adds only half as much as a first one (same detector, same stones and snow; judged)
FRESH = 5.   # years: bodies found together or still in the ice had come out not long before (judged)
BY_CHANCE = .08   # chance per year that remains lying in the open are found by somebody else (judged; 1.4 finds a year are measured, about 18 bodies lying open are estimated). Still missing after years in the open is evidence against that place.
SEARCHES = {"c25_2020": (2020.7, "c25")}


RECENT = (2007, 2026)   # summers whose mean melt stands for 2027


class Ice(model.Ice):
    """The locked ice model fills years without a measurement with the mean of 1915-2026.  That is far too cold for 2027 (Aletsch at 2,800 m: 1.4 m of melt instead of 2.7 m; found by an independent reviewer).  Past finds do not touch this; the maps for 2027 do."""
    def __init__(s, area, seed=None):
        super().__init__(area, seed); k = s.years > RECENT[1]; s.P = s.P.copy(); s.P[k] = s.P[(s.years >= RECENT[0]) & (s.years <= RECENT[1])].mean(0)


model.Ice = Ice      # used by run(), cones.py and other_model.py


def when(k):
    if k in SEARCHES: return SEARCHES[k]
    if k[:6] == "std25:": y = [int(q) for q in k[6:].replace("+", " ").split() if q.isdigit()]; return (y[0] if y else 2023) + .67, "c25"      # countrywide photo, year of the photo from the coverage list
    y = [int(p[:4]) for p in k.split("_")[1:] if p[:4].isdigit()]; return y[0] + .65, "c10"


@lru_cache(1)
def searched():
    d = pd.read_csv(ROOT / "swiss_glacier_search/coverage/searched_squares.csv.gz"); z = d.search == "std25"; d.loc[z, "search"] = "std25:" + d.photo[z].astype(str); return d.groupby(["search", "E_west", "N_south"]).km2_searched.sum().reset_index()


def looks(ice):
    """{(time, kind): share of each 50 m cell searched}; searches of the same summer and kind are joined."""
    d = searched(); d = d[(d.E_west >= ice.x[0] - 200) & (d.E_west < ice.x[-1] + 50) & (d.N_south >= ice.y[-1] - 200) & (d.N_south < ice.y[0] + 50)]; o = {}
    for (s, e, n), a in zip(d[["search", "E_west", "N_south"]].itertuples(index=False), d.km2_searched):
        c = o.setdefault(when(s), np.zeros(ice.m73.shape)); j = int(round((e + 25 - ice.x[0]) / DX)); i = int(round((ice.y[0] - (n + 25)) / DX)); w = np.s_[max(i - 3, 0):max(i + 1, 0), max(j, 0):max(j + 4, 0)]; c[w] = np.maximum(c[w], min(a / .04, 1))
    ice_share = np.ones(1); return o


def zones(d, ps=(.5, .8), f=1.): return {p: track.zone(d, min(p * f, .97)) for p in ps}


def missed(ice, C, L, times, kind, keep):
    """Per body: chance that all past searches missed it (only looks at days when it lay at the surface)."""
    m = np.ones(len(C["first"])); k0 = 0; seen = np.zeros(len(m)); n = np.zeros(len(m))
    for (t, k), c in sorted(L.items()):
        o = C["at"][times.index(t)]; i, j = np.round((ice.y[0] - o["y"]) / DX).astype(int).clip(0, c.shape[0] - 1), np.round((o["x"] - ice.x[0]) / DX).astype(int).clip(0, c.shape[1] - 1); age = np.maximum(t - np.nan_to_num(C["first"], nan=t), 0); vis = (o["state"] > 0) * (np.exp(-age / keep) if keep else 1.); p = SEEN[kind][k] * c[i, j] * vis * REPEAT ** np.minimum(n, 3); m *= 1 - p; n += c[i, j] * vis
    return m, n


def off(o, find):
    """Squared distance to the find place; if only the distance from the last sighting is known: squared difference to that distance."""
    if "distance" in find: return (np.hypot(o["x"] - find["from"][0], o["y"] - find["from"][1]) - find["distance"]) ** 2
    return (o["x"] - find["E"]) ** 2 + (o["y"] - find["N"]) ** 2


def run(cid, method, keep, wide, n=30000, find=None, near=((.6, 25.), (.3, 120.), (.1, None)), seed=5, loss=None, extra_times=(), wide_near=250):
    f = CASE / "cases/loss" / f"{cid}.json"; Q = loss or lossmap.load(f); ice = model.Ice(Q["area"]); P = lossmap.sample(ice, Q, n, seed=seed); rng = np.random.default_rng(seed); L = looks(ice); old = NOW - Q["date"] > 15; kind = "torn" if old else "whole"; ts = sorted({t for t, _ in L if t > Q["date"] + .1} | {NOW, NEXT} | set(extra_times)); L = {k: v for k, v in L.items() if k[0] in ts}; info = {}
    X, Y, D = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy()
    if find:
        # first pass: from where could the person have come?  second pass: many loss places from that part of the loss map only (exact, only faster)
        A = track.cloud(ice, X, Y, Q["date"], D, [find["date"]], method, seed=seed + 1); a0 = A["at"][0]; v = np.exp(-off(a0, find) / 2 / (find["sigma"] ** 2 + (2 * find["model"]) ** 2)) * (a0["state"] > 0); c0 = np.average(P[:, :2], axis=0, weights=v); s0 = np.sqrt(np.average((P[:, :2] - c0) ** 2, axis=0, weights=v)) + 100
        B = lossmap.sample(ice, Q, 40 * n, seed=seed + 7); near_ = (np.abs(B[:, :2] - c0) < 3.5 * s0).all(1); info["part_of_the_loss_map_that_can_lead_there"] = float(near_.mean()); B = B[near_]; B = B[rng.permutation(len(B))[:n]]; P = B; X, Y, D = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy()
        A = track.cloud(ice, X, Y, Q["date"], D, [find["date"]], method, seed=seed + 1); o = A["at"][0]; s = np.hypot(find["sigma"], find["model"]); r2 = off(o, find); age = find["date"] - np.nan_to_num(A["first"], nan=9e9); w = np.exp(-r2 / 2 / s ** 2) * (o["state"] > 0) * np.exp(-np.maximum(age, 0) / FRESH); info["runs_that_fit_the_find"] = float((w > .1).mean()); info["loss_place"] = [float(np.average(X, weights=w)), float(np.average(Y, weights=w))]; info["loss_spread"] = [float(np.sqrt(np.average((X - np.average(X, weights=w)) ** 2, weights=w))), float(np.sqrt(np.average((Y - np.average(Y, weights=w)) ** 2, weights=w)))]
        u = rng.choice(len(near), len(P), p=[a for a, _ in near]); far = np.array([sd is None for _, sd in near])[u]; q = rng.permutation(len(P))
        for k, (_, sd) in enumerate(near):
            z = u == k
            if sd is None: X[z], Y[z], D[z] = P[q[z], 0], P[q[z], 1], P[q[z], 2]
            else: X[z] += rng.normal(0, sd, z.sum()); Y[z] += rng.normal(0, sd, z.sum()); D[z] = np.clip(D[z] + rng.normal(0, 5 if k else 2, z.sum()), 0, None)
    if not find: w = np.ones(len(P))
    C = track.cloud(ice, X, Y, Q["date"], D, ts, method, seed=seed + 1); m, n_looks = missed(ice, C, L, ts, kind, keep); own = float((w * m).sum() / w.sum()); m = m * np.exp(-BY_CHANCE * np.maximum(NOW - np.nan_to_num(C["first"], nan=9e9), 0)); W = w * m; W0 = w / w.sum(); share = W.sum() / w.sum(); W = W / W.sum(); out = dict(case=cid, area=Q["area"], method=method, bodies=len(P), effective=float(1 / (W ** 2).sum()), not_seen_by_our_searches=own, not_seen_so_far=float(share), kind=kind, **info); M = {}
    from scipy.ndimage import binary_dilation, gaussian_filter
    near_ice = binary_dilation(ice.m73, iterations=2)
    for name, t in (("now", NOW), ("2027", NEXT)):
        o = C["at"][ts.index(t)]; up = o["state"] > 0; age = np.maximum(t - np.nan_to_num(C["first"], nan=t), 0); v = up * (np.exp(-age / keep) if keep else 1.); d = 0
        for part, sd in ((far, wide), (~far, wide_near)) if find else ((up | True, wide),):
            q = up & part
            if q.any(): e = track.density(ice, o["x"][q], o["y"][q], (W * v)[q], 1.5); e = e / max(e.sum(), 1e-12) * float((W * v)[q].sum()); d = d + (gaussian_filter(e, sd / DX) if sd else e)
        d = d * near_ice; d = d / max(d.sum(), 1e-12); z = zones(d); M[name] = d
        out[name] = dict(at_surface=float((W * up).sum()), repeat_factor=float((W * v * REPEAT ** np.minimum(n_looks, 3)).sum() / max((W * v).sum(), 1e-12)),      # share of its usual chance that one more photo search has, because earlier ones already looked at the same remains
                          at_surface_and_findable=float((W * v).sum()), on_ice=float((W * (o["state"] == 1)).sum()), beside_ice=float((W * (o["state"] == 2)).sum()), zone50_km2=float(z[.5].sum() * .0025), zone80_km2=float(z[.8].sum() * .0025), peak=[float(ice.x[np.unravel_index(d.argmax(), d.shape)[1]]), float(ice.y[np.unravel_index(d.argmax(), d.shape)[0]])], centre=[float((d.sum(0) * ice.x).sum()), float((d.sum(1) * ice.y).sum())], middle_depth_if_in_ice=None)
    f1 = C["first"]; new = (f1 > NOW) & (f1 <= NEXT + .3); out["comes_out_between_now_and_2027"] = float(W[new].sum()); q = np.argsort(np.nan_to_num(f1, nan=9999)); c = np.cumsum(W[q]); out["first_day_10_50_90"] = [None if np.isnan(f1[q[np.searchsorted(c, a)]]) else round(float(f1[q[np.searchsorted(c, a)]]), 1) for a in (.1, .5, .9)]
    return out, M, ice, C, W, ts


def there(T, o):
    """Chance that the person is still there to be found, after all searches and years without a find (Bayes): prior x L / (prior x L + 1 - prior)."""
    p = T["still"] * T["swiss"]; L = o["not_seen_so_far"]; return p * L / (p * L + 1 - p)


def finds(): return json.load(open(CASE / "private/find_points.json"))


def target(cid, method, keep, wide, n=30000, **k):
    T = json.load(open(CASE / "maps/targets.json"))[cid]; L = lossmap.load(CASE / "maps" / T["loss"] if "loss" in T else CASE / "cases/loss" / f"{cid}.json"); f = T.get("find")
    if isinstance(f, str): f = {q: finds()[f][q] for q in ("date", "E", "N", "sigma")}
    if f: f = dict(f, model=T["model"]); k["near"] = tuple((a, b) for a, b in T["near"]); n = max(n, T.get("n", 60000))
    return T, L, f, run(cid, method, keep, wide, n=n, find=f, loss=L, **k)


if __name__ == "__main__":
    from . import draw
    S = json.load(open(CASE / "validation/chosen.json")); T0 = json.load(open(CASE / "maps/targets.json")); A = {}
    for cid in [c for c in sys.argv[1:]] or [c for c in T0 if c[0] == "T"]:
        if "cone" in T0[cid]: print(cid, "-> use case_search.maps.cones"); continue
        T, L, f, (o, M, ice, C, W, ts) = target(cid, S["method"], S["keep"], S["wide"]); z = zones(M["2027"], f=1.) if not S.get("shares") else {p: track.zone(M["2027"], q) for p, q in ((.5, S["shares"]["50"]), (.8, S["shares"]["80"]))}; o.update(loss_date=L["date"], title=T["title"], people=T["people"], still=T["still"], swiss=T["swiss"]); live = there(T, o)
        for p, m in z.items(): o["2027"][f"zone{int(p * 100)}_km2"] = float(m.sum() * .0025); o["2027"][f"in_zone{int(p * 100)}"] = float(M["2027"][m].sum())
        up = o["2027"]["at_surface_and_findable"]; o["still_there_now"] = live; o["chance_lying_open_2027"] = live * up; d = SEEN[o["kind"]]["c10"]; real = S["real_share"]; o["chance_new_photo_search_of_80_zone_succeeds"] = live * up * real["80"] * d * o["2027"]["repeat_factor"]; o["chance_new_photo_search_of_50_zone_succeeds"] = live * up * real["50"] * d * o["2027"]["repeat_factor"]; json.dump(o, open(CASE / "maps/out" / f"{cid}.json", "w"), indent=1); np.savez_compressed(ROOT / "work/case_search" / f"map_{cid}.npz", now=M["now"].astype(np.float32), d2027=M["2027"].astype(np.float32), x=ice.x, y=ice.y, z50=z[.5], z80=z[.8])
        pts = [("find place", f["E"], f["N"])] if f and "E" in f else []; draw.picture(CASE / "maps/out" / f"{cid}.jpg", ice, M["2027"], z, f"{T['title']}: where to look in summer 2027", points=pts, lines=[] if f else [("start of the fall or route", h["line"]) for h in L["hypotheses"][:1]]); draw.export(CASE / "maps/out" / f"{cid}", [dict(name=f"{T['title']} {int(p * 100)} % zone", text=f"{o['2027'][f'zone{int(p * 100)}_km2']:.2f} km2", kind="zone", geom=draw.contours(ice, z[p]), color="ff5b18c2" if p == .5 else "ffbf5f1f") for p in (.8, .5)]); print(cid, json.dumps({k: o[k] for k in ("not_seen_so_far", "chance_lying_open_2027", "comes_out_between_now_and_2027", "first_day_10_50_90", "chance_new_photo_search_of_80_zone_succeeds")}), json.dumps(o["2027"]), flush=True)
