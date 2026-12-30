"""New chances for the 156 listed places.  Judged chance (old) -> calculated chance (new); both are kept.

For each place: odds from the picture alone (the old judged chance, taken as evidence of the picture, not of the place) x how many more remains than average the case maps put there on the day of the photo x fit of colours and dates; then all places are scaled so that they add up to the number of remains that can really be expected in the list (from the number of finds per year). Everything is written to rescore/places_rescored.csv.
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
from ..flow import lossmap, model, track
from ..flow.grids import DX, ROOT
CASE = ROOT / "case_search"; H = Path(__file__).parent


AGAIN, SPAN = .34, 3.3   # share of the ice looked at in two or more years, mean number of years between first and last look (measured, coverage/searched_squares.csv.gz)


def expected(seed=0, n=200000):
    """How many bodies can be expected among the listed places?  Finds per year (measured) -> remains lying open at a time -> share our photos covered -> share the detector shows -> share that survived our own review."""
    r = np.random.default_rng(seed); years = [int(x["found"][:4]) for x in csv.DictReader(open(ROOT / "swiss_glacier_search/missing_persons/found.csv"))]; since = [y for y in years if y >= 2012]; k = len(since); T = 2026.99 - 2012
    rate = r.gamma(k + .5, 1 / T, n); unknown = r.uniform(1., 2.5, n)      # finds that never reach the press or our list (judged)
    share_found = r.uniform(.3, .8, n)                                      # of the remains that come out, how many are ever found (judged)
    open_years = r.uniform(2, 10, n)                                        # years they stay visible (judged)
    lying = rate * unknown / share_found * open_years * (1 - share_found / 2)
    later = rate * unknown / share_found * AGAIN * SPAN                      # remains that came out between the first and the last look at the same ice
    cover = r.uniform(.6, .95, n)                                           # share of the melting ice searched at least once (measured areas, share judged)
    seen = r.uniform(.19, .45, n); kept = r.uniform(.3, .8, n)              # detection: 25 cm torn .19 to 10 cm half-covered .44 (measured with painted bodies); kept in our review (judged)
    x = (lying + later) * cover * seen * kept; q = lambda a: [round(float(v), 2) for v in np.percentile(a, [5, 50, 95])]
    return dict(finds_since_2012=k, finds_per_year=q(rate), lying_open_at_a_time=q(lying), expected_in_our_list=q(x), chance_that_the_list_holds_6_5_or_more=round(float((x >= 6.5).mean()), 3), mean=round(float(x.mean()), 2))


def place_factor(P, setup):
    """For each place: expected number of remains per km2 from the case maps on the photo day, and which case gives most."""
    lam = np.zeros((len(P), len(setup))); ids = [s["id"] for s in setup]
    from ..maps import predict
    from scipy.ndimage import gaussian_filter
    from ..maps import cones
    see, I0 = predict.SEEN, model.Ice; predict.SEEN = dict(torn=dict(c10=0., c25=0.), whole=dict(c10=0., c25=0.))      # a place on the list was seen by a search, so "our searches missed it" must not lower it
    try:
        for k, s in enumerate(setup):
            L = s.get("loss") or lossmap.load(CASE / "cases/loss" / f"{s['id']}.json"); ice = I0(L["area"]); near = [i for i, (e, n, t) in enumerate(P) if ice.x[0] <= e <= ice.x[-1] and ice.y[-1] <= n <= ice.y[0] and t > L["date"]]
            if not near: continue
            for add, share in (s["T"]["cone"]["extra"] if "cone" in s["T"] else [(None, 1.)]):
                model.Ice = I0 if add is None else cones.ice_with(s["T"]["cone"]["box"], add)
                o, M, _, C, W, ts = predict.run(s["id"], s["method"], s["keep"], s["wide"], n=s.get("n", 20000), find=s.get("find"), loss=L, extra_times=sorted({P[i][2] for i in near}))
                for i in near:
                    e, n, t = P[i]; c = C["at"][ts.index(t)]; up = c["state"] > 0; age = np.maximum(t - np.nan_to_num(C["first"], nan=t), 0); w = W * up * (np.exp(-age / s["keep"]) if s["keep"] else 1.); r = max(s["wide"], 75.); lam[i, k] += share * s["people"] * predict.there(s["T"], o) * float((w * np.exp(-((c["x"] - e) ** 2 + (c["y"] - n) ** 2) / 2 / r ** 2)).sum() / (2 * np.pi * r * r) * 1e6)
    finally: predict.SEEN, model.Ice = see, I0
    return lam, ids


ICE_KM2 = 1355.   # ice looked at at least once (measured, coverage/searched_squares.csv.gz)
VIVID = ("vivid", "red", "blue", "orange", "pink", "violet", "yellow", "turquoise")


def photo_time(d):
    """2025-09-06 -> 2025.68; only a year -> 1 September of that year (SWISSIMAGE over glaciers is taken in late summer; day not given in the list)."""
    return round(int(d[:4]) + (int(d[5:7]) - 1 + int(d[8:10]) / 31) / 12, 2) if len(d) >= 10 else int(d[:4]) + .67


def main():
    from ..maps import predict
    S = json.load(open(CASE / "validation/chosen.json")); T = json.load(open(CASE / "maps/targets.json")); T = {k: v for k, v in T.items() if k[0] == "T"}
    P = list(csv.DictReader(open(ROOT / "swiss_glacier_search/places/open_places.csv"))); pos = [(float(p["E"]), float(p["N"]), photo_time(p["photo_date"])) for p in P]; setup = []
    for cid, t in T.items():
        L = lossmap.load(CASE / "maps" / t["loss"] if "loss" in t else CASE / "cases/loss" / f"{cid}.json"); f = t.get("find"); f = {q: predict.finds()[f][q] for q in ("date", "E", "N", "sigma")} if isinstance(f, str) else f; f = dict(f, model=t["model"]) if f else None
        setup.append(dict(id=cid, method=S["method"], keep=S["keep"], wide=S["wide"], people=t["people"], find=f, loss=L, T=t, n=40000 if f else 20000))
    lam, ids = place_factor(pos, setup); E = expected(); named = sum(json.load(open(CASE / "maps/out" / f"{c}.json"))["people"] * json.load(open(CASE / "maps/out" / f"{c}.json"))["still_there_now"] * json.load(open(CASE / "maps/out" / f"{c}.json"))["now"]["at_surface"] for c in T); base = (E["lying_open_at_a_time"][1] - named) / ICE_KM2; rows = []
    fit = np.ones_like(lam)
    for i, p in enumerate(P):
        text = p["description"].lower()
        for k, c in enumerate(ids):
            if c in ("T_ALE1926", "T_WEI1958", "T_MOR1963") and re.search(r"\b(" + "|".join(VIVID) + r")\b", text): fit[i, k] = .3      # clothes before 1965 were mostly wool, cotton and leather; vivid plastics point to later years (judged)
    rel = 1 + (lam * fit).sum(1) / base; old = np.array([float(p["chance_human_remains"]) for p in P]); odds = old / (1 - old) * rel; solved = np.array([p["status"] != "open" for p in P]); goal = E["mean"] - 1      # one of them, Trift, is solved and not among the open places
    lo, hi = 1e-6, 1e3
    for _ in range(100):
        c = np.sqrt(lo * hi); q = c * odds / (1 + c * odds); lo, hi = (c, hi) if q[~solved].sum() < goal else (lo, c)
    new = c * odds / (1 + c * odds)
    for i, p in enumerate(P):
        k = int((lam[i] * fit[i]).argmax()); rows.append(dict(nr=p["nr"], place=p["place"], E=p["E"], N=p["N"], photo_date=p["photo_date"], status=p["status"], chance_old_judged=old[i], chance_new_calculated=round(float(new[i]), 4) if not solved[i] else "", rank_old=i + 1, best_case=ids[k] if lam[i, k] * fit[i, k] > .1 * base else "none", remains_per_km2_from_cases=round(float(lam[i].sum()), 4), place_factor=round(float(rel[i]), 2), colour_fit=float(fit[i, k]) if lam[i, k] > 0 else 1.))
    o = sorted([r for r in rows if r["chance_new_calculated"] != ""], key=lambda r: -r["chance_new_calculated"])
    for n, r in enumerate(o): r["rank_new"] = n + 1
    for r in rows: r.setdefault("rank_new", "")
    w = csv.DictWriter(open(H / "places_rescored.csv", "w", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows); info = dict(expected=E, scale=float(c), background_per_km2=base, named_people_lying_open=named, sum_old_open=float(old[~solved].sum()), sum_new_open=float(new[~solved].sum())); json.dump(info, open(H / "rescore.json", "w"), indent=1); print(json.dumps(info))
    for r in o[:30]: print(r["rank_new"], r["rank_old"], r["place"], r["chance_old_judged"], r["chance_new_calculated"], r["best_case"], r["place_factor"], r["E"], r["N"], r["photo_date"])


if __name__ == "__main__": main()
