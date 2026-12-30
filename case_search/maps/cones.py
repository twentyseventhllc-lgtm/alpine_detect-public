"""Maps for basins fed by avalanches and stone fall (Rottal).  The ice model knows the snow that falls from the sky, not what slides down the walls.  So each case is run with three amounts of extra supply in the basin (targets.json, "cone"), and the runs are joined by Bayes: chance of the amount x chance that nobody was seen so far.
    python -m case_search.maps.cones T_ROT2013 ...      overwrites maps/out/<case>.*"""
import json, sys
import numpy as np
from ..flow import model, track
from . import draw, predict
from .predict import CASE, ROOT, SEEN
I0 = model.Ice


def ice_with(box, add):
    class I(I0):
        def __init__(s, area, seed=None):
            super().__init__(area, seed); Y, X = np.meshgrid(s.y, s.x, indexing="ij"); s.sh = s.sh + np.where((X > box[0]) & (X < box[2]) & (Y > box[1]) & (Y < box[3]), add, 0.)
    return I


def joined(cid, T, method, S, n=20000):
    R = []
    for add, p in T["cone"]["extra"]:
        model.Ice = ice_with(T["cone"]["box"], add); _, L, f, (o, M, ice, C, W, ts) = predict.target(cid, method, S["keep"], S["wide"], n=n); R.append((add, p, o, M, ice, L)); print(cid, method, add, "not seen %.2f" % o["not_seen_so_far"], "at surface 2027 %.3f" % o["2027"]["at_surface"], flush=True)
    model.Ice = I0; prior = T["still"] * T["swiss"]; w = np.array([p * o["not_seen_so_far"] for _, p, o, *_ in R]); not_seen = w.sum(); w = w / not_seen; out = dict(R[0][2]); out["not_seen_so_far"] = float(not_seen); out["not_seen_by_our_searches"] = float(sum(p * o["not_seen_by_our_searches"] for _, p, o, *_ in R)); M = {}
    for t in ("now", "2027"):
        up = np.array([o[t]["at_surface"] for _, _, o, *_ in R]); q = dict(R[0][2][t]); d = sum(a * u * m[t] for a, u, (_, _, _, m, *_) in zip(w, up, R)); M[t] = d / d.sum(); z = {p: track.zone(M[t], p) for p in (.5, .8)}; k = np.unravel_index(M[t].argmax(), d.shape); ice = R[0][4]
        for a in ("at_surface", "at_surface_and_findable", "on_ice", "beside_ice"): q[a] = float(sum(b * o[t][a] for b, (_, _, o, *_) in zip(w, R)))
        q["repeat_factor"] = float(sum(b * o[t]["at_surface"] * o[t]["repeat_factor"] for b, (_, _, o, *_) in zip(w, R)) / max(q["at_surface"], 1e-12))
        q.update(zone50_km2=float(z[.5].sum() * .0025), zone80_km2=float(z[.8].sum() * .0025), peak=[float(ice.x[k[1]]), float(ice.y[k[0]])], centre=[float((M[t].sum(0) * ice.x).sum()), float((M[t].sum(1) * ice.y).sum())], in_zone50=float(M[t][z[.5]].sum()), in_zone80=float(M[t][z[.8]].sum())); out[t] = q
    out["comes_out_between_now_and_2027"] = float(sum(b * o["comes_out_between_now_and_2027"] for b, (_, _, o, *_) in zip(w, R))); out["first_day_10_50_90"] = {f"+{a} m": o["first_day_10_50_90"] for a, _, o, *_ in R}
    out["scenarios"] = [dict(extra_m_per_year=a, chance_before=p, chance_after=float(b), not_seen_so_far=o["not_seen_so_far"], still=predict.there(T, o), open_now=predict.there(T, o) * o["now"]["at_surface"], open_2027=predict.there(T, o) * o["2027"]["at_surface"]) for b, (a, p, o, *_) in zip(w, R)]; return out, M, R[0][4], R[0][5]


if __name__ == "__main__":
    S = json.load(open(CASE / "validation/chosen.json")); T0 = json.load(open(CASE / "maps/targets.json"))
    for cid in sys.argv[1:] or [c for c in T0 if "cone" in T0[c]]:
        T = T0[cid]; o, M, ice, L = joined(cid, T, S["method"], S); q, M2, _, _ = joined(cid, T, "B1m", S); z = {p: track.zone(M["2027"], p) for p in (.5, .8)}; live = predict.there(T, o); up = o["2027"]["at_surface"]; d = SEEN[o["kind"]]["c10"]; real = S["real_share"]
        o.update(loss_date=L["date"], title=T["title"], people=T["people"], still=T["still"], swiss=T["swiss"], still_there_now=live, chance_lying_open_2027=live * up, chance_new_photo_search_of_80_zone_succeeds=live * up * real["80"] * d * o["2027"]["repeat_factor"], chance_new_photo_search_of_50_zone_succeeds=live * up * real["50"] * d * o["2027"]["repeat_factor"], other_model_open_2027=round(predict.there(T, q) * q["2027"]["at_surface"], 3), other_model_share_inside_our_80_zone=round(float(M2["2027"][z[.8]].sum()), 2), other_model_peak=q["2027"]["peak"])
        json.dump(o, open(CASE / "maps/out" / f"{cid}.json", "w"), indent=1); np.savez_compressed(ROOT / "work/case_search" / f"map_{cid}.npz", d2027=M["2027"].astype(np.float32), now=M["now"].astype(np.float32), x=ice.x, y=ice.y, z50=z[.5], z80=z[.8]); draw.picture(CASE / "maps/out" / f"{cid}.jpg", ice, M["2027"], z, f"{T['title']}: where to look in summer 2027", lines=[("start of the fall or route", h["line"]) for h in L["hypotheses"][:1]])
        draw.export(CASE / "maps/out" / f"{cid}", [dict(name=f"{T['title']} {int(p * 100)} % zone", text=f"{o['2027'][f'zone{int(p * 100)}_km2']:.2f} km2", kind="zone", geom=draw.contours(ice, z[p]), color="ff5b18c2" if p == .5 else "ffbf5f1f") for p in (.8, .5)] + [dict(name=f"{T['title']}: best point", text="", kind="point", geom=tuple(o["2027"]["peak"]))]); print(cid, "open 2027 %.3f" % o["chance_lying_open_2027"], "other model", o["other_model_open_2027"], o["2027"]["peak"], [round(k["open_2027"], 3) for k in o["scenarios"]], flush=True)
