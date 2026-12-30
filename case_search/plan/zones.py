"""The best zones for summer 2027: joins the case maps of one area, chance that a search finds somebody, pictures, KML and GeoJSON, and the ranking of the actions.   python -m case_search.plan.zones"""
import csv, json
from pathlib import Path
import numpy as np
from pyproj import Transformer
from ..flow import model, track
from ..flow.grids import ROOT
from ..maps import draw
CASE = ROOT / "case_search"; H = Path(__file__).parent; W = Transformer.from_crs(2056, 4326, always_xy=True)
Z = {"corbassiere": ("Glacier de Corbassiere", ["T_COR1974"]), "rottal": ("Jungfrau, Rottal", ["T_ROT2013", "T_ROT2006a", "T_ROT2006b"]), "aletsch": ("Grosser Aletschgletscher below the 2012 find", ["T_ALE1926"]), "morteratsch": ("Vadret da Morteratsch", ["T_MOR1963"]), "breithorn": ("Breithorn and Klein Matterhorn", ["T_BRE2017", "T_BRE2001", "T_KMH2018"]), "pigne": ("Pigne d'Arolla", ["T_PIG2014"]), "bis": ("Weisshorn, Bis glacier", ["T_WEI1958"])}
# chance that a search shows remains that lie open in the searched area
DET = {"free photo 2026, 20-25 cm, colour + infrared": dict(photo=True, torn=.19, whole=.40, how="measured with painted bodies on 25 cm colour photos (whole .40; torn: judged from it); infrared not measured, so nothing is added for it"),
       "new flight 10 cm, colour + infrared": dict(photo=True, torn=.29, whole=.60, how="measured with painted bodies on 10 cm colour photos; infrared not measured"),
       "drone 3 cm": dict(torn=.6, whole=.8, how="judged"), "helicopter, slow search by eye": dict(torn=.25, whole=.5, how="judged")}


def somebody(cases, factor=lambda o: 1., when="2027"):
    """Chance that at least one person of the cases is there (x factor = inside and seen).  Cases that share the same uncertain avalanche supply are joined amount by amount, because one mistake hits them all."""
    O = [json.load(open(CASE / "maps/out" / f"{c}.json")) for c in cases]; A = [o for o in O if "scenarios" in o]; B = [o for o in O if "scenarios" not in o]
    miss = np.prod([1 - factor(o) * (o["chance_lying_open_2027"] if when == "2027" else o["still_there_now"] * o["now"]["at_surface"]) for o in B])
    if A:
        w = np.array([q["chance_before"] * np.prod([o["still"] * o["swiss"] * o["scenarios"][i]["not_seen_so_far"] + 1 - o["still"] * o["swiss"] for o in A]) for i, q in enumerate(A[0]["scenarios"])]); w = w / w.sum(); miss *= sum(b * np.prod([1 - factor(o) * o["scenarios"][i]["open_2027" if when == "2027" else "open_now"] for o in A]) for i, b in enumerate(w))
    return float(1 - miss)


def main():
    C = json.load(open(CASE / "validation/chosen.json")); real = C["real_share"]; O = {}
    for k, (name, ids) in Z.items():
        d = 0; g = []; first = json.load(open(CASE / "maps/out" / f"{ids[0]}.json")); ice = model.Ice(first["area"])
        for c in ids: o = json.load(open(CASE / "maps/out" / f"{c}.json")); m = np.load(ROOT / "work/case_search" / f"map_{c}.npz"); w = o["chance_lying_open_2027"]; g.append(dict(case=c, people=o["people"], kind=o["kind"], open_2027=round(w, 3), open_end_of_summer_2026=round(o["still_there_now"] * o["now"]["at_surface"], 3), open_2027_other_model=o.get("other_model_open_2027"))); d = d + m["d2027"] * w; 
        d = d / d.sum(); z = {p: track.zone(d, p) for p in (.5, .8)}; X, Y = np.meshgrid(ice.x, ice.y); r = dict(name=name, groups=g, chance_somebody_lies_open_2027=round(somebody(ids), 3), chance_somebody_lay_open_end_of_summer_2026=round(somebody(ids, when="2026"), 3))
        for p, m in z.items():
            q = f"zone{int(p * 100)}"; r[q] = dict(km2=round(float(m.sum() * .0025), 2), centre_E=round(float((X * m * d).sum() / (m * d).sum())), centre_N=round(float((Y * m * d).sum() / (m * d).sum())), box=[float(X[m].min() - 25), float(Y[m].min() - 25), float(X[m].max() + 25), float(Y[m].max() + 25)]); lo, la = W.transform(r[q]["centre_E"], r[q]["centre_N"]); r[q]["lat"], r[q]["lon"] = round(la, 5), round(lo, 5)
            r[q]["success"] = {a: round(somebody(ids, lambda o: real[str(int(p * 100))] * v[o["kind"]] * (o["2027"]["repeat_factor"] if "photo" in v else 1)), 3) for a, v in DET.items()}
        pk = np.unravel_index(d.argmax(), d.shape); r["best_point"] = [float(ice.x[pk[1]]), float(ice.y[pk[0]])]; O[k] = r; pts = [("best point", *r["best_point"])]
        if k in ("corbassiere",): pts.append(("find of Sept 2022 (+-60 m)", 2589510, 1090375, "wo"))
        if k == "aletsch": pts.append(("find of June 2012", 2648218, 1146353, "wo"))
        draw.picture(H / f"{k}.jpg", ice, d, z, f"{name}: where to look in summer 2027", points=pts); items = [dict(name=f"{name}, {int(p * 100)} % zone", text=f"{r[f'zone{int(p * 100)}']['km2']} km2", kind="zone", geom=draw.contours(ice, z[p]), color="ff5b18c2" if p == .5 else "ffbf5f1f") for p in (.8, .5)] + [dict(name=f"{name}: {a}", text="", kind="point", geom=(e, n)) for a, e, n, *_ in pts]; r["_items"] = items
    json.dump({k: {a: b for a, b in v.items() if a[0] != "_"} for k, v in O.items()}, open(H / "zones.json", "w"), indent=1); return O


if __name__ == "__main__":
    O = main()
    for k, v in sorted(O.items(), key=lambda q: -q[1]["zone80"]["success"]["new flight 10 cm, colour + infrared"]): print(k, v["chance_somebody_lies_open_2027"], v["zone50"]["km2"], v["zone80"]["km2"], v["zone80"]["success"], v["zone50"]["success"], v["best_point"])
