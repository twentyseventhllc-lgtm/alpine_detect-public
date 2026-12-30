"""Ranking of what can be done, by chance that somebody is found per 1000 francs.  python -m case_search.plan.actions   (after zones.py)

chance = 1 - product over the cases of (1 - chance to lie open x chance to be inside the zone x chance to be seen).
Lying open: calculated with judged factors.  Inside the zone: measured on 9 past finds (80 % zone 8/9, 50 % zone 6/9).  Seen: measured with painted bodies for colour at 10 and 25 cm, judged for everything else.
Prices: with source where one was found, otherwise "not found"; then no ranking per franc is possible and the price at which the action would be as good as one helicopter hour is given."""
import csv, json
from pathlib import Path
import numpy as np
from ..flow.grids import ROOT
from .zones import somebody
H = Path(__file__).parent; CASE = ROOT / "case_search"
SEE = {"photo25": dict(torn=.19, whole=.40), "photo14": dict(torn=.25, whole=.53), "photo10": dict(torn=.29, whole=.60), "rs25": dict(torn=.10, whole=.20), "drone": dict(torn=.6, whole=.8), "eye": dict(torn=.25, whole=.5), "nothing": dict(torn=.08, whole=.08)}
HOW = {"photo25": "measured (painted bodies, 25 cm colour; torn judged from it)", "photo14": "judged, between the measured 10 and 25 cm", "photo10": "measured (painted bodies, 10 cm colour)", "rs25": "judged: half of the 25 cm chance, because the colour photo of the same flight was already searched", "drone": "judged", "eye": "judged", "nothing": "judged: found by chance, 8 % per year"}


SUN = {"photo14": .86}      # share of the Rottal chance that lay in the sun on 3 Sept 2026 (calculated, sun_rottal.json)


def chance(Z, z, see, when):
    """Photos: remains that earlier photo searches already missed have half the chance (the same rule as in the maps, judged).  A drone, an eye in a helicopter or a passer-by is something new, so the rule is not used there."""
    real = json.load(open(CASE / "validation/chosen.json"))["real_share"][str(z)]; day = "now" if when == "2026" else "2027"
    return somebody([g["case"] for g in Z["groups"]], lambda o: (1 if see == "nothing" else real) * SEE[see][o["kind"]] * (o[day]["repeat_factor"] if see[:5] == "photo" or see == "rs25" else 1) * SUN.get(see, 1), when)


if __name__ == "__main__":
    Z = json.load(open(H / "zones.json")); hour = 2900; R = []
    def add(a, k, z, see, when, lo, hi, price): c = chance(Z[k], z, see, when); R.append(dict(action=a, zone=Z[k]["name"], area=f"{z} % zone, {Z[k][f'zone{z}']['km2']} km2", chance_of_success=round(c, 3), price_low=lo, price_high=hi, price_note=price, per_1000_francs="free" if hi == 0 else "" if hi is None else f"{c / hi * 1000:.3f} to {c / lo * 1000:.3f}", seen=HOW[see]))
    add("order the raw images of 3 Sept 2026 (colour + infrared, 14 cm)", "rottal", 80, "photo14", "2026", None, None, "on offer from swisstopo; price not found")
    for k in Z: add("free countrywide photo with infrared, when the next one is published", k, 80, "photo25", "2027" if k != "rottal" else "2026", 0, 0, "free" if k != "rottal" else "free; flown on 3 Sept 2026, not yet published")
    for k in ("corbassiere", "rottal", "morteratsch", "aletsch"): add("buy the infrared of the last countrywide photo (SWISSIMAGE RS)", k, 80, "rs25", "2027", 64, 256, "64 francs per section is your figure, not verified; 1 to 4 sections judged")
    for k, z, t in (("corbassiere", 80, 1.), ("morteratsch", 80, 1.), ("rottal", 50, 2.1), ("aletsch", 50, 1.1)): add("helicopter, slow search by eye", k, z, "eye", "2027", int(hour * t), int(hour * t * 1.5), "2,900 francs per hour (price list 2025, read in a search summary); about one hour per 1.6 km2 everywhere, judged")
    for k, lo, hi in (("corbassiere", 2000, 10000), ("morteratsch", 2000, 10000), ("rottal", 6000, 30000)): add("drone, 3 cm", k, 50, "drone", "2027", lo, hi, "2,000 to 10,000 francs per project (general directory, not an offer); Rottal needs about 3 days (judged)")
    for k in ("rottal", "corbassiere", "pigne", "breithorn"): add("new flight, 10 cm, colour + infrared", k, 80, "photo10", "2027", None, None, "not found")
    for k in ("rottal", "corbassiere"): add("do nothing (found by chance in the year)", k, 80, "nothing", "2027", 0, 0, "free")
    best = max(r["chance_of_success"] / r["price_low"] for r in R if r["action"].startswith("helicopter"))
    for r in R: r["worth_up_to_francs"] = int(round(r["chance_of_success"] / best, -2)) if r["price_high"] is None else ""
    w = csv.DictWriter(open(H / "actions.csv", "w", newline=""), list(R[0])); w.writeheader(); w.writerows(R)
    for r in R: print(r["action"][:62], "|", r["zone"], "|", r["area"], "|", r["chance_of_success"], "|", r["per_1000_francs"], "|", r["worth_up_to_francs"])
