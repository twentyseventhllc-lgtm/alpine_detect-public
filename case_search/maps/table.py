"""Writes maps/README.md from maps/out/*.json.  python -m case_search.maps.table"""
import json
from .predict import CASE
O = CASE / "maps/out"; R = [json.load(open(p)) for p in O.glob("T_*.json")]; R.sort(key=lambda o: -o["chance_new_photo_search_of_80_zone_succeeds"]); f = lambda v: "not calculated" if v is None else f"{v * 100:.0f} %" if v >= .095 else f"{v * 100:.1f} %"
T = "\n".join(f"| {o['title']} | {o['people']} | {f(o['still_there_now'])} | {f(o['still_there_now'] * o['now']['at_surface'])} | **{f(o['chance_lying_open_2027'])}** ({f(o.get('other_model_open_2027'))}) | {o['2027']['zone50_km2']:.1f} | {o['2027']['zone80_km2']:.1f} | {o['2027']['peak'][0]:.0f} / {o['2027']['peak'][1]:.0f} | {f(o['chance_new_photo_search_of_80_zone_succeeds'])} |" for o in R)
(CASE / "maps/README.md").write_text(f"""# Where are they now? (Phase 3)

One map, KML and GeoJSON per case in `out/`. Method: `predict.py`, ice model B1, zones widened by 1000 m (Phase 2 result). **The method failed its own test (15.4 % searched instead of at most 10 %)**, so the zones are large on purpose. The 80 % zones held 8 of 9 past finds.

| Case | people | still there to be found | lay open, end of summer 2026 | lies open in summer 2027 (other flow model) | 50 % zone km2 | 80 % zone km2 | best point E / N | one new 10 cm photo search of the 80 % zone finds somebody |
|---|---|---|---|---|---|---|---|---|
{T}

All chances are **calculated**, but with **judged** inputs. The numbers are for one person of the group.

- *Still there*: judged chance that the person was not recovered without our knowing, was not destroyed and was lost on Swiss ice (`targets.json`), lowered by every past search that covered the place (`missed()`) and by 8 % for every year in the open without a find (judged).
- *Lies open*: share of the simulated bodies at the surface on that day.
- *Past searches*: squares in `coverage/searched_squares.csv.gz`; chance to see remains .29 (10 cm, torn) and .60 (10 cm, whole), .19 and .40 at 25 cm; a repeated search counts half (judged). "Torn" is used for losses more than 15 years ago.
- *Success*: lies open x inside the zone (8 of 9, measured) x seen (measured with painted bodies on colour photos).
- *Other flow model*: the same with B1m (speeds from the mass budget). Where the two differ by more than a factor of two, the chance is only known to that factor.

**Partly solved cases** start from the find place, not from the place of loss: only simulated bodies that reach the find place on the find day count, and the companion starts close to them (distances judged in `targets.json`). Aletsch rests on only about 80 effective bodies, Corbassiere on about 200, so their edges are rough.

**Rottal: corrected twice.** (1) The first maps gave 62 % that somebody lies open there in 2027. A reviewer showed that the best point lies on a fan of avalanche snow and rubble, which the ice model lets melt like open ice. `cones.py` now joins three amounts of extra supply (judged). (2) A version in between gave 45 % for 2026 but only 10 % for 2027. A second reviewer showed that this drop was not real: the ice model filled 2027 with the mean melt of 1915 to 2026 (1.4 m at 2,800 m, Aletsch), far too cold. Now 2027 is the mean of 2007 to 2026 (2.7 m), set in `predict.py`. Result: 46 %; with the three amounts 71, 69 and 28 %. The test on past finds (Phase 2) does not use 2027 and does not change.

The avalanche weakness is not corrected for the other falls below steep walls (Breithorn 2017, Weisshorn, Dent Blanche, Matterhorn); their chances are more likely too high than too low.

**A repeated photo search counts half** (judged) for remains that earlier photo searches already missed. This is now also used for new photos, not only for the old ones; at Corbassiere it halves the chance of a new flight.

**Corbassiere** depends mostly on one judged number, how far apart the two were lost: 25 m gives 67 %, 120 m 50 %, 300 m 33 %, further 26 % (reviewer's calculation). The 48 % is for anywhere; within 600 m of the find it is about 40 %. As a test case, from the loss map alone, Corbassiere did badly: 32.5 % of the glacier searched before the find. The map here starts from the find instead.

**Known weak points.** The widening of 1 km also covers ridges and slopes where nobody can lie. Morteratsch: the ice model is too slow there (1.8 km against 3.5 km measured), so its small zone, which is tied to the find distance, is more certain across than along the glacier. Matterhorn 1976: losses on the Italian side are left out. Breithorn 2017 and Pigne d'Arolla 2014: rescuers know a better last position than we do.
""")
print(T)
