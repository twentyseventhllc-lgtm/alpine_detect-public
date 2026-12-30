"""Writes one page per zone (zone_1_rottal.md ...) and the joined KML / GeoJSON.  python -m case_search.plan.pages"""
import csv, json
from pyproj import Transformer
from ..flow.grids import ROOT
from ..maps import draw
from . import zones
from .actions import CASE, H, chance
W = Transformer.from_crs(2056, 4326, always_xy=True); pc = lambda v: f"{v * 100:.0f} %" if v >= .095 else f"{v * 100:.1f} %"
GENERAL_LOOK = "Several small pieces within about 3 m that differ in colour from each other, bright in infrared and alone on the ice; cloth, straps, boots, skis, a rucksack."
GENERAL_OUT = "It is **not** remains if: the same shape lies at the same place on rock on older photos; a long shadow shows a standing person; it is the shade of a stone, a crevasse or a melt pool; plants stand there; the colour is the rust of the rock."
SAFE = "Nobody should go there because of this page without a mountain guide or the rescue service. Possible remains: do not touch, take a photo and the coordinates, call the cantonal police (117)."
P = {
 "rottal": dict(who="Two people lost on 27 July 2013 at the Rottalsattel (an ice axe was found at the pass); a guide and a client lost there on 24 July 2006; one solo climber lost the same day on the Innerer Rottalgrat. Clothing colours: not found.",
    why="All three losses lead into the same basin. So far it was only searched on 25 cm colour photos of 2023 and 2024, never in infrared. **But the best point lies on a fan of avalanche snow and rubble** (seen on the photos of 2016, 2018, 2021 and 2024). There things are buried again and again. A first calculation without this gave 62 % for 2027; an independent reviewer found the mistake. The numbers here join three amounts of extra supply (0, 1 and 1.8 m of ice a year with chances 20, 50 and 30 %, judged). They are very uncertain: 71 %, 69 % or 28 %, depending on the amount.",
    dates="First the photos of 3 Sept 2026. After that a photo or flight between 25 July and 20 September 2027, after a warm spell and before new snow, best between 11 and 14 h because of the shadow of the ridge.",
    extra="**Already photographed on 3 Sept 2026,** after the strongest melt since 2005 (4.9 m at 2,800 m in the Aletsch series, measured; mean of 2007 to 2026: 2.7 m). The raw swisstopo images of 3 Sept 2026, 12:28 (camera DMC-4S, red, green, blue, infrared) cover the whole 80 % zone. Pixel at the best point about 14 cm, and 86 % of the chance lay in the sun (both calculated). Two of them, `20260903_025_101436_362_41219` and `20260903_025_101436_376_41219`, cover the whole 50 % zone and 89 % of the chance inside the 80 % zone (calculated from the published outlines). Not free to download; swisstopo sells them on request, price not found. Whether fresh snow lay there is not known. The free photo with infrared should follow; the date is not known, and also not whether it will use this day. It has almost the same chance (see the table), so the raw images are only worth buying if it does not come in time or uses another day. Also look at the couloir itself, from the pass (E2640395 N1153700) to its foot (about E2639800 N1153150): in accidents of 2007 and 2015 the bodies lay there (search summary of local news).",
    haz="Ice and stone fall from the Rottal faces and the Jungfrau, snow slides from the couloir, open crevasses, no marked way on the glacier. The Rottal hut stands at the edge of the zone.", cost="see actions.csv"),
 "corbassiere": dict(who="Two people were lost at New Year 1975. One was cut out of the ice in September 2022; the other is still missing. Clothing colours: not found. A woman missing on the Grand Combin since April 1981 may lie in the same glacier.",
    why="The companion was probably lost close by and moved with the same ice. That distance is the weak point (judged): if it was 25 m, the chance of lying open is 67 %; 120 m, 50 %; 300 m, 33 %; further, 26 %. The 48 % is for anywhere; within 600 m of the find it is about 40 % (reviewer's calculation). The find place was worked out from two recovery photos; it is the middle of two independent estimates 92 m apart (error about 60 m). Searched on 10 cm colour photos of 2022 and 2024 without result; never in infrared.",
    dates="Between 1 August and 20 September 2027. On 15 July 2022 part of the place was still under snow.", extra="No swisstopo image of summer 2026 covers it. The countrywide photo here is from 2023; the next one is due (three-year rhythm, not confirmed).",
    haz="Crevasses and ice towers just below the zone, ice fall from the Grand Combin side, stone fall from the Tournelon Blanc.", cost="see actions.csv"),
 "breithorn": dict(who="One climber lost on 8 July 2017 on the ridge between the summits (30 m of cornice broken off beside the last known place); one lost on 24 Aug 2001 on the way to the Breithorn; one skier lost on 7 April 2018 near the Klein Matterhorn. Clothing colours: not found; the skier wore a thin race suit.",
    why="Falls to the north end on the steep glaciers above the Gorner glacier. The red pieces found by us on the lower Breithorngletscher (about E2625030 N1089890) lie inside the 50 % zone; the case maps double their chance. But our own ice calculation in `swiss_glacier_search/reports/breithorn_ice_movement.md` says that the person of 2017 could hardly have got there.",
    dates="August to mid September 2027.", extra="The rescuers know the last position of 2017 better than we do. With it the zone would shrink to a small part. Well covered already: 10 cm colour 2022 to 2025 and infrared 2025.",
    haz="Falling ice towers under the whole north side, crevasses, stone fall. Not a place for a search on foot.", cost="see actions.csv"),
 "pigne": dict(who="Two ski tourers lost on 18 April 2014 on the way from the summit of the Pigne d'Arolla to the Vignettes hut, in fog. Clothing colours: not found.",
    why="The loss place is not known well (1.5 km), so the zone is large. Only searched on 25 cm photos.", dates="August to mid September 2027; the upper part may stay under snow.",
    extra="The rescuers know a phone area that was not published. With it the zone would shrink.", haz="Crevasses, ice cliffs between the summit and the Glacier de Piece.", cost="see actions.csv"),
 "morteratsch": dict(who="One person lost on ski on 30 Aug 1963 above the Labyrinth. Parts were found in 2014 and 2015, 3.5 km further down; which parts and where exactly is not published. Clothing colours: not found.",
    why="Only further parts of the same person can come out, near the place of the first find. The zone rests on the published distance of 3.5 km, not on a coordinate. It is small because the ice there is narrow. Only searched on 25 cm photos of 2025; no infrared.",
    dates="July to mid September 2027.", extra="Much ice has melted there since 2015, so most parts may be out and washed away. The exact find place, known to the police, would be worth more than any photo.", haz="Collapsing glacier front, meltwater, stone fall from the side moraines. Boval hut nearby.", cost="see actions.csv"),
 "aletsch": dict(who="Four people were lost on 4 March 1926 on the Grosser Aletschfirn. Three were found on 27 June 2012 at E2648218 N1146353; the fourth is still missing. Clothing colours: not found; 1926 means wool and leather.",
    why="The fourth probably moved with the same ice, but may have come out decades ago. Mostly searched on 25 cm photos of 2023, almost no infrared.", dates="July to mid September 2027.",
    extra="Our ice model misses the published path of this case by 0.5 to 3.4 km. The two flow models give 12 % and 17 % for lying open.", haz="Large crevasses, meltwater channels.", cost="see actions.csv")}
ORDER = ["corbassiere", "rottal", "breithorn", "pigne", "morteratsch", "aletsch"]


def main():
    Z = zones.main(); items = []; A = list(csv.DictReader(open(H / "actions.csv")))
    for k in ORDER + ["bis"]: items += Z[k]["_items"]
    ob = json.load(open(H / "obers_ischmeer.json"))
    for day in ("2027-08-15", "2026-08-15"): o = ob[day]; items.append(dict(name=f"Obers Ischmeer object, {day}", text=f"calculated; half of the cases within {o['radius_50_m']:.0f} m, 90 % within {o['radius_90_m']:.0f} m", kind="point", geom=(o["E"], o["N"]), radius=o["radius_90_m"]))
    from shapely.geometry import Point
    o = ob["2027-08-15"]; items.append(dict(name="Obers Ischmeer object, Aug 2027, 90 % circle", text="", kind="zone", geom=[Point(o["E"], o["N"]).buffer(o["radius_90_m"])], color="ff00a5ff")); draw.export(H / "all_zones_2027", items)
    for n, k in enumerate(ORDER, 1):
        z, t = Z[k], P[k]; lo, la = W.transform(*z["best_point"]); b = z["zone80"]["box"]; rows = "\n".join(f"| {a['action']} | {a['area']} | {pc(float(a['chance_of_success']))} | {('about ' + a['price_low'] + ' to ' + a['price_high'] + ' francs') if a['price_high'] not in ('', '0') else 'free' if a['price_high'] == '0' else 'price not found'} |" for a in A if a["zone"] == z["name"])
        op = z["chance_somebody_lies_open_2027"]
        g = "\n".join(f"| {q['case'][2:]} | {q['people']} | {pc(q['open_end_of_summer_2026'])} | {pc(q['open_2027'])} | {pc(q['open_2027_other_model'])} |" for q in z["groups"])
        hit = chance(z, 80, "photo10", "2027"); after = 1 - (op - hit) / (1 - hit) if hit < 1 else 1.      # after a search without a find
        (H / f"zone_{n}_{k}.md").write_text(f"""# Zone {n}: {z['name']}

![map]({k}.jpg)

**Who:** {t['who']}

**Chance that at least one of them lies open here: {pc(op)} in summer 2027 (melt like the mean of 2007 to 2026), {pc(z['chance_somebody_lay_open_end_of_summer_2026'])} at the end of summer 2026** (calculated with judged inputs; the method failed its own test, so read it as an order of size).

| case | people | lay open, end of summer 2026 | lies open in 2027 | 2027 with the other flow model |
|---|---|---|---|---|
{g}

**Where** (LV95 / WGS84)

- Best point: E {z['best_point'][0]:.0f}, N {z['best_point'][1]:.0f} / {la:.5f} N, {lo:.5f} E
- 50 % zone: {z['zone50']['km2']} km2, middle E {z['zone50']['centre_E']}, N {z['zone50']['centre_N']}
- 80 % zone: {z['zone80']['km2']} km2, between E {b[0]:.0f} and {b[2]:.0f}, N {b[1]:.0f} and {b[3]:.0f}. On past finds zones like this held the find in 8 of 9 cases.

**Why here:** {t['why']}

{t['extra']}

**When:** {t['dates']}

| What can be done | area | chance to find somebody | price |
|---|---|---|---|
{rows}

**Look for:** {GENERAL_LOOK}

**What rules a spot out:** {GENERAL_OUT}

**What rules the zone out:** no single photo can. If a new 10 cm flight over the whole 80 % zone shows nothing, the chance that somebody lies open here falls from {pc(op)} to {pc(1 - after)} (calculated).

**Hazards** (read from the map, not checked on site): {t['haz']}

{SAFE}
""")
    print(len(items), "items in the joined KML")


if __name__ == "__main__": main()
