# New chances for the old list (Phase 4)

## 1. The 156 places: `places_rescored.csv`

Old judged chance and new calculated chance stand side by side; nothing was deleted.

new odds = old odds from the picture x how many more remains the case maps put there on the day of the photo x colour fit, then all places scaled to the number of remains that can be expected in the whole list.

- **The list probably holds about 2 to 5 remains.** From 21 finds in 15 years (measured: 1.4 a year), the ice looked at twice or more (34 %, measured) and judged shares (finds that never reach us, bodies never found, years they lie open, what the detector shows) the expected number is 3.0 (90 %: 0.9 to 9.3; mean 3.8). The old sum of 6.5 is on the high side but not excluded: 6.5 or more has a chance of 14 %.
- So most chances fall to a bit more than a third of the old value (median 0.37).
- This mostly lowers untested judgements by one common factor. The few changes of rank rest on maps that failed their own test.

| New rank | Old rank | Place | old, judged | new, calculated | case | note |
|---|---|---|---|---|---|---|
| 1 | 2 | Matterhorn, below the east face (M1) | 12 % | 8.1 % | Matterhorn 1976 | |
| 2-4, 7 | 5, 4, 7, 13 | Breithorngletscher, four red pieces | 8 to 10 % | 6.0 to 7.6 % | Breithorn 2017, Klein Matterhorn 2018 | the maps double the odds only because they are widened by 1 km. Our own ice calculation (`reports/breithorn_ice_movement.md`) gives the person of 2017 less than 0.5 % |
| 5 | 112 | Jungfrau, Silbergraetli | 3 % | 6.6 % | Rottal 2013 | **do not trust this jump:** a ridge crest at 3,750 m, 1.1 km from the pass. Nobody falls up there; it comes from the 1 km widening. The images of 2026 show it again |
| 6 | 61 | Glacier du Grand Combin | 4 % | 6.4 % | Corbassiere 1974 | 1.3 km up-glacier of the 2022 find; the only jump that makes sense in place and time |
| 8, 9 | 11, 24 | Matterhorn M4, M2 | 8, 7 % | 5.3, 4.3 % | Matterhorn 1976 | |
| 11-14 | 3, 6, 8, 9 | Saleinaz, Hohlaub, Ischmeer, Gries | 10 % | 3.9 % | none | |

An independent reviewer checked this part. Corrected after it: searched area 1,355 km2 instead of 880; the named cases are taken out of the background; a place that is on the list no longer loses chance because "our searches missed it"; ice looked at twice counts more; Trift, which is solved, is not shared out among the open places.

## 2. The raw lists inside the best zones: `raw_entries_in_zones.csv`, `raw_lists_summary.csv`

Lists made from original photos only; lists with painted test bodies were left out.

| Zone (80 %) | entries | per km2 | best single entry |
|---|---|---|---|
| Corbassiere, colour 2022 to 2024 | 13 | 8.0 | 2.1 % (all 13 together 10 %) |
| Aletsch, colour | 32 | 6.9 | 0.04 % |
| Breithorn 2017, infrared 2025 / colour | 29 / 189 | 3.0 / 19.5 | 0.12 % / 0.03 % |
| Klein Matterhorn, infrared 2025 / colour | 41 / 402 | 2.1 / 20.3 | 0.13 % / 0.02 % |
| Rottal, Morteratsch, Pigne d'Arolla, Bernina, Dent Blanche | 0 | | no list there: only 25 cm photos or none |

I looked at all 13 Corbassiere entries in original pixels: shadows of stones, a blue melt pool, rusty rock, shade in crevasses. **None looks like remains.**

## 3. The Trift signature as a test: `trift_test.py`, `trift_test_all.py`, `trift_like_places_all.csv`

Rule: three or more infrared-bright pieces within 2.6 m, 0.2 to 3 m2 in all, clearly different colours, alone, no plants, not on snow. It was made from the one real example, so it finds that example by construction.

- On 386 km2 of infrared photos (248 km2 of ground, some of it flown twice) 64 places pass, one is the real one. **63 false alarms, 0.16 per km2 (measured).**
- My first count was 11 false alarms (0.03 per km2). The reviewer found that I had measured only the 3,290 most crowded groups. I then measured the other 748 groups that fit: 52 more pass.
- "Not there before" was checked by hand for the first 11 only: 2 of them are the same rocks on photos of 2020 to 2023. On moving ice this part of the rule says little, because a harmless stone also arrives and leaves. Not measured for the other 52.
- I looked at all 63 in original pixels: rock, ice edges, crevasses, snow patches, plants, floating ice on a lake (Plaine Morte, 19 Aug 2026) and living people with long shadows (Gries glacier, 6 Sept 2025). None looks like remains.
- **One example cannot prove a detector.** How often the rule would find other remains is not measured. As a filter it leaves about one place per 6 km2 to look at by eye, which is little work.

## 4. Real examples from before a find: `real_examples.md`

Seven past finds checked. Only Trift is visible before its find.
