# Where are they now? (Phase 3)

One map, KML and GeoJSON per case in `out/`. Method: `predict.py`, ice model B1, zones widened by 1000 m (Phase 2 result). **The method failed its own test (15.4 % searched instead of at most 10 %)**, so the zones are large on purpose. The 80 % zones held 8 of 9 past finds.

| Case | people | still there to be found | lay open, end of summer 2026 | lies open in summer 2027 (other flow model) | 50 % zone km2 | 80 % zone km2 | best point E / N | one new 10 cm photo search of the 80 % zone finds somebody |
|---|---|---|---|---|---|---|---|---|
| Jungfrau, Rottal, July 2013 | 2 | 80 % | 28 % | **29 %** (29 %) | 3.5 | 8.5 | 2639675 / 1152875 | 11 % |
| Glacier de Corbassiere, New Year 1975 | 1 | 73 % | 47 % | **48 %** (47 %) | 0.5 | 1.6 | 2589625 / 1090325 | 5.6 % |
| Pigne d'Arolla, April 2014 | 2 | 88 % | 14 % | **14 %** (18 %) | 4.7 | 10.2 | 2602175 / 1093125 | 5.5 % |
| Jungfrau, Rottal, July 2006 (solo climber) | 1 | 63 % | 25 % | **25 %** (26 %) | 3.4 | 8.2 | 2639525 / 1152975 | 4.5 % |
| Dent Blanche, west face, July 2025 | 1 | 90 % | 18 % | **6.9 %** (7.2 %) | 3.4 | 7.4 | 2612225 / 1097825 | 3.7 % |
| Klein Matterhorn, April 2018 | 1 | 44 % | 7.0 % | **7.8 %** (8.9 %) | 9.5 | 19.8 | 2625725 / 1089275 | 3.1 % |
| Jungfrau, Rottal, July 2006 (guide and client) | 2 | 67 % | 17 % | **17 %** (17 %) | 3.5 | 8.4 | 2639675 / 1152825 | 3.0 % |
| Breithorn, July 2017 | 1 | 74 % | 7.5 % | **6.9 %** (10 %) | 4.3 | 9.7 | 2624525 / 1088775 | 2.6 % |
| Grosser Aletschgletscher, March 1926 | 1 | 26 % | 12 % | **12 %** (17 %) | 1.7 | 4.6 | 2648175 / 1146125 | 1.7 % |
| Vadret da Morteratsch, August 1963 | 1 | 14 % | 13 % | **13 %** (13 %) | 0.4 | 0.9 | 2791775 / 1143275 | 1.7 % |
| Matterhorn, August 1976 | 5 | 31 % | 3.3 % | **3.6 %** (8.1 %) | 4.5 | 9.2 | 2617925 / 1092075 | 0.7 % |
| Breithorn, August 2001 | 1 | 85 % | 2.9 % | **3.1 %** (11 %) | 6.7 | 13.7 | 2621475 / 1087925 | 0.6 % |
| Piz Bernina, April 2011 | 1 | 47 % | 1.5 % | **1.6 %** (4.6 %) | 4.7 | 10.1 | 2790925 / 1140725 | 0.2 % |
| Weisshorn, Bis glacier, July 1958 | 2 | 41 % | 2.1 % | **2.3 %** (6.8 %) | 3.5 | 8.8 | 2623675 / 1106125 | 0.2 % |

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
