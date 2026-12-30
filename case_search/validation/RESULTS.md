# Result of the test: **not passed**

Rules: [RULES.md](RULES.md), committed (782ccc8) before any result. Settings chosen on the 4 tuning cases by the written rule: no time limit, map widened by 1000 m (`chosen_settings.json`). Then one run on the 9 held-out cases.

| Held-out cases (9) | B0 anywhere in the melt zone | **B1 flow lines + melt** | B1m mass budget | B2 evolue.py | B3 IGM 3.2.0 (8 cases) |
|---|---|---|---|---|---|
| Median share searched before the find (limit 10 %) | 44.9 % | **15.4 %** (90 %: 10.5 to 22.6 %) | 16.3 % (7.7 to 25.8) | 19.3 % (8.3 to 33.0) | 20.0 % |
| Better than B0 | | **8 of 9** | 8 of 9 | 8 of 9 | 8 of 8 |
| Better than B1 | | | 4 of 9 | 3 of 9 | 3 of 8 |
| Find inside the 80 % zone (limit 60 %) | 7 of 9 | **8 of 9** (90 %: 57 to 99 %) | 8 of 9 | 8 of 9 | 7 of 8 |
| Size of the 80 % zone, share of the glaciers | 70 % | **52 %** | 51 % | 51 % | |
| Year agrees (10 to 90 % of bodies out before the find) | | 8 of 9 | 9 of 9 | 9 of 9 | |

- Point 1 (median at most 10 %) **fails** for every method. Points 2 and 3 are met by B1.
- B1m, B2 and B3 do not beat B1 in more than half of the cases, so by the rules B1 is used. The difference is small: over all 13 cases B1m is better than B1 in 8.
- Without the aircraft: B1 16.9 %, 7 of 8 in the zone. Without the two weak find places: 13.6 %. Without both: 11.7 %. Still not passed.
- No more tuning was done. The zones with 1000 m widening hold 6 of 9 finds (50 % zone) and 8 of 9 (80 % zone), so they are wide enough and are used as they are. They are honest but large.

| Case | years in the ice | B0 | B1 | B1m | B2 | B3 |
|---|---|---|---|---|---|---|
| GAU1946 (aircraft) | 66 | 28.6 | 15.4 | 0.8 | 3.1 | 4.9 |
| P03 | 75 | 50.0 | 3.2 | 7.8 | 17.0 | 19.9 |
| P04 | 30 | 84.1 | 11.7 | 16.3 | 19.3 | 20.2 |
| P07 (Corbassiere) | 48 | 40.7 | 32.5 | 31.5 | 33.0 | 33.3 |
| P09 (weak find place) | 31 | 52.7 | 22.6 | 25.8 | 36.3 | 34.6 |
| P10 (Trift) | 34 | 44.9 | 9.1 | 1.2 | 4.7 | 6.5 |
| P11 | 4 | 78.8 | 89.1 | 89.8 | 90.3 | not run |
| STE2004 | 19 | 35.3 | 10.5 | 7.7 | 8.3 | 8.2 |
| WEN1974 | 41 | 44.7 | 22.0 | 25.5 | 26.8 | 26.3 |

(share of the glacier in %; all numbers measured)

## What an independent reviewer found (after the test)

The reviewer recomputed the shares with other code and got the same numbers. No leak from the finds into the loss maps or areas was found. But:

- **B0 is a weak opponent, it does not know where the person was lost.** Against a map without any ice flow (nearer to the middle of the loss map = more likely) B1 is better in only 4 of 9 cases (5 of 9 in my own check, `no_flow.py`); median 22 to 24 % against 15 to 17 %. **On these nine cases the ice flow was not shown to beat searching outward from the middle of the loss map.**
- The ice model helps where the ice carried the remains further than about 1 km: GAU1946 17 % against 64 %, and in the tuning set ALE1926 7 % against 60 % and JFF1968 2 % against 36 %. In the other 8 held-out cases the middle movement is only 0 to 130 m.
- Most of the success of the 80 % zones comes from the widening. Without it B1 holds 4 of 9.
- `choose.py`, `summary.py` and the results were not committed before the run; their order rests on file times. A trial of the companion map at Corbassiere (which uses the find place of P07) was run before the settings were chosen; it did not influence them, but it breaks strict blindness for that case.

## Other measurements

- **Distance error of B1** (`error.json`): from the middle of the predicted map to the find 0.22 to 2.97 km, median 0.64 km on the held-out cases. The 300 m x 1 km zone of `docs/zones_gorner_erreur.md` would hold few of them.
- **Morteratsch 1963** (not scored): the police give 3.5 km from the last sighting. B1 predicts 1.8 km (10 to 90 %: 0.5 to 2.7), B1m and B2 2.8 km (1.3 to 3.9). B1 is too slow there.
- **Year:** the share test passes, but the spread is decades. For ALE1926 the model lets most bodies come out long before 2012. The year cannot be predicted usefully.
- P11 fails completely with every method: found 3 km from the middle of the loss map after 4 years. Either the loss map is wrong or the photo does not show the find place.

## Not done

- B2 for the Aletsch (two tuning cases) was stopped unfinished; the choice was made with the finished runs, as the rules allow.
- B3 used the package IGM 3.2.0 (newest on PyPI; 3.3.1 not found there) with package defaults in its own environment. It took a minute to install. Its flow was put into the same tracker as B2; its own particle module was not used, because it knows no falls, no melt-out day and no model errors.

## Limits

Nine cases. Only found remains can be tested, and these lie near paths, huts and lifts. Several loss maps were drawn by helpers who dimly remembered the find. All intervals are wide.
