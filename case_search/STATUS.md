# Status

Branch `case-search`, made from `claude/glacier-search-finds` (78cef9a). One local commit per phase, nothing pushed.

| Phase | State |
|---|---|
| 0 Audit | done, 30 Dec 2026 |
| 1 Cases | done, 30 Dec 2026 |
| 2 Validation | done, 30 Dec 2026: **not passed** |
| 3 Maps | done, 30 Dec 2026 |
| 4 Rescore | done, 30 Dec 2026 |
| 5 Plan 2027 | done, 30 Dec 2026 |

## Phase 5: plan for summer 2027

`plan/README.md` (actions by chance per franc), one page per zone, `plan/all_zones_2027.kml` and `.geojson`, `REPORT.md`.

## Phase 4: new chances for the old list

`rescore/README.md`. The list of 156 probably holds about 2 to 5 remains, not 6.5 (6.5 or more: 14 %). Trift rule: 63 false alarms on 386 km2 (0.16 per km2). No new spot looks like remains.

## Phase 3: maps

14 cases in `maps/out/`, table in `maps/README.md`. Highest chance to lie open in summer 2027: the companion of Corbassiere (48 %) and somebody in the Rottal (46 %). Two reviewers found two mistakes in the Rottal numbers (avalanche snow ignored; melt of 2027 far too cold); both are corrected and described there.

## Phase 2: test on past finds

**Not passed.** Median share searched before the find 15.4 % on 9 held-out cases (limit 10 %). Find inside the 80 % zone in 8 of 9 (limit 60 %), better than "anywhere in the melt zone" in 8 of 9. But only 4 to 5 of 9 better than a map without ice flow. All details: `validation/RESULTS.md`. Method used from here on: B1, widened by 1000 m.

## Phase 1: cases

- `cases/cases.csv`: 45 rows, one per person or group: 14 targets, 16 past finds, 15 others that are only listed. No names; names, quotes and links are in `case_search/private/` on this machine only.
- `cases/loss/`: loss maps of 11 targets (start of the fall or route, with a chance for each way it may have happened). For the three partly solved cases the maps drawn for the test are used (ALE1926, P07 = Corbassiere, MOR1963).
- `validation/loss/`: 19 loss maps of past finds, drawn by helpers who did not see the find reports. The find places were estimated by another helper who did not see the loss reports.
- Quality of the 45: 11 A, 12 B, 16 C, 6 D. Usable for the test: 13 past finds.

**New facts found**

- **Corbassiere 2022:** the recovery photos fix the find place at about E2589540 N1090340, error about 60 m (calculated from two photos crossed; hand-picked points). It was never published.
- Corbassiere: the hut-book story is confirmed second-hand (newspaper, February 2023). It is not fully clear whether the entry was from New Year 1974/75 or the year before. Their car stood at Liddes, on the other side of the mountain.
- A second woman is missing on the Grand Combin since April 1981 and may lie in the same glacier. A find there could be either.
- Breithorn 2017: rescuers fixed the exact place of the last call; beside it about 30 m of cornice had broken off on the north side (newspaper, July 2017). The coordinate is not published.
- Morteratsch: the "lower half of a man" found in 2013 near the Boval hut is a separate find with no published identity. It is not shown to be the man of 1963.
- Aletsch 1926: a newspaper of 1926 says the rucksacks were left at the hut by the Loetschenluecke.
- The only missing person with known clothing colours is the Bernina climber of about 2011 (red trousers, orange jacket, blue helmet). All others: not found.
- Two climbers missing since 21 July 2023 between the Gnifetti and Margherita huts may lie in the Swiss Grenzgletscher (new row).

**Limits.** Most facts come from search summaries; only police and SRF pages could be opened. Newspapers of the time (e-newspaperarchives.ch, rts.ch, 24heures.ch) are blocked or behind a robot check.

## Phase 0: audit

**Tests.** `test_solver`, `test_track`, `test_evolue` pass (they need torch). `icetrack_test closure` passes on the stored vectors (442 points, median closing error 0.72 m). `icetrack_test synth` and `null` cannot run: they read the raw photos in `data/raw/`, which are not in the repo.

**Facts of the mission, checked** (`audit/facts.py`)

| Fact | Result |
|---|---|
| 21 finds; 14 with both dates and at least 19 years apart | **Slightly wrong: 13.** The 14th, Steingletscher (25 Oct 2004 to July 2023), is 18.7 years. With a limit of 18.5 years the number is 14. |
| Aletsch find point E2648218 N1146353, 27 June 2012, 3 of 4 people | Confirmed, `docs/aletsch_1926.md`. The date of loss is 4 March 1926. |
| Aletsch misses 3.4, 0.53 and 1.56 km | Confirmed, `docs/aletsch_cause.md`, `docs/surface_mobile.md`. All three are distances to a point that is itself a model result. |
| 300 m x 1 km zone too narrow | Confirmed as a fair reading: `docs/zones_gorner_erreur.md` says itself that the measured error does not cover the Aletsch miss. |
| Trift: only infrared showed the remains, the 10 cm colour detector missed them, link made after the news | Confirmed, work log "REAL-FIND TEST". "Very probably" is right: no source gives coordinates. |
| Painted bodies at 10 cm: 60 / 44 / 39 / 29 %; about 40 % at 25 cm | Confirmed in the README and work log. The programs and raw scores of that test are not in the repo, so it is **not reproduced from the repo**. |
| No infrared at Corbassière, Morteratsch, Rottal | Confirmed: 0 km2 in `coverage/`. |
| Almost none around the 2012 Aletsch find | Confirmed: 0 km2 within 1 km, 0.84 km2 within 3 km, all of it to the south (N < 1145200). |
| open_places.csv adds up to about 6.5 people | Confirmed: 6.53 over 156 places; 6.24 without the Trift place. The README says 153 places; the table has 156 rows. |
| Person missing since 8 July 2017 not in missing.csv | Confirmed and fixed: one row added. |
| Breithorn: missing since 24 Aug 2001 fits in time, place only if lost on the ridge | Confirmed by my own notes (ice travel and melt calculation). That calculation was not in the repo. |

**Not reproducible from this repository alone**

- Everything that reads `data/raw/` (photos), `/data/glacier_work` (raw infrared lists, painted tests and their keys, work windows).
- The painted-body detection rates and the detector limits (models are here, test pictures are not).
- `scripts/aletsch/*`: temporary paths are written into them.
- `work/zones/*.pkl`, `work/**/evolue_*.npz`: not in the repo, they must be calculated again.

On this machine the original work folder still exists, so the raw lists and the test keys can be used in phase 4.

**Data limits found**

- The ETH thickness maps exist here only for the Gorner and the Aletsch. Their server is blocked by this session's network settings. Replacement: the radar profiles in `data/glamos/icethickness_2020_r2020.zip` (273 files, Corbassière, Morteratsch, Theodul, Tsanfleuron and most others included), from which a thickness map can be made and tested against the two ETH maps.
- Speeds for the whole Alps: ITS_LIVE v2 (120 m), reachable. Heights: DHM25 (about 1980) in the repo, swissALTI3D (2019, 2024) reachable.
- Free disk: 7.4 GB, less than the 20 GB download cap. Photos are read in windows and not stored.
