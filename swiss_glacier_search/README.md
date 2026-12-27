# Searching Swiss glaciers for missing people on aerial photos

A computer search of the open swisstopo aerial photos (glacier flights 2012-2026 and the countrywide photos) for human remains, clothing and gear on and beside the Swiss glaciers. State: 27 December 2026.

**Result: no human remains were found and proven.** What is left is a list of 153 unexplained places. Most of them are probably lost gear, ski-area material, stones or living climbers. Every percentage here is a judgement made from photos, not a measurement.

## The places that matter most

| Place | LV95 (E / N) | What the photo shows | Human remains | Belongings or gear |
|---|---|---|---|---|
| Breithorngletscher, Zermatt (VS), 2,667 m | 2624977 / 1089825 | At least eight red man-made pieces on one band of ice, photos of 2023-2025, none in August 2021 | 5-25 % | very likely |
| Obers Ischmeer, Grindelwald (BE), 2,287 m | 2650163 / 1159164 (Sept 2025) | One crimson thing that travels with the ice, on photos of 2022, 2023, 2024 and 2025. Expected near 2650145 / 1159220 in August 2027 | 4-6 % | most likely a lost pack or jacket |
| Matterhorn, below the east face (VS), 3,174 m | 2618143 / 1091733 | Red thing with a light-blue patch, countrywide photo of 2023 | 12 % | 61 % |
| Glacier de Saleinaz (VS), 2,054 m | 2571609 / 1092431 (Aug 2021) | Vivid blue thing that came out of the glacier tongue in 2020-21 | 10 % | 75 % |
| Griesgletscher (VS), 2,971 m | 2667653 / 1143435 | Brown-red and dark navy piece side by side, September 2025 only | 7-14 % | 10-21 % of a missing person, otherwise from living people |

- **Triftgletscher above Saas-Grund (VS), 2642839 / 1109485:** the search marked a small group of coloured pieces on the photos of 6 September 2025. In July 2026 a hiker reported the remains of two climbers, missing since 1992, on this glacier. The camera position of the photo the police released fits the marked group to about 20 m. It is very likely the same place, but that is not proven, and nobody understood what the marked group meant before the find was in the news.
- **Lagginhorn (VS), 2642871 / 1111515:** a person lying on the ground on 23 August 2024 at about 12:30, not there on any other flight. Most likely a climber resting (about 88 %), with a chance of about 7 % that the person was injured or dead. No accident report for that day was found.

All places with coordinates, photo date, description and one picture each: [`places/open_places.csv`](places/open_places.csv). For maps: [`places/open_places.kml`](places/open_places.kml) and [`places/open_places.geojson`](places/open_places.geojson).

**Please do not go looking on your own.** These places lie among crevasses and under falling rock and ice. Anyone who finds remains or belongings should leave them where they are and call the cantonal police (117). The ice moves, so most things are no longer where the photo shows them.

## How good the search is

- Nearly all glacier ice (about 1,300 of 1,346 km2, with a 60 m margin) was looked at at least once by at least one method. About 895 km2 of that was seen only on countrywide photos with 25 cm of real detail.
- Infrared photos cover only about 250 km2. They matter most: the group on the Triftgletscher showed up in infrared only.
- Tests with painted bodies: on 10 cm photos the detector finds about 60 % of whole bodies, 44 % of half-covered ones, 39 % of bundles and 29 % of torn remains. On 25 cm photos it finds about 4 in 10. Remains under snow, debris or in deep shade cannot be found at all.
- So a glacier without a mark is **not** a glacier without remains.

## Not finished

- 1,665 squares (43 km2) of the countrywide photos, see `coverage/countrywide_not_searched_yet.csv`.
- About 1,460 of the 17,191 spots of the countrywide list, and the colour scan of 2023 (stopped at 4,572 of 8,115 squares, last part of its list not looked at). The colour scan of 2018-2021 was never run.
- A second look at 880 km2 on photos of other years.
- A close look where people are known to be missing, first the Rottal couloir on the west side of the Jungfrau.

## What is in the folders

| Folder | Content |
|---|---|
| `places/` | the open places (table, KML, GeoJSON), one picture per place and some larger pictures |
| `reviewed/` | every spot that was checked closely, with the verdict |
| `raw_lists/` | everything the detectors marked, before any review |
| `coverage/` | which 200 m squares were searched on which photo |
| `reports/`, `notes/` | detailed checks of single places and the work log |
| `missing_persons/` | known cases and known finds, without names |
| `models/`, `code/` | the two detectors and the programs |

**Left out on purpose:** names of missing people and links that contain names, press and police photos, the photos themselves (free at swisstopo), the full infrared lists (390 MB) and all painted test bodies.

## Sources

Aerial photos, height models, map names: © swisstopo. Weather-balloon tracks used to explain some red things: SondeHub. The checks were made with AI help and were not confirmed by anyone on site.
