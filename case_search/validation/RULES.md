# Rules of the test (written and committed before the first result; never changed afterwards)

**Question.** Given only the loss map and the day of the find, does the method put the real find in a small, correct zone?

## Blindness
- Loss maps (`loss/*.json`) were drawn by helpers who saw only what was known before the find. Find points (`case_search/private/find_points.json`) were placed by another helper who saw only the find reports. Neither saw the other half.
- I (who runs the test) have read about most of these finds before. So the program, its errors and its settings are fixed here, before any loss map was run against any find. The tuning list below is the only place where settings may be chosen.
- The scoring program was tested only with invented finds (`closure.py`: the 80 % zone held them in 76 to 87 % of the cases).
- `hashes.txt` holds the SHA-256 sums of all loss maps, of the find points and of the programs at the moment of this commit.

## Cases
19 past finds were worked up. Six are not used, for reasons fixed before the first run:
- P05, P06, P08: loss grade D (only a region known; the helper also remembered roughly where they were found).
- MOR1963 and CLA1963: the find place is not known well enough. For MOR1963 the police give the distance (3.5 km); the predicted distance is compared with it, but this does not count in the score.
- HUF1929: the dead person is not identified, the link is only a press theory.

13 are used: loss grade A, B or C and a find place with an error (one standard deviation) below about 1000 m.
- ALE1926 is tuning, because the old model was already developed on it. The other 12 are sorted by the SHA-256 of their id; the first quarter (3) goes to tuning, 9 are held out. List: `split.json`.
- Two of the 13 are aircraft wrecks (loss place known exactly). The result is also given without them, and without P02 and P09, whose find places are weak.
- The helpers who drew the loss maps said for ALE1926, GAU1946, JFF1968, WEN1974, P01, P02 and P03 that they dimly remembered the find. They drew the maps from the loss texts only, but this cannot be proved.

## Methods
| | What it is |
|---|---|
| B0 | every place of the melt zone equally likely (10-year mean balance below zero, plus ground the ice has left) |
| B1 | flow lines from measured speeds (ITS_LIVE satellite map, 120 m, scaled through time with the ice thickness) plus melt |
| B1m | the same, but speeds from the discharge that carries away exactly what the snow brings, divided by the radar-based thickness. Added because ITS_LIVE was found to be far too slow on small glaciers (0.05 to 0.5 of the measured stakes), before any find was looked at |
| B2 | `alpdet/flow/evolue.py`, the glacier with a moving surface; sliding set once per glacier to the median speed of B1m. Its runs are slow; it is judged on the cases whose run is finished |
| B3 | IGM, only if B1, B1m and B2 all fail |

All use the same loss points (24,000), the same melt and the same 300 random draws of the model errors: speed x/÷ 1.35 for a whole glacier and x/÷ 1.42 locally, direction 9 degrees, balance 0.4 m a year, thickness x/÷ 1.35. Falls run down the height model with friction 0.45 to 0.8 and drag (avalanches 0.3 to 0.5), values from the literature on snow avalanches and sliding bodies as I know them, not fitted here. These errors come from stakes, satellite speeds and the ETH thickness maps, not from finds.

## Score
- Area = ice of 1973 (plus 100 m) of every glacier that holds at least 2 % of the loss map or of any method's positions.
- **Share** = part of that area with a higher probability than the find place, averaged over the error of the find place. Ties count half. 0 % is perfect, 50 % is no better than chance.
- **Zones:** the smallest areas holding 50 % and 80 % of the probability; is the find inside?
- **Year:** share of the simulated bodies that came to the surface for the first time before the find (10 to 90 % = agrees), and the middle of that year for those that end near the find.

## What may be chosen on the tuning cases
Only two numbers, the same for all cases and methods: the widening of the map (0, 250, 500 or 1000 m) and how long exposed remains stay findable (no limit, 10 or 3 years). Chosen: the pair with the lowest mean log(share), averaged over the tuning cases and over the methods B1, B1m and B2 (shares below 0.1 % count as 0.1 %); if several pairs are within 5 % of the best, the widest map and then the longest time.

## Pass or fail, on the held-out cases only
1. median share at most 10 %;
2. lower share than B0, and than the simpler methods, in more than half of the cases;
3. find inside the 80 % zone in at least 60 % of the cases.

A more complex method is used only if it beats the simpler one in more than half of the held-out cases **and** has the lower median share. All three points must hold for "passed". Intervals: 90 % bootstrap for the median, 90 % Clopper-Pearson for counts.

If nothing passes: no more tuning. The zones are widened until they hold the finds at the stated rate, and the work goes on with these wider zones and says so.

## Known biases
- Only found remains are known. They lie more often near paths, huts and lifts, and where helicopters look. The method cannot be tested on remains nobody found.
- The cases share glaciers, data and errors, so they are not fully independent. With so few cases, all intervals are wide.
- The find places are mostly read from words and photos; their error is part of the score.
