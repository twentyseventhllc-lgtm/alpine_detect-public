# alpine_detect

Predicting where and when a glacier gives back people and equipment lost on it, following the method of Jouvet and Funk (2014). The main test area is the Gorner glacier above Zermatt. The first part of the project detects small objects in swisstopo aerial photos.

Most notes are in French. Start here:

- `REPORT.md`: full report
- `docs/modele_gorner.md`: the Gorner ice-flow model and its limits
- `docs/aletsch_cause.md`: the test on the 1926 Aletsch case
- `docs/surface_mobile.md`: latest work, a glacier whose surface changes with the ice flow
- `docs/zones_gorner_erreur.md`: the search map and its error

Labels and photo readings were made by AI agents. They are not ground truth. The search map has not been tested on a real Gorner find.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run commands from this folder with `PYTHONPATH=.`.

## Not in this repository

- `data/raw/`: raw swisstopo photos (2.5 GB). Download them again with `python -m alpdet.tiles --tiles 2623-2627x1091-1094 --years 2017,2020,2023`.
- The research papers: `docs/papers/INDEX.md` lists them by title, with a DOI for some.
- `work/tiles/`: rebuilt by `run_pipeline.py`.
- `work/zones/*.pkl`: rebuilt by `python -m alpdet.flow.zones calcul`.

## Sources

The data belongs to its providers. Check their terms and cite them if you reuse it.

- Federal Office of Topography swisstopo: SWISSIMAGE photos, swissALTI3D, DHM25
- ETH Zurich: ice thickness (Grab et al. 2021, SwissGlacierThickness-R2020); TanDEM-X speeds (Leinss and Bernhard 2021)
- GLAMOS: snow, melt, volume change, ice speed and glacier outlines. The outline files include their own citation text.
- Mannerfelt et al. 2022: 1931 ice surface, doi 10.5194/tc-16-3249-2022
- Renaud 1952, Journal of Glaciology 2(11): melt and speed readings from 1948 to 1950, digitised by an AI
