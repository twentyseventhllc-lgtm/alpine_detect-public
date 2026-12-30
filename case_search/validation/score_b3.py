"""B3 = the ice flow of IGM 3.2.0 (Python 3.11, own environment, package defaults, no setting chosen on a find) put into the same tracker, falls, melt and errors as B2, so that only the ice flow differs.  IGM's own particle module is not used: it knows no falls, no melt-out day and no model errors, and would not be comparable.
Same score, same two settings (chosen_settings.json).   python -m case_search.validation.score_b3 FOLDER   (FOLDER with igm_AREA.npz)"""
import json, os, sys
from pathlib import Path
from ..flow import model, track
from . import score
src = Path(sys.argv[1]); D = score.OUT.parent / "case_search_igm"; D.mkdir(exist_ok=True)
for p in score.OUT.glob("*.npz"):
    if not p.name.startswith("evolue_") and not (D / p.name).exists(): os.symlink(p, D / p.name)
for p in score.OUT.iterdir():
    if p.suffix != ".npz" and not (D / p.name).exists(): os.symlink(p, D / p.name)
for p in src.glob("igm_*.npz"):
    q = D / ("evolue_" + p.name[4:])
    if not q.exists(): os.symlink(p, q)
for m in (score, model, track):
    if hasattr(m, "OUT"): m.OUT = D
R = []
for c in json.load(open(score.V / "split.json"))["heldout"]: r = [dict(q, method="B3") for q in score.one(c, ["B2"]) if q["method"] == "B2"]; R += r; print(c, [round(q["share"], 3) for q in r if q["tau"] is None and q["wide"] == 1000], flush=True)
json.dump(R, open(score.V / "results_heldout_b3.json", "w"), indent=0)
