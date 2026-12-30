"""The choice allowed by RULES.md: one widening and one time limit, from the tuning cases only.  Writes chosen_settings.json.  python -m case_search.validation.choose"""
import json
from pathlib import Path
import numpy as np
V = Path(__file__).parent; R = [r for r in json.load(open(V / "results_tuning.json")) if r["method"] != "B0"]; key = lambda r: (r["tau"], r["wide"])
S = {k: float(np.mean([np.log(max(r["share"], .001)) for r in R if key(r) == k])) for k in {key(r) for r in R}}; best = min(S.values())
near5 = [k for k in S if S[k] <= best * .95]; near5b = [k for k in S if S[k] <= best + np.log(1.05)]      # "within 5 %" read as 5 % of the mean log, and as 5 % of the mean share
pick = lambda q: max(q, key=lambda k: (k[1], k[0] or 1e9)); a, b = pick(near5), pick(near5b)
for k in sorted(S, key=S.get): print(k, round(S[k], 3), round(float(np.exp(S[k])), 4), "*" if k in near5 else "", "+" if k in near5b else "")
n = {}; [n.setdefault(r["method"], set()).add(r["case"]) for r in R]
json.dump(dict(tau=a[0], wide=a[1], same_with_the_other_reading_of_5_percent=a == b, other_reading=b, mean_log_share=S[a], best=best, cases_per_method={k: sorted(v) for k, v in n.items()}), open(V / "chosen_settings.json", "w"), indent=1); print(open(V / "chosen_settings.json").read())
