"""Where will the red object of the Obers Ischmeer be in August 2027?  Three measured positions, then the last direction with a speed that keeps falling as it did, or stays, or falls faster.  python -m case_search.plan.obers"""
import json
from pathlib import Path
import numpy as np
P = [(2023.633, 2650188.7, 1159073.3), (2024.642, 2650174.7, 1159123.4), (2025.715, 2650162.8, 1159163.6)]      # day, E, N, measured on the photos (sites of the strict check)
r = np.random.default_rng(0); n = 40000; T = np.array([q[0] for q in P]); X = np.array([q[1:] for q in P]); Z = X[None] + r.normal(0, .5, (n, 3, 2)); v1 = (Z[:, 1] - Z[:, 0]) / (T[1] - T[0]); v2 = (Z[:, 2] - Z[:, 1]) / (T[2] - T[1]); s1, s2 = np.hypot(*v1.T), np.hypot(*v2.T)
k = (s2 / s1) ** (1 / ((T[2] - T[0]) / 2)); g = k ** r.uniform(0, 2, n)      # yearly speed factor: 0 = speed stays, 1 = keeps falling as measured, 2 = falls twice as fast (range judged)
a0 = np.arctan2(v2[:, 1], v2[:, 0]); turn = a0 - np.arctan2(v1[:, 1], v1[:, 0]); D = {}
for name, day in (("2027-08-15", 2027.621), ("2026-08-15", 2026.621)):
    t = np.linspace(0, day - T[2], 60); h = t[1]; p = Z[:, 2].copy()
    for q in t[1:]: a = a0 + turn * np.minimum(q, 1) * r.uniform(0, 1, n) * 0 + r.normal(0, .10, n) * 0 + turn * .5 * q; s = s2 * g ** (q + (T[2] - T[1]) / 2); p += h * s[:, None] * np.c_[np.cos(a), np.sin(a)]
    p += r.normal(0, 4, (n, 2)); c = np.median(p, 0); d = np.hypot(*(p - c).T); D[name] = dict(E=round(float(c[0]), 0), N=round(float(c[1]), 0), radius_50_m=round(float(np.percentile(d, 50)), 0), radius_90_m=round(float(np.percentile(d, 90)), 0))
D["speeds_m_per_year"] = [round(float(np.median(s1)), 1), round(float(np.median(s2)), 1)]; print(json.dumps(D)); json.dump(D, open(Path(__file__).parent / "obers_ischmeer.json", "w"), indent=1)
