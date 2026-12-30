"""B2: the glacier with a moving surface (alpdet/flow/evolue.py, unchanged) for one area. Needs torch.  python -m case_search.flow.b2_run AREA [dt] [hours]
Sliding is set once, before any track, so that the speeds on the ice of about 1980 have the median of the mass-conserving speeds B1m; no find is used."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from alpdet.flow.evolue import avance
from alpdet.flow.solver import solve

OUT = Path(__file__).resolve().parents[2] / "work" / "case_search"; A = 90.; torch.set_num_threads(1)


def run(area, dt=.5):
    t = time.time(); g = dict(np.load(OUT / f"b2in_{area}.npz")); full = g["mask"].shape; ice = g["mask"] | (g["H0"] > 0); r, k = np.where(ice.any(1))[0], np.where(ice.any(0))[0]; r0, r1, k0, k1 = max(r[0] - 3, 0), r[-1] + 4, max(k[0] - 3, 0), k[-1] + 4; z24 = g["z24"].copy()
    for q in g:
        if g[q].shape == full: g[q] = g[q][r0:r1, k0:k1]
    H80, z80 = g["H80"], g["z80"]; ref = g["us80"]; w = (H80 > 25) & (ref > 5); best = None; log = []
    for c in (0, 2000, 6000, 15000, 40000):
        U, q = solve(z80, H80, A, np.full(H80.shape, c ** (-1 / 3) if c else np.inf), 50., iters=500); v = np.hypot(U[0] + U[2], U[1] + U[3]); r = float(np.median(v[w]) / np.median(ref[w])); log.append((c, round(r, 2)))
        if best is None or abs(np.log(r)) < abs(np.log(best[1])): best = (c, r)
        if r > 1.3: break
    c = best[0]; print(area, "sliding tried (value, median speed / B1m):", log, "taken", c, f"{time.time() - t:.0f} s", flush=True)
    P, sh, y0, zg = g["P"], g["sh"], int(g["y0"]), g["zg"]
    def bal(s, t):
        k = min(max(int(np.ceil(t)) - y0, 0), len(P) - 1); u = np.clip((s - zg[0]) / 50, 0, len(zg) - 1.001); i = u.astype(int); f = u - i; return P[k, i] * (1 - f) + P[k, i + 1] * f + sh
    t0 = float(g["t0"]); keep = np.r_[np.arange(np.ceil(t0 / 5) * 5, 2026, 5.), 2027.] if t0 < 2020 else [2027.]; keep = np.unique(np.r_[t0 + .01, keep, float(g["t80"]), float(g["t24"])]); bed = g["z0"] - g["H0"]
    H, U, G, q = avance(np.where(g["mask"], g["bed"], bed), g["H0"], t0, 2027., dt, 50., A, np.full(H80.shape, c ** (-1 / 3) if c else np.inf), bal, g["mask"], garde=keep, iters=20, relance=200); T = sorted(G)
    np.savez_compressed(OUT / f"evolue_{area}.npz", c=c, t=T, box=[r0, r1, k0, k1], s=np.stack([G[k][0] for k in T]).astype(np.float32), H=np.stack([G[k][1] for k in T]).astype(np.float32), U=np.stack([G[k][2] for k in T]).astype(np.float32))
    near = lambda v: G[min(T, key=lambda k: abs(k - v))]; vol = lambda h: h.sum() * 2500 / 1e9; u = near(2020)[2]; v = np.hypot(u[0] + u[2], u[1] + u[3]); f = g["fast"] & (near(2020)[1] > 5)
    res = dict(area=area, minutes=round((time.time() - t) / 60, 1), sliding=c, volume_1980=[round(vol(near(float(g["t80"]))[1]), 3), round(vol(H80), 3)], volume_now=[round(vol(near(float(g["t24"]))[1]), 3), round(vol(g["H24"]), 3)], surface_now_rms=round(float(np.sqrt(np.mean((near(float(g["t24"]))[0] - g["z24"])[g["H24"] > 5] ** 2))), 1), speed_vs_satellite=round(float(np.median(v[f] / g["its"][f])), 2) if f.sum() > 30 else None); print(json.dumps(res), flush=True); open(OUT / "b2_checks.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__": run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else .5)
