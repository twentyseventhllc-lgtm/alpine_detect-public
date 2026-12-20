"""Aletsch avec une surface qui évolue (evolue.py), 1926-2012, comme dans l'article.

Départ : surface de 1926 (aletsch.geom). Réglage principal : 10 ans de détente avec les bilans de 1916-1926, puis 1926-2012.
Aucune vitesse mesurée, aucun trajet, n'entrent dans le calcul. A et c viennent de cas.json (calés avant, sur trois vitesses).
python -m alpdet.flow.aletsch_evolue champs | controle | trajets
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from scipy import ndimage as ndi

from . import aletsch as L, aletsch_suivi as S
from .aletsch_cale import BAS, HAUT, P3, v_at
from .evolue import avance

GARDE = (1926.2, 1930, 1935, 1940, 1945, 1950, 1955, 1960, 1965, 1970, 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2009, 2012.5)


def job(a):
    torch.set_num_threads(1); nom, (A, c, kf, hf), det, dt = a; t = time.time(); s, H = L.geom(1926.2, kf=kf, hf=hf); lit = s - H; m = H > 0; C = np.where(lit < L.ZL, c ** (-1 / 3) if c > 0 else np.inf, np.inf)
    H, U, G, q = avance(lit, H, 1926.2 - det, 2012.5, dt, L.DX, A, C, L.balance, m, garde=GARDE); T = sorted(G)
    np.savez_compressed(S.DIR / f"evolue_{nom}.npz", A=A, c=c, t=T, s=np.stack([G[k][0] for k in T]).astype(np.float32), H=np.stack([G[k][1] for k in T]).astype(np.float32), U=np.stack([G[k][2] for k in T]).astype(np.float32), bilan=np.array([q["apport"], q["ecretage"], q["dV"]]))
    return nom, time.time() - t, q


def lire(nom): z = np.load(S.DIR / f"evolue_{nom}.npz"); return [(float(t), z["s"][i].astype(float), z["H"][i].astype(float), z["U"][i].astype(float)) for i, t in enumerate(z["t"])]


def controle(nom):
    from .aletsch_masse import controle as sat
    O = lire(nom); G = L.base(); pr = lambda t: O[int(np.argmin([abs(o[0] - t) for o in O]))]; V = {o[0]: o[2].sum() * 2500 / 1e9 for o in O}; mes = lambda t: L.geom(t)[1].sum() * 2500 / 1e9
    print(f"\n== {nom}\n volume km3 (modèle / géométrie mesurée) : " + "  ".join(f"{t:.0f} {pr(t)[2].sum() * 2500 / 1e9:.1f}/{mes(t):.1f}" for t in (1926.2, 1960, 1980, 2000, 2009)))
    for t in (1980, 2012.5):
        s, H = L.geom(t); d = (pr(t)[1] - s)[G["m17"] & (H > 0)]; print(f" surface {t:.0f} contre géométrie mesurée : biais {d.mean():+.0f} m, médiane {np.median(d):+.0f}, RMS {np.sqrt((d ** 2).mean()):.0f}")
    print(" vitesses, modèle 1950-80 : haut", round(np.mean([v_at(o[3], *HAUT[:2]) for o in O if 1950 <= o[0] <= 1980])), "(mesuré 199), bas", round(np.mean([v_at(o[3], *BAS[:2]) for o in O if 1950 <= o[0] <= 1980])), "(114) ; P3 vers 2009", round(v_at(pr(2009)[3], *P3)), "(33,5)")
    for b, r in sat(O[-1][3], O[-1][1], O[-1][2]).items(): print(f"  satellite {b:15s}", r)


if __name__ == "__main__":
    cas = json.load(open(S.DIR / "cas.json")); J = [(n, v, 10, .25) for n, v in cas.items()] + [("direct", cas["retenu"], 0, .25), ("pas_fin", cas["retenu"], 10, .125)]
    if sys.argv[1] == "champs":
        with ProcessPoolExecutor(12) as ex:
            for f in as_completed([ex.submit(job, a) for a in J]): n, d, q = f.result(); print(f"{n:8s} {d / 60:.0f} min ; apport {q['apport'] / 1e9:+.2f} km3, écrêtage {q['ecretage'] / 1e9:.3f}, variation {q['dV'] / 1e9:+.2f}", flush=True)
    if sys.argv[1] == "controle":
        for n in sys.argv[2:] or ["retenu"]: controle(n)
    if sys.argv[1] == "trajets":
        from .track import Field
        R = {}
        for n, *_ in J:
            try: O = lire(n)
            except FileNotFoundError: continue
            kf = cas.get(n, cas["retenu"]); F = Field(O, dx=L.DX, e0=L.E0, n1=L.N1, bal=L.balance); r = S.resume(S.remonte(F)); R[n] = r
            print(f"{n:8s} écart {r['dist']:5.0f} m (long {r['le_long']:+5.0f}, travers {r['travers']:+5.0f}) fin {r['fin']:.0f}  sous la surface {r['dts']:3.0f} m  long. {r['longueur'] / 1000:.1f} km  prof. max {r['prof_max']:.0f} m")
        json.dump(R, open(S.DIR / "evolue_trajets.json", "w"), indent=1)
