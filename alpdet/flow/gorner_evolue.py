"""Gorner avec une surface qui évolue (evolue.py) et la neige et la fonte du Gorner (gorner_bilan.py), 1982-2050.

Frottement en amont : méthode de friction.py, refaite avec le nouveau bilan. Langue : A = 100, C = 0,13 comme avant.
Après 2023 : bilan de 2015-2023 gardé constant. Hypothèse, pas prévision.
python -m alpdet.flow.gorner_evolue champs | controle
"""
import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from scipy import ndimage as ndi

from . import data as D, stakes2004 as S
from .evolue import avance
from .friction import A0, invert
from .gorner_bilan import SCEN, bilan
from .history import geom
from .solver import surface

W = D.ROOT / "work/zones"; GARDE = (1982.7, 1985, 1988, 1991, 1994, 1997, 2000, 2004.2, 2008, 2012, 2015.7, 2019.15, 2022.15, 2023, 2026, 2030, 2035, 2040, 2045, 2050)


def job(a):
    nom, fin, det = a; t = time.time(); torch.set_num_threads(1); b = functools.partial(bilan, nom=nom); f = invert((0., A0, 12, b)); s, H = geom(1982.7); lit = s - H
    H, U, G, q = avance(lit, H, 1982.7 - det, fin, .25, D.DX, A0, f["C"], b, H > 0, garde=[g for g in GARDE if g <= fin]); T = sorted(G); suf = "" if not det else "_detente"
    np.savez_compressed(W / f"evolue_{nom}{suf}.npz", C=f["C"], t=T, s=np.stack([G[k][0] for k in T]).astype(np.float32), H=np.stack([G[k][1] for k in T]).astype(np.float32), U=np.stack([G[k][2] for k in T]).astype(np.float32)); return nom + suf, (time.time() - t) / 60, q, f


def lire(nom): z = np.load(W / f"evolue_{nom}.npz"); return [(float(t), z["s"][i].astype(float), z["H"][i].astype(float), z["U"][i].astype(float)) for i, t in enumerate(z["t"])]


def balises(U): u, v = surface(U); ij = [(D.N1 - S.NO) / D.DX - .5, (S.E - D.E0) / D.DX - .5]; return ndi.map_coordinates(u, ij, order=1) + 1j * ndi.map_coordinates(v, ij, order=1), S.U + 1j * S.V


def controle(nom):
    from .tune import observed
    O = {o[0]: o for o in lire(nom)}; R = {}
    for p, t in (("2017-2020", 2019.15), ("2020-2023", 2022.15)):
        a, b, k = observed(p); o = a + 1j * b; u, v = surface(O[t][3]); m = u + 1j * v; k = k & (np.abs(m) > 0) & (np.abs(o) > 3); an = np.degrees(np.angle(m[k] / o[k])); R[p] = dict(n=int(k.sum()), fois=float(np.median(np.abs(m[k]) / np.abs(o[k]))), angle=float(np.median(np.abs(an))), biais=float(np.median(an)), rmse=float(np.sqrt(np.mean(np.abs(m[k] - o[k]) ** 2))))
    m, o = balises(O[2004.2][3]); an = np.degrees(np.angle(m / o)); k = np.arange(len(o)) < 15; R["balises"] = dict(angle=float(np.median(np.abs(an[k]))), biais=float(np.median(an[k])), rmse=float(np.sqrt(np.mean((np.abs(m) - np.abs(o))[k] ** 2)))); R["grenz"] = dict(v=float(abs(m[-1])), mes=float(abs(o[-1])), angle=float(an[-1]))
    for t in (2004.2, 2015.7, 2023.0): s, H = geom(t); e = (O[t][1] - s)[H > 5]; R[f"surface{t:.0f}"] = dict(volume=float(O[t][2].sum() / H.sum() - 1), biais=float(e.mean()), rms=float(np.sqrt((e ** 2).mean())))
    v = R["surface2023"]; T = {"langue vitesse": all(.75 <= R[p]["fois"] <= 1.33 for p in ("2017-2020", "2020-2023")), "langue direction": all(R[p]["angle"] <= 8 for p in ("2017-2020", "2020-2023")), "balises direction": R["balises"]["angle"] <= 8, "balises vitesse": R["balises"]["rmse"] <= 8, "Grenz": .6 <= R["grenz"]["v"] / R["grenz"]["mes"] <= 1.6, "volume": abs(v["volume"]) <= .07, "surface": v["rms"] <= 35}
    print(f"\n== {nom} : {'PASSE' if all(T.values()) else 'ÉCHOUE'} | raté : {[n for n, x in T.items() if not x]}"); [print("  ", n, {a: round(b, 2) for a, b in r.items()}) for n, r in R.items()]; return R, T


if __name__ == "__main__":
    if sys.argv[1] == "champs":
        J = [(n, 2050., 0.) for n in SCEN] + [("central", 2050., 10.)]
        with ProcessPoolExecutor(5) as ex:
            for f in as_completed([ex.submit(job, a) for a in J]): n, d, q, g = f.result(); print(f"{n} {d:.0f} min, apport {q['apport'] / 1e9:+.2f} km3, écrêtage {q['ecretage'] / 1e9:.3f} ; frottement Grenz {np.round(g['c'][0], 2).tolist()} flux modèle {np.round(g['Qm'][0], 1).tolist()} exigé {np.round(g['Qb'][0], 1).tolist()}", flush=True)
    if sys.argv[1] == "controle": [controle(n) for n in sys.argv[2:] or SCEN]


def champ(nom):
    from .track import Field
    return Field(lire(nom), bal=functools.partial(bilan, nom=nom))


def perte(a):
    """Mêmes pertes que zones.job (1983-2024, au-dessus de 2900 m, crevasse de 20 m), glacier à surface mobile."""
    import pandas as pd
    from .incertain import devie
    from .track import track
    nom, g, f = a; F = champ(nom); F = devie(F, 5000 + g, f, f) if f else F; L = []; X, Y = np.meshgrid(D.X[::2], D.Y[::2]); X, Y = X.ravel(), Y.ravel(); ete = lambda e, n, t: bilan(F.at(e, n, t)[0], 2022., nom) < 0
    for y in range(1983, 2025):
        t0 = y + .6; q = F.at(X, Y, t0); k = (q[1] > 25) & (q[0] > 2900); e, n, z0 = X[k], Y[k], q[0][k]; r = track(F, e, n, np.full(e.shape, 20.), t0, 2030.5, dt=.5); z1 = F.at(r["E"], r["N"], 2028.)[0]; k = r["sorti"] & (r["t"] >= 2025.5) & ete(r["E"], r["N"], 2028.)
        L.append(pd.DataFrame(dict(perdu=y, E0=e[k], N0=n[k], z0=z0[k], E1=r["E"][k], N1=r["N"][k], z1=z1[k], sortie=r["t"][k])))
    q = F.at(X, Y, 1990.6); k = (q[1] > 25) & (q[0] > 2900); e, n, z0 = X[k], Y[k], q[0][k]; r = track(F, e, n, np.full(e.shape, 20.), 1990.6, 2050., dt=.5); P = pd.DataFrame(dict(E0=e, N0=n, z0=z0, E1=r["E"], N1=r["N"], sortie=np.where(r["sorti"] & ete(r["E"], r["N"], 2030.), r["t"], np.nan)))
    i = list(SCEN).index(nom); return pd.concat(L).assign(scenario=i, tirage=g, f=f), P.assign(scenario=i, tirage=g, f=f)


if __name__ == "__main__" and sys.argv[1] == "sorties":
    import pandas as pd
    J = [(n, 0, 0) for n in SCEN] + [("central", g, 1) for g in range(1, 13)]
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(perte, J))
    for j, n in ((0, "sorties_evolue"), (1, "perte1990_evolue")): pd.concat([r[j] for r in R]).reset_index(drop=True).to_pickle(W / f"{n}.pkl")
