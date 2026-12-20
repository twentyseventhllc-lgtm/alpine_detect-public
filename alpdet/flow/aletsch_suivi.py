"""Cas de l'Aletsch : on part du lieu de la découverte (27 juin 2012) et on remonte le temps jusqu'au 4 mars 1926.

Méthode de Jouvet et Funk (2014) : même équation dx/dt = u(x, t), résolue à rebours (Runge-Kutta 4), avec notre modèle plus simple.
Usage : python -m alpdet.flow.aletsch_suivi champs   (calcule les vitesses 1926-2012 pour les couples A, c retenus)
        python -m alpdet.flow.aletsch_suivi trajets  (remonte le temps et compare à l'article)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import aletsch as L
from .aletsch_cale import run
from .track import Field, track

TIMES = (1926.2, 1940.0, 1957.7, 1980.7, 1990.0, 1999.7, 2005.0, 2009.7, 2012.5)
DIR = L.ROOT / "work/aletsch"


def job(a):
    """Un cas = toutes les dates à la suite, chaque solution partant de la précédente."""
    torch.set_num_threads(1); n, (A, c, kf, hf) = a; U = None; S = []
    for t in TIMES: s, H, U, i = run(A, c, t, u0=U, iters=1500 if U is None else 600, kf=kf, hf=hf); S.append((s, H, U.astype(np.float32)))
    np.savez_compressed(DIR / f"champ_{n}.npz", A=A, c=c, kf=kf, hf=hf, t=TIMES, s=np.stack([q[0] for q in S]), H=np.stack([q[1] for q in S]), U=np.stack([q[2] for q in S])); return n


def cas():
    from .aletsch_cale import meilleur
    r, A, c, v = meilleur(); print("retenu", A, c, "écart relatif", round(r, 3), v); R = dict(retenu=(A, c, 1, 1))
    for a in (80, 120): q = meilleur(a); R[f"A{a}"] = (a, q[2], 1, 1); print("A imposé", q)
    q = meilleur(None, (1, 1, 0)); R["langue"] = (q[1], q[2], 1, 1); print("langue seule (critère de l'article)", q)
    R["article"] = (100, 23300, 1, 1); R["surf-"] = (A, c, .85, 1); R["surf+"] = (A, c, 1.15, 1); R["lit+"] = (A / 1.15 ** 4, c, 1, 1.15)
    R["lent"] = (60, 6000, 1, 1); R["rapide"] = (150, 23300, 1, 1); return R                    # deux couples volontairement non calés

def champ(nom, bal=L.balance, vf=1.0):
    z = np.load(DIR / f"champ_{nom}.npz"); return Field([(t, s.astype(float), H.astype(float), U.astype(float) * vf) for t, s, H, U in zip(z["t"], z["s"], z["H"], z["U"])], dx=L.DX, e0=L.E0, n1=L.N1, bal=bal)


def remonte(F, e=L.X2012[0], n=L.X2012[1], prof=0.0, t0=L.T1, t1=L.T0, dt=0.25):
    """Trajet à rebours depuis `prof` mètres sous la surface. Renvoie année, E, N, surface, altitude, lit, vitesse, distance."""
    r = track(F, np.atleast_1d(np.asarray(e, float)), np.atleast_1d(np.asarray(n, float)), prof, t0, t1, dt, keep=True); T = np.array([p[0] for p in r["trajet"]]); E, N, Z = (np.stack([p[i] for p in r["trajet"]]) for i in (1, 2, 3))
    q = np.stack([F.at(E[i], N[i], T[i]) for i in range(len(T))]); s, H = q[:, 0], q[:, 1]; pr = (1 - Z) * H
    d = np.hypot(np.diff(E, axis=0), np.diff(N, axis=0)); v = d / np.abs(np.diff(T))[:, None]
    return dict(t=T, E=E, N=N, zeta=Z, surface=s, H=H, prof=pr, z=s - pr, lit=s - H, v=np.vstack([v[:1], v]), long=d.sum(0), fin=r["t"], sorti=r["sorti"], prof_max=pr.max(0), t_max=T[pr.argmax(0)])


def ecart(r, i=0):
    """Écart au point de 1926 de l'article, décomposé le long et en travers de l'axe de son rectangle de confiance (1600 x 300 m)."""
    dE, dN = r["E"][-1, i] - L.X1926[0], r["N"][-1, i] - L.X1926[1]; a = np.array([1120.0, -670.0]); a /= np.hypot(*a); return float(np.hypot(dE, dN)), float(dE * a[0] + dN * a[1]), float(-dE * a[1] + dN * a[0])


if __name__ == "__main__" and sys.argv[1] == "champs":
    C = cas(); json.dump(C, open(DIR / "cas.json", "w"), indent=1)
    with ProcessPoolExecutor(len(C)) as ex:
        for n in ex.map(job, C.items()): print("fini", n, flush=True)


def resume(r, i=0):
    d, a, t = ecart(r, i); k = -1 if not r["sorti"][i] else int(np.searchsorted(-r["t"], -r["fin"][i]))
    return dict(E=float(r["E"][-1, i]), N=float(r["N"][-1, i]), z=float(r["z"][-1, i]), dts=float(r["prof"][-1, i]), fin=float(r["fin"][i]), surface_avant_1926=bool(r["sorti"][i]), dist=d, le_long=a, travers=t, longueur=float(r["long"][i]), prof_max=float(r["prof_max"][i]), an_prof_max=float(r["t_max"][i]), v_moy=float(r["long"][i] / (L.T1 - r["fin"][i])))


def trajets():
    C = json.load(open(DIR / "cas.json")); R, T = {}, {}; fmt = lambda n, q: print(f"{n:22s} fin {q['fin']:7.1f}  E {q['E']:.0f} N {q['N']:.0f}  écart {q['dist']:5.0f} m (long {q['le_long']:+5.0f}, travers {q['travers']:+4.0f})  sous la surface {q['dts']:4.0f} m  long. {q['longueur'] / 1000:4.1f} km  prof. max {q['prof_max']:3.0f} m en {q['an_prof_max']:.0f}")
    def un(nom, F, **k): r = remonte(F, **k); R[nom] = resume(r); T[nom] = r; fmt(nom, R[nom])
    print("article : E 2639859 N 1148592, 26 m sous la surface, 10,5 km, prof. max 250 m vers 1980\n"); F = champ("retenu")
    un("retenu", F)
    for d in (2, 4, 8, 12): un(f"départ {d} m dessous", F, prof=d)
    u = np.array([44.0, -121.0]); u /= np.hypot(*u)                                # sens du trajet de l'article à l'arrivée
    for nom, (a, t) in {"15 m aval": (15, 0), "15 m amont": (-15, 0), "15 m gauche": (0, 15), "15 m droite": (0, -15)}.items(): un(f"départ {nom}", F, e=L.X2012[0] + a * u[0] - t * u[1], n=L.X2012[1] + a * u[1] + t * u[0])
    for b in (-.5, .5): un(f"bilan {b:+.1f} m/an", champ("retenu", bal=lambda z, t, b=b: L.balance(z, t, b)))
    F0 = champ("retenu", bal=lambda z, t: 0.0 * z)                                  # bilan nul : l'objet reste posé sur la glace
    for a in (2007, 2002, 1997): q = remonte(F0, t1=a + .49); un(f"sorti dès {a}", F, t0=a + .49, e=q["E"][-1], n=q["N"][-1])
    for n in C:
        if n != "retenu": un(n, champ(n))
    json.dump(R, open(DIR / "resultats.json", "w"), indent=1); np.savez_compressed(DIR / "trajets.npz", **{f"{n}|{k}": T[n][k] for n in T for k in ("t", "E", "N", "surface", "lit", "z", "v", "prof")})


if __name__ == "__main__" and sys.argv[1] == "trajets": trajets()


def champ_sat(nom="retenu", bal=L.balance, vitesse=True):
    """Champ du modèle corrigé par les vitesses satellite 2011-2019 : direction (et vitesse) ramenées à la mesure, même correction à toutes les dates.

    Correction prise à plus de 150 m du bord (fenêtre satellite d'environ 200 m) puis prolongée vers le bord."""
    from scipy import ndimage as ndi
    from .aletsch_sat import sat
    z = np.load(DIR / f"champ_{nom}.npz"); Z = sat(); U = z["U"].astype(float); H = z["H"][-1]; m = U[-1][0] + U[-1][2] + 1j * (U[-1][1] + U[-1][3]); o = Z["u"] + 1j * Z["v"]
    ok = (ndi.distance_transform_edt(H > 0) > 3) & (Z["n"] > 30) & np.isfinite(o) & (np.abs(o) > 10) & (np.abs(o) < 400) & (np.abs(m) > 10)
    q = np.where(ok, o / np.where(ok, m, 1), 0); w = ok.astype(float); lis = lambda a, s: ndi.gaussian_filter(a, s); lr, an = np.log(np.maximum(np.abs(q), 1e-6)) * ok, np.angle(q) * ok
    near, far = lis(w, 2), lis(w, 6); R, T = (np.where(near > .1, lis(a, 2) / np.maximum(near, 1e-6), np.where(far > 1e-3, lis(a, 6) / np.maximum(far, 1e-6), 0)) for a in (np.clip(lr, np.log(.25), np.log(2)), np.clip(an, -.7, .7)))
    k = np.exp(1j * T) * (np.exp(R) if vitesse else 1); S = []
    for t, s, h, u in zip(z["t"], z["s"], z["H"], U): b, d = (u[0] + 1j * u[1]) * k, (u[2] + 1j * u[3]) * k; S.append((t, s.astype(float), h.astype(float), np.stack([b.real, b.imag, d.real, d.imag])))
    return Field(S, dx=L.DX, e0=L.E0, n1=L.N1, bal=bal)
