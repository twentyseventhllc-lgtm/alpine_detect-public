"""ESSAI REJETÉ (docs/aletsch_cause.md) : langue 4 fois trop rapide, balises à 16-18 degrés. Ne pas utiliser ses zones.

Gorner avec conservation de la glace (masse.py). python -m alpdet.flow.gorner_masse controle | calcul | bilan

controle : contre les vitesses photo 2017-2020 et 2020-2023 (langue) et les 16 balises de 2003-2004, AVANT de refaire la carte.
calcul   : mêmes pertes, mêmes 4 scénarios x 12 tirages que zones.py, l'erreur étant suivie de la conservation.
"""
import functools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import data as D, stakes2004 as S
from .emerge import SHIFT, _b, starts
from .history import FILE
from .incertain import facteur
from .masse import conserve
from .track import Field, balance, track
from .zones import NT, W, dans, densite, ecarts, fouille, zone


def champs(i, graine=0, f=1.0, masse=True):
    z = np.load(FILE); t = z["t"]; s = z["s"].astype(float); H = z["H"].astype(float); O, I = [], []; k = facteur(s[len(t) // 2], H[len(t) // 2], D.DX, graine, f, f) if graine else 1.0
    for j in range(len(t)):
        U = z["U"][i, j].astype(float); b, d = (U[0] + 1j * U[1]) * k, (U[2] + 1j * U[3]) * k; U = np.stack([b.real, b.imag, d.real, d.imag])
        if masse:
            # pente du temps : intervalle qui suit la date (celui qui précède pour la dernière) ; le bilan est pris sur le même intervalle
            a, c = (j, j + 1) if j < len(t) - 1 else (j - 1, j); r = np.mean([balance(s[j], y, SHIFT[i]) for y in np.linspace(t[a], t[c], 7)], 0) - (s[c] - s[a]) / (t[c] - t[a]); U, q = conserve(H[j], U, r, D.DX); I.append((q, r))
        O.append((t[j], s[j], H[j], U))
    return O, I


def champ(i, graine=0, f=1.0, masse=True): return Field(champs(i, graine, f, masse)[0], bal=functools.partial(_b, SHIFT[i]))


def controle():
    from .solver import surface
    X, Y = np.meshgrid(D.X, D.Y); H0 = np.load(FILE)["H"][2]; lab, _ = ndi.label(H0 > 5); g = lab == np.argmax(np.bincount(lab[H0 > 5]))
    for i in range(4):
        A, B = champs(i, masse=False)[0], champs(i); print(f"\nscénario {i} (bilan {SHIFT[i]:+.1f}) | bouclage m/an", [round(float(q['bouclage'][np.argmax(np.bincount(ndi.label(h > 5)[0][h > 5])) - 1]), 2) for (q, _), (_, _, h, _) in zip(B[1], B[0])], "flux corrigé/modèle", [round(q["rapport"], 2) for q, _ in B[1]])
        for nom, O in (("origine", A), ("corrigé", B[0])):
            L = []
            for p, ta in (("2017-2020", 2019.15), ("2020-2023", 2022.15)):
                V = D.speeds(p); o = V["u"] + 1j * V["v"]; w = (ta - O[2][0]) / (O[3][0] - O[2][0]); u, v = surface((1 - w) * O[2][3] + w * O[3][3]); m = u + 1j * v; k = np.isfinite(o) & (np.abs(o) > 3) & (ndi.distance_transform_edt(O[3][2] > 0) * 50 > 150) & (O[3][2] > 30); an = np.degrees(np.angle(m[k] / o[k])); L.append(f"{p} : direction {np.median(an):+5.1f} (|.| {np.median(np.abs(an)):4.1f}) vitesse x{np.median(np.abs(m[k]) / np.abs(o[k])):.2f}, erreur vecteur {np.sqrt(np.mean(np.abs(m[k] - o[k]) ** 2)):.1f} m/an")
            u, v = surface(O[1][3]); ij = [(D.N1 - S.NO) / D.DX - .5, (S.E - D.E0) / D.DX - .5]; m = ndi.map_coordinates(u, ij, order=1) + 1j * ndi.map_coordinates(v, ij, order=1); o = S.U + 1j * S.V; an = np.degrees(np.angle(m / o)); k = np.arange(len(o)) < 15
            print(f"  {nom} |", " | ".join(L), f"| 15 balises : direction {np.median(an[k]):+5.1f} (|.| {np.median(np.abs(an[k])):4.1f}), erreur {np.sqrt(np.mean((np.abs(m) - np.abs(o))[k] ** 2)):.1f} m/an ; Grenz {np.abs(m[-1]):.0f} contre {np.abs(o[-1]):.0f}, angle {an[-1]:+.0f}")


def job(a):
    i, g, f = a; F = champ(i, g, f if f else 1.0); L = []
    for y in range(1983, 2025):
        t0 = y + .6; e, n = starts(F, t0); z0 = F.at(e, n, t0)[0]; k = z0 > 2900; e, n, z0 = e[k], n[k], z0[k]; r = track(F, e, n, np.full(e.shape, 20.), t0, 2030.5, dt=.5); q = r["sorti"] & (r["t"] >= 2025.5); z1 = F.at(r["E"], r["N"], 2028.)[0]; q &= balance(z1, 2028., 0.0) < 0
        L.append(pd.DataFrame(dict(perdu=y, E0=e[q], N0=n[q], z0=z0[q], E1=r["E"][q], N1=r["N"][q], z1=z1[q], sortie=r["t"][q])))
    e, n = starts(F, 1990.6); z0 = F.at(e, n, 1990.6)[0]; k = z0 > 2900; e, n, z0 = e[k], n[k], z0[k]; r = track(F, e, n, np.full(e.shape, 20.), 1990.6, 2050., dt=.5); z1 = F.at(r["E"], r["N"], 2030.)[0]
    P = pd.DataFrame(dict(E0=e, N0=n, z0=z0, E1=r["E"], N1=r["N"], z1=z1, sortie=np.where(r["sorti"] & (balance(z1, 2028., 0.0) < 0), r["t"], np.nan))); return pd.concat(L).assign(scenario=i, tirage=g, f=f), P.assign(scenario=i, tirage=g, f=f)


if __name__ == "__main__" and sys.argv[1] == "controle": controle()
if __name__ == "__main__" and sys.argv[1] == "calcul":
    J = [(i, 0, 0) for i in range(4)] + [(i, 1000 * i + g, 1) for i in range(4) for g in range(1, NT + 1)]
    with ProcessPoolExecutor(13) as ex: R = list(ex.map(job, J))
    for j, n in ((0, "sorties_masse"), (1, "perte1990_masse")): d = pd.concat([r[j] for r in R]).reset_index(drop=True); d.to_pickle(W / f"{n}.pkl"); print(n, len(d))
if __name__ == "__main__" and sys.argv[1] == "bilan":
    q = np.load(W / "densites.npz"); A, B = pd.read_pickle(W / "sorties.pkl"), pd.read_pickle(W / "sorties_masse.pkl"); P0, P1 = pd.read_pickle(W / "perte1990.pkl"), pd.read_pickle(W / "perte1990_masse.pkl"); F = fouille(); p0, p1 = q["p1"], densite(B[B.f == 1]); pc = densite(B[B.f == 0]); b = B[B.f == 1]; a = A[A.f == 1]; np.savez_compressed(W / "densites_masse.npz", p0=pc, p1=p1)
    print("sorties par version : avant", round(len(a) / 48), "après", round(len(b) / 48)); print("altitude p5/25/50/75/95 avant", np.percentile(a.z1, [5, 25, 50, 75, 95]).round(0).tolist(), "après", np.percentile(b.z1, [5, 25, 50, 75, 95]).round(0).tolist())
    for part in (.5, .8, .95): x, y = zone(p0, part), zone(p1, part); print(f"zone {part:.0%} : avant {x.sum()*.01:.1f} km2, après {y.sum()*.01:.1f} km2, en commun {(x&y).sum()*.01:.1f} km2 ({(x&y).sum()/y.sum():.0%} de la nouvelle) ; nouvelle fouillée à {F[y].mean():.0%} | sorties corrigées dans l'ancienne zone {dans(x, b).mean():.0%} (min {dans(x, b).min():.0%})")
    print("sorties corrigées dans la toute première zone (6,5 km2)", f"{dans(q['ancienne'], b).mean():.0%}", "| dans les blocs fouillés", f"{dans(F, b).mean():.0%} (min {dans(F, b).min():.0%})")
    for n, P in (("avant", P0[P0.f == 1]), ("après", P1[P1.f == 1])): e = ecarts(P); print(f"perte unique {n} : n={len(e)}, trajet {e.trajet.median():.0f} m ; 80 % à moins de {e.travers.median():.0f} m en travers, {e.long.median():.0f} m le long, {e.annees.median():.0f} ans")
    k = ["scenario", "E0", "N0"]; m = P0[P0.f == 0].merge(P1[P1.f == 0], on=k, suffixes=("_a", "_b")).dropna(subset=["sortie_a", "sortie_b"]); d = np.hypot(m.E1_a - m.E1_b, m.N1_a - m.N1_b); print("même perte (1990), sans erreur : déplacement du point de sortie médian", round(d.median()), "m, p90", round(d.quantile(.9)), "| année de sortie", round((m.sortie_b - m.sortie_a).median(), 1), "ans, |.| médian", round((m.sortie_b - m.sortie_a).abs().median(), 1))
