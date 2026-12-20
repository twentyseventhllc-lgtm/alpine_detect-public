"""Carte de recherche refaite avec l'erreur de trajet (incertain.py). python -m alpdet.flow.zones calcul | bilan

Même question que searchmap.py : où affleurent, de 2025 à 2030, les objets perdus de 1983 à 2024 au-dessus de 2900 m, crevasse de 20 m ?
4 scénarios x 12 tirages, pour l'erreur mesurée (f1) et doublée (f2). f0 = ancienne carte, sans erreur.
Déplacer les départs ne changerait presque rien : ils couvrent déjà toute la glace, tous les 100 m. C'est le trajet qu'on dévie.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data as D
from .emerge import field, starts
from .incertain import devie
from .searchmap import W0, W1
from .track import balance, track

OUT = D.ROOT / "outputs/glacier"; W = D.ROOT / "work/zones"; NT = 12


def job(a):
    """Toutes les années de perte pour un scénario et un tirage ; plus une perte de 1990 suivie jusqu'en 2050, pour l'écart d'un point à l'autre."""
    i, g, f = a; F = devie(field(i), 1000 * i + g if g else 0, f, f); L = []
    for y in range(1983, 2025):
        t0 = y + .6; e, n = starts(F, t0); z0 = F.at(e, n, t0)[0]; k = z0 > 2900; e, n, z0 = e[k], n[k], z0[k]; r = track(F, e, n, np.full(e.shape, 20.), t0, W1, dt=.5); q = r["sorti"] & (r["t"] >= W0)
        z1 = F.at(r["E"], r["N"], 2028.)[0]; q &= balance(z1, 2028., 0.0) < 0; L.append(pd.DataFrame(dict(perdu=y, E0=e[q], N0=n[q], z0=z0[q], E1=r["E"][q], N1=r["N"][q], z1=z1[q], sortie=r["t"][q])))
    e, n = starts(F, 1990.6); z0 = F.at(e, n, 1990.6)[0]; k = z0 > 2900; e, n, z0 = e[k], n[k], z0[k]; r = track(F, e, n, np.full(e.shape, 20.), 1990.6, 2050., dt=.5); z1 = F.at(r["E"], r["N"], 2030.)[0]
    P = pd.DataFrame(dict(E0=e, N0=n, z0=z0, E1=r["E"], N1=r["N"], z1=z1, sortie=np.where(r["sorti"] & (balance(z1, 2028., 0.0) < 0), r["t"], np.nan)))
    return pd.concat(L).assign(scenario=i, tirage=g, f=f), P.assign(scenario=i, tirage=g, f=f)


if __name__ == "__main__" and sys.argv[1] == "calcul":
    W.mkdir(parents=True, exist_ok=True); J = [(i, 0, 0) for i in range(4)] + [(i, g, f) for f in (1, 2) for i in range(4) for g in range(1, NT + 1)]
    with ProcessPoolExecutor(13) as ex: R = []; [(R.append(r), print(a, len(r[0]), flush=True)) for a, r in zip(J, ex.map(job, J))]
    for j, n in ((0, "sorties"), (1, "perte1990")):
        d = pd.concat([r[j] for r in R]).reset_index(drop=True); d.to_pickle(W / f"{n}.pkl"); print(n, len(d))


CELL = 100


def densite(d, lisse=1.0):
    """Part des sorties par maille de 100 m ; chaque version du modèle pèse autant. Restreint à la glace actuelle, lissé sur 100 m."""
    from scipy import ndimage as ndi
    from .history import FILE
    ny, nx = D.NY // 2, D.NX // 2; w = 1 / d.groupby(["scenario", "tirage"]).E1.transform("size"); c = np.zeros((ny, nx))
    np.add.at(c, (((D.N1 - d.N1.values) / CELL).astype(int).clip(0, ny - 1), ((d.E1.values - D.E0) / CELL).astype(int).clip(0, nx - 1)), w.values); ice = np.load(FILE)["H"][3] > 5; ic = ice[:ny * 2, :nx * 2].reshape(ny, 2, nx, 2).any((1, 3))
    c = ndi.gaussian_filter(c, lisse) * ic; return c / c.sum()


def zone(p, part):
    """Plus petite zone qui contient `part` des sorties."""
    s = np.sort(p.ravel())[::-1]; return p >= s[np.searchsorted(np.cumsum(s), part)]


def dans(m, d):
    """Part des sorties de d qui tombent dans la zone m, moyenne sur les versions."""
    ny, nx = m.shape; k = m[((D.N1 - d.N1.values) / CELL).astype(int).clip(0, ny - 1), ((d.E1.values - D.E0) / CELL).astype(int).clip(0, nx - 1)]; return d.assign(k=k).groupby(["scenario", "tirage"]).k.mean()


def fouille(haut=False):
    """Mailles de 100 m dont le centre est dans un bloc déjà fouillé : 194 blocs de 250 m, ou 234 avec les 40 blocs du haut (haut=True).

    haut=False par défaut : les chiffres déjà publiés et la liste des 40 blocs en dépendent."""
    from .. import zone as Z
    av = Z.LANGUE, Z.HAUT; b = set()
    for Z.LANGUE, Z.HAUT in [(False, False), (True, False)] + [(False, True)] * haut: b |= set(Z.blocks(4))
    Z.LANGUE, Z.HAUT = av; ny, nx = D.NY // 2, D.NX // 2; m = np.zeros((ny, nx), bool); x, y = D.E0 + (np.arange(nx) + .5) * CELL, D.N1 - (np.arange(ny) + .5) * CELL
    for e, n in b: m |= (x >= e) & (x < e + 250) & ((y[:, None] >= n) & (y[:, None] < n + 250))
    return m


def ecarts(P):
    """Une même perte, plusieurs versions : dispersion du point de sortie, en travers et le long du trajet (demi-largeur qui contient 80 % des cas)."""
    L = []
    for (e, n), g in P[P.sortie.notna()].groupby(["E0", "N0"]):
        if len(g) < 6: continue
        x, y = g.E1.median(), g.N1.median(); u = np.array([x - e, y - n]); q = np.hypot(*u)
        if q < 300: continue
        u /= q; a, b = g.E1 - x, g.N1 - y; L.append(dict(E0=e, N0=n, z0=g.z0.iloc[0], n=len(g), trajet=q, travers=np.percentile(np.abs(a * -u[1] + b * u[0]), 80), long=np.percentile(np.abs(a * u[0] + b * u[1]), 80), annees=np.percentile(np.abs(g.sortie - g.sortie.median()), 80)))
    return pd.DataFrame(L)


if __name__ == "__main__" and sys.argv[1] == "bilan":
    from scipy import ndimage as ndi
    S, P = pd.read_pickle(W / "sorties.pkl"), pd.read_pickle(W / "perte1990.pkl"); q0 = S[S.f == 0]; F = fouille(); ny, nx = D.NY // 2, D.NX // 2; cnt = np.zeros((4, ny, nx))
    for i in range(4): q = q0[q0.scenario == i]; np.add.at(cnt[i], (((D.N1 - q.N1) / 100).astype(int).clip(0, ny - 1), ((q.E1 - D.E0) / 100).astype(int).clip(0, nx - 1)), 1)
    from .history import FILE
    ice = np.load(FILE)["H"][3] > 5; ic = ice[:ny * 2, :nx * 2].reshape(ny, 2, nx, 2).mean((1, 3)); anc = ((np.stack([ndi.uniform_filter(c, 3) * 9 for c in cnt]) >= 2).sum(0) == 4) & (ic > 0); print("ancienne zone (4 sur 4) km2", round(float((anc * ic).sum() * .01), 2), "| fouillé km2", F.sum() * .01)
    p = {f: densite(S[S.f == f]) for f in (0, 1, 2)}
    for f in (0, 1, 2):
        d = S[S.f == f]; print(f"\nf{f} : sorties par version {len(d) / d.groupby(['scenario', 'tirage']).ngroups:.0f} | dans l'ancienne zone {dans(anc, d).mean():.2f} (min {dans(anc, d).min():.2f}) | dans les blocs fouillés {dans(F, d).mean():.2f} (min {dans(F, d).min():.2f}, max {dans(F, d).max():.2f})")
        for part in (.5, .8, .95): z = zone(p[f], part); print(f"  zone {part:.0%} : {z.sum() * .01:.1f} km2, fouillée à {F[z].mean():.0%}, recouvre l'ancienne à {(z & anc).sum() / anc.sum():.0%} | contient des sorties f1 {dans(z, S[S.f == 1]).mean():.2f} f2 {dans(z, S[S.f == 2]).mean():.2f}")
        a = np.percentile(d.z1, [5, 25, 50, 75, 95]).round(0); print("  altitude de sortie p5/25/50/75/95", a.tolist(), "| part 2800-3200 m", ((d.z1 >= 2800) & (d.z1 < 3200)).mean().round(2)); e = ecarts(P[P.f == f])
        if len(e): print(f"  une perte de 1990 : n={len(e)} départs, trajet médian {e.trajet.median():.0f} m ; 80 % des versions à moins de {e.travers.median():.0f} m en travers (p90 {e.travers.quantile(.9):.0f}), {e.long.median():.0f} m le long (p90 {e.long.quantile(.9):.0f}), {e.annees.median():.0f} ans (p90 {e.annees.quantile(.9):.0f})"); [print("   ", lo, hi, "n", len(g), g[["trajet", "travers", "long", "annees"]].median().round(0).tolist()) for lo, hi in ((2900, 3200), (3200, 3500), (3500, 4500)) for g in [e[(e.z0 >= lo) & (e.z0 < hi)]]]
    d = S[S.f == 1]; z = zone(densite(d[d.tirage <= 6]), .8); print("\nvalidation croisée : zone 80 % faite sur 6 tirages, contient", dans(z, d[d.tirage > 6]).mean().round(2), "des sorties des 6 autres ; km2", z.sum() * .01)
    np.savez_compressed(W / "densites.npz", p0=p[0], p1=p[1], p2=p[2], ancienne=anc, fouille=F)
