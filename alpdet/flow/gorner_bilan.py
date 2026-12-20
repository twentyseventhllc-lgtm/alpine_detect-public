"""Neige et fonte propres au Gorner (m de glace/an), sans aucune vitesse.

Fonte : gradient mesuré sur le Gorner même, 0,6 m par 100 m entre 2150 et 3175 m (Renaud 1952, plus de 40 pieux, 1948-1950).
    Le Findel voisin, utilisé avant, donne 1,1 m par 100 m : près de deux fois trop de fonte sur la langue.
Neige : forme du profil du Findel au-dessus de sa ligne d'équilibre, fois `acc` (incertain, d'où les scénarios).
Ligne d'équilibre : une valeur par période, réglée pour que la somme sur le glacier égale la variation de volume mesurée (history.geom).
"""
import functools

import numpy as np
from scipy import ndimage as ndi

from . import data as D
from .history import geom
from .track import _findel

PER = ((1982.7, 2003.5), (2003.5, 2015.7), (2015.7, 2023.0))
SCEN = {"central": (.6, 1.0), "peu_neige": (.6, .7), "beaucoup_neige": (.6, 1.3), "fonte_forte": (.8, 1.0)}      # gradient (m/100 m), facteur de neige


@functools.lru_cache(None)
def _neige():
    h, old, _ = _findel(); z = np.arange(h[0], h[-1] + 1, 5.); b = np.interp(z, h, old) / .91; i = np.nonzero((b[:-1] < 0) & (b[1:] >= 0))[0][-1]; return z[i:] - z[i], np.maximum.accumulate(np.maximum(b[i:] - b[i], 0))


def profil(z, ela, g, acc):
    d = z - ela; x, y = _neige(); return np.where(d < 0, g / 100 * d, acc * np.interp(d, x, y))


@functools.lru_cache(None)
def corps():
    H = geom(1982.7)[1]; lab, _ = ndi.label(H > 5); return lab == np.argmax(np.bincount(lab[H > 5]))


@functools.lru_cache(None)
def lignes(nom):
    """Ligne d'équilibre par période."""
    g, acc = SCEN[nom]; L = []; m = corps()
    for a, b in PER:
        s0, H0 = geom(a); s1, H1 = geom(b); s = (s0 + s1) / 2; k = m & ((H0 + H1) > 10); dv = (H1 - H0)[m].sum() / (b - a); lo, hi = 2700., 3900.
        for _ in range(50): e = (lo + hi) / 2; lo, hi = (e, hi) if profil(s[k], e, g, acc).sum() > dv else (lo, e)
        L.append(e)
    return tuple(L)


def bilan(z, t, nom="central"): L = lignes(nom); return profil(z, L[0] if t < PER[0][1] else L[1] if t < PER[1][1] else L[2], *SCEN[nom])


if __name__ == "__main__":
    from .track import balance
    m = corps(); print("corps principal", round(m.sum() * .0025, 1), "km2 ; au-dessus de 4000 m", f"{(geom(2004.2)[0][m] > 4000).mean():.0%}")
    for a, b in PER: dv = (geom(b)[1] - geom(a)[1])[m].sum() / (b - a); s = (geom(a)[0] + geom(b)[0]) / 2; k = m & (geom(a)[1] + geom(b)[1] > 10); print(f"{a:.0f}-{b:.0f} : variation mesurée {dv / k.sum():+.2f} m de glace/an ; bilan du Findel sur le même glacier {balance(s[k], (a + b) / 2).mean():+.2f}")
    for n in SCEN: print(f"{n:15s} lignes d'équilibre {[round(x) for x in lignes(n)]} (Renaud : 3250 en 1949-50) ; bilan 2004 à 2300/2460/2600/2850/3400/3800/4200 m", np.round(bilan(np.array([2300, 2460, 2600, 2850, 3400, 3800, 4200.]), 2004.2, n), 1).tolist())
