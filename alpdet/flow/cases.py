"""Une vraie découverte sur le Gorner, passée dans le modèle. python -m alpdet.flow.cases

Fin juillet 2009, vers 2500 m : moufle, appareil photo « de 40 ans », os (swissinfo, 4 août 2009). Lieu et date de perte inconnus.
Avant 1982, le modèle n'a pas d'histoire : vitesse et épaisseur figées à leur état de 1982 (extrapolation, signalée).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data as D
from .emerge import field, starts
from .track import track

OUT = D.ROOT / "outputs" / "cas_reels"
A_T, A_OLD = 2009.55, 1969.55


def ride(F, e, n, t0, t1, dt=.25):
    """Objet posé sur la glace de t0 (un par objet) jusqu'à t1 : il suit la surface."""
    e, n = e.copy(), n.copy(); t = float(np.floor(t0.min() * 4) / 4) if len(t0) else t1
    while t < t1 - 1e-9:
        h = np.clip(np.minimum(t + dt, t1) - np.maximum(t, t0), 0, dt); k = np.nonzero(h > 0)[0]
        if len(k):
            o = np.ones(len(k)); u, v, _ = F.rate(e[k], n[k], o, t); u, v, _ = F.rate(e[k] + h[k] / 2 * u, n[k] + h[k] / 2 * v, o, t + dt / 2); e[k] += h[k] * u; n[k] += h[k] * v
        t += dt
    return e, n


def case_a(i):
    """Retour depuis la bande 2400-2600 m de 2009 : position et profondeur de la glace tous les 5 ans."""
    F = field(i); e, n = starts(F, A_T, hmin=10, step=1); s = F.at(e, n, A_T)[0]; k = (s >= 2400) & (s < 2600); e, n, s = e[k], n[k], s[k]
    r = track(F, e, n, np.full(e.shape, .3), A_T, 1909.55, keep=True); L = []
    for t, x, y, z in r["trajet"]:
        if abs((A_T - t) % 5) < 1e-6 or abs((A_T - t) % 5 - 5) < 1e-6:
            alive = ~r["sorti"] | (t >= r["t"] - 1e-6); a = F.at(x, y, t)
            L.append(pd.DataFrame(dict(scenario=i, E1=e, N1=n, z1=s, t=round(t, 2), E0=x, N0=y, z0=a[0], prof=(1 - z) * a[1], dans_glace=alive)))
    return pd.concat(L)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(10) as ex:
        A = pd.concat(ex.map(case_a, range(4)))
    A.to_csv(OUT / "cas_2009_retour.csv", index=False, float_format="%.2f"); print(len(A))
