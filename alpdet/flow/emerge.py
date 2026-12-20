"""Où et quand ressort un objet perdu sur le Gorner ? Aller (perdu -> sortie) et retour (ce qui sort aujourd'hui -> origine)."""
import functools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data as D
from .history import FILE
from .track import Field, balance, track

SHIFT = (-.3, 0., .3, 0.); NOW = 2026.7; OUT = D.ROOT / "outputs" / "glacier"


def field(i):
    z = np.load(FILE); return Field([(t, z["s"][k], z["H"][k], z["U"][i, k].astype(float)) for k, t in enumerate(z["t"])], bal=functools.partial(_b, SHIFT[i]))


def _b(sh, z, t): return balance(z, t, sh)


def starts(F, t, hmin=25, step=2):
    """Une position sur deux (100 m) partout où la glace a plus de hmin mètres à la date t."""
    z = np.load(FILE); k = np.interp(t, z["t"], np.arange(len(z["t"]))); a = int(k); w = k - a; H = (1 - w) * z["H"][a] + w * z["H"][min(a + 1, len(z["t"]) - 1)]
    r, c = np.nonzero(H > hmin); q = (r % step == 0) & (c % step == 0); return D.X[c[q]], D.Y[r[q]]


def forward(a):
    i, t0, depth = a; F = field(i); e, n = starts(F, t0); r = track(F, e, n, np.full(e.shape, depth), t0, 2050.0)
    return pd.DataFrame(dict(scenario=i, perdu=t0, profondeur=depth, E0=e, N0=n, z0=F.at(e, n, t0)[0], E1=r["E"], N1=r["N"], z1=F.at(r["E"], r["N"], 2030.)[0], sortie=np.where(r["sorti"], r["t"], np.nan), prof_max=r["prof_max"]))


def backward(i):
    F = field(i); e, n = starts(F, NOW, step=1); s = F.at(e, n, NOW)[0]; k = F.bal(s, NOW) < 0; e, n, s = e[k], n[k], s[k]
    r = track(F, e, n, np.full(e.shape, .3), NOW, 1982.7)
    return pd.DataFrame(dict(scenario=i, E1=e, N1=n, z1=s, E0=r["E"], N0=r["N"], z0=F.at(r["E"], r["N"], 1990.)[0], enfoui=np.where(r["sorti"], r["t"], np.nan), prof_max=r["prof_max"]))


if __name__ == "__main__":
    J = [(i, t, d) for i in range(4) for t in (1985.6, 1995.6, 2005.6, 2015.6) for d in (0., 20.)]
    with ProcessPoolExecutor(12) as ex: A = pd.concat(ex.map(forward, J)); B = pd.concat(ex.map(backward, range(4)))
    A.to_csv(OUT / "objets_aller.csv", index=False, float_format="%.1f"); B.to_csv(OUT / "objets_retour.csv", index=False, float_format="%.1f")
    print("ALLER, crevasse de 20 m : part déjà ressortie en 2026 / ressort 2026-2050 / après 2050 ; par altitude de perte (scénarios 0,1,2,3)")
    Q = A[A.profondeur == 20]
    for t in (1985.6, 1995.6, 2005.6, 2015.6):
        for lo, hi in ((2200, 2600), (2600, 2900), (2900, 3200), (3200, 3500), (3500, 4600)):
            L = []
            for i in range(4):
                d = Q[(Q.scenario == i) & (Q.perdu == t) & (Q.z0 >= lo) & (Q.z0 < hi)]; m = d.sortie - t
                L.append(f"{100*(d.sortie<NOW).mean():.0f}/{100*((d.sortie>=NOW)).mean():.0f}/{100*d.sortie.isna().mean():.0f} délai méd {m.median():.0f} a")
            print(int(t), f"{lo}-{hi} n={len(d)} |", " | ".join(L))
    print("\nRETOUR, ce qui affleure en 2026 : année d'enfouissement ; nan = avant 1982")
    for lo, hi in ((2200, 2400), (2400, 2600), (2600, 2800), (2800, 3000), (3000, 3200), (3200, 3400)):
        L = []
        for i in range(4):
            d = B[(B.scenario == i) & (B.z1 >= lo) & (B.z1 < hi)]; L.append(f"avant 1982 {100*d.enfoui.isna().mean():.0f}% sinon méd {d.enfoui.median():.0f}, trajet {np.hypot(d.E1-d.E0,d.N1-d.N0).median()/1000:.1f} km")
        print(f"{lo}-{hi} n={len(d)} |", " | ".join(L))
    # aller-retour sur le vrai glacier
    F = field(1); e, n = starts(F, 1985.6, step=12); k = F.at(e, n, 1985.6)[0] > 3300; e, n = e[k], n[k]; a = track(F, e, n, np.full(e.shape, 20.), 1985.6, 2020.); g = ~a["sorti"]; H = F.at(a["E"], a["N"], 2020.)[1]
    b = track(F, a["E"][g], a["N"][g], ((1 - a["zeta"]) * H)[g], 2020., 1985.6); h = np.abs(b["t"] - 1985.6) < .01
    print("\naller-retour 34 ans :", h.sum(), "objets, écart médian", np.median(np.hypot(b["E"] - e[g], b["N"] - n[g])[h]).round(2), "m, max", np.hypot(b["E"] - e[g], b["N"] - n[g])[h].max().round(1))
