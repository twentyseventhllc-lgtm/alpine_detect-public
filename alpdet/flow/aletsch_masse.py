"""Aletsch avec conservation de la glace (masse.py) : contrôle par satellite, puis trajet depuis le lieu exact. python -m alpdet.flow.aletsch_masse"""
import numpy as np
from scipy import ndimage as ndi

from . import aletsch as L, aletsch_suivi as S
from .masse import conserve
from .track import Field


def corrige(nom="retenu", shift=0.0, **kw):
    z = np.load(S.DIR / f"champ_{nom}.npz"); t = z["t"]; s = z["s"].astype(float); H = z["H"].astype(float); O, I = [], []
    for i in range(len(t)):
        a, b = max(i - 1, 0), min(i + 1, len(t) - 1); ds = (s[b] - s[a]) / (t[b] - t[a]); ys = np.arange(max(t[i] - 10, 1927), min(t[i] + 10, 2012) + .1); r = np.mean([L.balance(s[i], y, shift) for y in ys], 0) - ds
        U, q = conserve(H[i], z["U"][i].astype(float), r, L.DX, **kw); O.append((t[i], s[i], H[i], U)); I.append(q)
    return O, I


def champ(O, bal=L.balance): return Field(O, dx=L.DX, e0=L.E0, n1=L.N1, bal=bal)


def controle(U, s, H):
    """Direction et vitesse contre le satellite (2011-2019), par bassin, à plus de 150 m du bord."""
    from .aletsch_sat import sat
    Z = sat(); o = Z["u"] + 1j * Z["v"]; m = U[0] + U[2] + 1j * (U[1] + U[3]); X, Y = np.meshgrid(L.X, L.Y); d = ndi.distance_transform_edt(H > 0) * 50; ok = (d > 150) & (H > 60) & (Z["n"] > 30) & np.isfinite(o) & (np.abs(o) > 15) & (np.hypot(Z["sx"], Z["sy"]) < np.abs(o)) & (np.abs(m) > 1); R = {}
    for n, k in {"Aletschfirn": (X > 2640500) & (X < 2645300) & (Y > 1147300) & (Y < 1150300), "Jungfraufirn": (X > 2641500) & (X < 2645500) & (Y > 1150800), "Ewigschneefeld": (X > 2646000) & (Y > 1150300), "Konkordia": (X > 2645300) & (X < 2647300) & (Y > 1148300) & (Y < 1150300), "langue": (Y < 1148000) & (X > 2645500)}.items():
        k = k & ok; a = np.degrees(np.angle(m[k] / o[k])); v, w = np.abs(m[k]), np.abs(o[k]); R[n] = dict(n=int(k.sum()), biais=round(float(np.median(a)), 1), ecart=round(float(np.median(np.abs(a))), 1), vitesse=round(float(np.median(v / w)), 2), rms=round(float(np.sqrt(np.mean((v - w) ** 2)))), corr=round(float(np.corrcoef(v, w)[0, 1]), 2))
    return R


if __name__ == "__main__":
    z = np.load(S.DIR / "champ_retenu.npz"); O, I = corrige(); print("flux corrigé / flux du modèle", [round(i["rapport"], 2) for i in I], "| bouclage du gros morceau (m/an)", [round(float(i["bouclage"][np.argmax(np.bincount(ndi.label(H > 5)[0][H > 5])) - 1]), 2) for i, (_, _, H, _) in zip(I, O)])
    print("\nCONTRÔLE SATELLITE (avant tout trajet)"); A, B = controle(z["U"][-1].astype(float), O[-1][1], O[-1][2]), controle(O[-1][3], O[-1][1], O[-1][2])
    for n in A: print(f"  {n:15s} avant {A[n]}\n  {'':15s} après {B[n]}")
