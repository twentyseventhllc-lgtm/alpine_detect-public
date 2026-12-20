"""Erreur de trajet : on dévie le champ de vitesse au hasard, avec des écarts de la taille de ceux MESURÉS.

Mesures (modèle contre satellite sur l'Aletsch, contre suivi photo sur la langue du Gorner) :
- direction : écart-type 6 degrés (Aletsch < 2900 m : 5,9 ; >= 2900 m, satellite fiable : 6,0 ; langue du Gorner 2017-2020 : 5,7),
  corrélation en exp(-d / 350 m) (mesuré 0,71 à 100 m, 0,42 à 300 m, 0,24 à 500 m) ;
- penchant d'ensemble : +2 à +6 degrés selon l'endroit, cause inconnue (le solveur passe le test du miroir). Signe tiré au hasard, écart-type 5 ;
- vitesse (log) : écart-type 0,24 sous 2900 m, 0,45 au-dessus, corrélation 400 m.
L'écart est fixe dans le temps pour un tirage donné : une erreur de lit ou de surface ne change pas d'une année à l'autre.
Près du bord (150 m), la déviation va vers zéro : la glace y suit le bord, et rien n'y a été mesuré.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy import ndimage as ndi

SD_DIR, SD_PENCHANT, LC_DIR, SD_V, LC_V, BORD = 6.0, 5.0, 350.0, (0.24, 0.45), 400.0, 150.0


def alea(shape, dx, lc, rng):
    """Champ gaussien centré réduit, covariance exp(-d/lc)."""
    ny, nx = shape[0] * 2, shape[1] * 2; k = 2 * np.pi * np.hypot(np.fft.fftfreq(ny, dx)[:, None], np.fft.fftfreq(nx, dx)[None]); S = (1 + (lc * k) ** 2) ** -1.5; S /= S.mean()
    return np.fft.ifft2(np.fft.fft2(rng.standard_normal((ny, nx))) * np.sqrt(S)).real[:shape[0], :shape[1]]


def facteur(s, H, dx, graine, f_dir=1.0, f_v=1.0):
    """Facteur complexe (rotation et vitesse) d'un tirage."""
    rng = np.random.default_rng(graine); bord = np.clip(ndi.distance_transform_edt(H > 5) * dx / BORD, 0, 1); a = np.radians(f_dir * (SD_PENCHANT * rng.standard_normal() + SD_DIR * alea(s.shape, dx, LC_DIR, rng))) * bord
    sv = np.interp(s, (2850, 2950), SD_V); return np.exp(1j * a + f_v * sv * alea(s.shape, dx, LC_V, rng))


def devie(F, graine, f_dir=1.0, f_v=1.0):
    """Copie du champ F dont directions et vitesses sont déviées. graine = 0 : champ d'origine. La divergence, donc le mouvement vertical, reste celle du modèle."""
    if graine == 0: return F
    G = copy.copy(F); m = F.F[len(F.F) // 2]; k = facteur(m[0], m[1], F.dx, graine, f_dir, f_v); G.F = []
    for f in F.F: b, d = (f[2] + 1j * f[3]) * k, (f[4] + 1j * f[5]) * k; G.F.append(np.stack([f[0], f[1], b.real, b.imag, d.real, d.imag, f[6]]))
    return G


if __name__ == "__main__":                            # contrôle : statistiques du tirage, puis l'Aletsch depuis le lieu exact de la découverte
    from concurrent.futures import ProcessPoolExecutor
    x = np.stack([alea((300, 300), 50., LC_DIR, np.random.default_rng(i)) for i in range(20)]); print("tirage : sd", x.std().round(2), "corrélation à 100, 300, 500 m", [round(float((x[:, :, l:] * x[:, :, :-l]).mean() / x.var()), 2) for l in (2, 6, 10)], "attendu", [round(float(np.exp(-d / LC_DIR)), 2) for d in (100, 300, 500)])
    import sys; from .aletsch_essai import un
    with ProcessPoolExecutor(13) as ex: R = list(ex.map(un, range(0, 201)))
    import pandas as pd; d = pd.DataFrame(R); from . import aletsch as L; d.to_csv(L.ROOT / "work/aletsch/ensemble.csv", index=False); q = d[d.graine > 0]
    print("200 tirages depuis le lieu exact : distance au point de l'article p10/50/90", np.percentile(q.dist, [10, 50, 90]).round(0)); boite = (q.le_long.abs() < 800) & (q.travers.abs() < 150)
    print("encore dans la glace ou arrivés en surface en 1926 +/- 3 ans :", (q.fin < 1929.2).mean().round(2), "| à moins de 1 km du point de l'article :", (q.dist < 1000).mean().round(3), "| < 1,5 km", (q.dist < 1500).mean().round(3), "| dans sa boîte", boite.mean().round(3))
    print("bassin : Aletschfirn", ((q.N < 1150300) & (q.E < 2645500)).mean().round(2), "| au-delà de E 2642000 (ouest)", (q.E < 2642000).mean().round(2))
