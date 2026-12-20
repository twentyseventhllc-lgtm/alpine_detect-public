"""Contrôles de evolue.py : conservation, calotte de Halfar (solution exacte), équilibre. python -m alpdet.flow.test_evolue"""
import numpy as np

from .evolue import avance, divergence
from .solver import RHO_G

if __name__ == "__main__":
    import torch
    torch.set_num_threads(4); rng = np.random.default_rng(0); H = np.abs(rng.normal(size=(40, 50))) * 100; H[:, :5] = 0; U = rng.normal(size=(4, 40, 50)) * 20 * (H > 0); d = divergence(H, U, 50.); print("somme de div(q), champ au hasard :", f"{d.sum():.1e}", "pour des valeurs de l'ordre de", round(float(np.abs(d).mean()), 1))
    # flux linéaire connu : u = a x, H constant -> div = H a .8 au centre
    x = np.arange(50) * 50.; U = np.zeros((4, 40, 50)); U[2] = .01 * x; print("div d'un flux linéaire :", divergence(np.full((40, 50), 100.), U, 50.)[20, 20].round(6), "exact", 100 * .01 * .8)
    # Halfar (1983) : calotte sans bilan, glace collée ; couche mince (H/L petit) pour que l'approximation exacte vaille
    n, dx, H0, R0, A = 81, 500.0, 400.0, 14000.0, 100.0; g = (np.arange(n) - n // 2) * dx; r = np.hypot(*np.meshgrid(g, g)); Gam = 2 * A * RHO_G ** 3 / 5; t0 = (7 / 4) ** 3 * R0 ** 4 / (18 * Gam * H0 ** 7)
    hal = lambda t: H0 * (t0 / t) ** (1 / 9) * np.maximum(1 - ((t0 / t) ** (1 / 18) * r / R0) ** (4 / 3), 0) ** (3 / 7)
    for dt in (t0 / 10, t0 / 40):
        H, U, _, q = avance(np.zeros((n, n)), hal(t0), t0, 4 * t0, dt, dx, A, np.full((n, n), np.inf), lambda s, t: 0 * s, np.ones((n, n), bool), iters=60); E = hal(4 * t0); k = r < .8 * R0
        print(f"Halfar t0={t0:.0f} ans, jusqu'à 4 t0, pas {dt:.1f} ans : sommet {H[n // 2, n // 2]:.1f} m (exact {E[n // 2, n // 2]:.1f}, départ {H0:.0f}) ; erreur RMS intérieure {np.sqrt(np.mean((H - E)[k] ** 2)):.1f} m ; volume perdu {100 * q['dV'] / (hal(t0).sum() * dx * dx):+.3f} %, écrêtage {100 * q['ecretage'] / (hal(t0).sum() * dx * dx):.3f} %")
