"""Contrôles du solveur sur des cas dont on connaît la réponse exacte."""
import numpy as np

from .solver import RHO_G, solve


def slab(H0, slope, A, C, n=61, dx=50.0, angle=0.0):
    """Plaque inclinée infinie (approchée : on lit le centre d'un grand domaine)."""
    y, x = np.mgrid[0:n, 0:n] * dx
    s = 3000 - slope * (x * np.cos(angle) - y * np.sin(angle))       # y vers le sud
    U, info = solve(s, np.full((n, n), H0), A, C, dx); c = n // 2
    tau = RHO_G * H0 * slope
    return U[:, c, c], (tau / C) ** 3 if np.isfinite(C) else 0.0, .5 * A * tau ** 3 * H0, info


if __name__ == "__main__":
    for H0, sl, C, ang in ((100, .12, np.inf, 0), (100, .12, .05, 0), (60, .25, .06, .7)):
        U, ub, ud, info = slab(H0, sl, 80.0, C, n=121 if np.isfinite(C) else 61, angle=ang)
        print(f"H={H0} pente={sl} C={C} : glissement {np.hypot(U[0], U[1]):.3f} (exact {ub:.3f}), "
              f"déformation {np.hypot(U[2], U[3]):.3f} (exact {ud:.3f}), évaluations {info['evals']}")
