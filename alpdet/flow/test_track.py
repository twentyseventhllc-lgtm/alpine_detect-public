"""Contrôles du suivi d'objet sur une plaque de glace uniforme, où la réponse exacte est connue."""
import numpy as np
from scipy.integrate import solve_ivp

from .track import Field, phi, track

if __name__ == "__main__":
    n, dx, H = 200, 50.0, 150.0; o = np.ones((n, n)); U = np.stack([4 * o, 0 * o, 8 * o, 0 * o]); s = 3000 * o
    for nom, b, d0, T in (("enfoui par la neige", .8, 0.0, 80), ("ressort par la fonte", -2.0, 40.0, 80)):
        F = Field([(0, s, H * o, U)], dx, 0, n * dx, bal=lambda z, t, b=b: np.full_like(z, b))
        r = track(F, [2000.], [5000.], [d0], 0, T); z0 = 1 - d0 / H
        tx = T if b > 0 else H / -b * np.log(1 / z0); z = lambda t: z0 * np.exp(-b * t / H)
        x = solve_ivp(lambda t, y: [4 + 8 * phi(z(t))], (0, tx), [2000.], rtol=1e-10).y[0, -1]
        print(f"{nom} : x {r['E'][0]:.2f} (exact {x:.2f}), date {r['t'][0]:.3f} (exact {tx:.3f}), profondeur {(1 - r['zeta'][0]) * H:.2f} m (exact {(1 - z(tx)) * H:.2f}), sorti {r['sorti'][0]}")
        if b > 0:
            q = track(F, r["E"], r["N"], (1 - r["zeta"]) * H, T, 0); print(f"   aller-retour : écart {abs(q['E'][0] - 2000):.3f} m, date retrouvée {q['t'][0]:.2f} (départ 0)")
