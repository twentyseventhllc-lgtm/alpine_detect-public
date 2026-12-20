"""Vitesse de la glace en 3D : on minimise l'énergie de l'écoulement (équations de Blatter-Pattyn, loi de Glen n = 3).

Profil vertical à deux termes (type MOLHO) : u(zeta) = ub + ud * (1 - (1 - zeta)^4), zeta = 0 au lit, 1 en surface.
Exact pour une plaque en cisaillement ; c'est une simplification du modèle de Stokes complet de Jouvet et Funk (2014).
Unités : m, an, MPa. A en MPa^-3 a^-1. Frottement au lit (Weertman) : tau_b = C |ub|^(1/3 - 1) ub.
"""
from __future__ import annotations

import numpy as np
import torch

RHO_G = 910 * 9.81 * 1e-6          # MPa/m
N = 3.0
_z, _w = np.polynomial.legendre.leggauss(6)
ZQ, WQ = (_z + 1) / 2, _w / 2
PHI, DPHI = 1 - (1 - ZQ) ** 4, 4 * (1 - ZQ) ** 3
torch.set_default_dtype(torch.float64)


def _corners(f, q=None):
    """Valeurs aux 4 coins des carrés formés par les centres de mailles (ligne 0 au nord). q : indices à plat des carrés à garder."""
    if q is not None: g = f.flatten(-2); return tuple(g.index_select(-1, k) for k in q)
    return f[..., :-1, :-1], f[..., :-1, 1:], f[..., 1:, :-1], f[..., 1:, 1:]      # NO, NE, SO, SE


def _grads(f, dx, q=None):
    """Gradients P1 sur les 4 triangles de coin : pas de mode en damier."""
    a, b, c, d = _corners(f, q)
    e1, e2, n1, n2 = (b - a) / dx, (d - c) / dx, (a - c) / dx, (b - d) / dx
    return torch.stack([e1, e1, e2, e2]), torch.stack([n1, n2, n1, n2])


def _mean3(f, q=None):
    a, b, c, d = _corners(f, q)
    return torch.stack([a + b + c, a + b + d, a + c + d, b + c + d]) / 3


def solve(s, H, A, C, dx, u0=None, iters=1500, tol=1e-7, hmin=1.0, eps0=1e-4):
    """s, H, C : tableaux (C peut être infini = glace collée). Renvoie ub, vb, ud, vd (m/an)."""
    t = lambda a: torch.as_tensor(np.array(a, dtype=np.float64))
    s, H = t(s), t(H); ice = H > hmin
    A = t(np.broadcast_to(A, H.shape)); C = t(np.broadcast_to(C, H.shape))
    slide = ice & torch.isfinite(C); Cf = torch.where(torch.isfinite(C), C, torch.zeros_like(C))
    full = torch.stack(_corners(ice.double())).sum(0) >= 1; i, j = torch.nonzero(full, as_tuple=True); m = H.shape[1]      # les carrés sans glace ne comptent pas : on les saute
    q = (i * m + j, i * m + j + 1, (i + 1) * m + j, (i + 1) * m + j + 1)
    B = _mean3(A ** (-1 / N), q); Hq = _mean3(torch.where(ice, H, torch.zeros_like(H)), q); sx, sy = _grads(s, dx, q)
    ph, dph, wq = t(PHI)[:, None, None], t(DPHI)[:, None, None], t(WQ)[:, None, None]
    tri = dx * dx / 4; Hs = Hq.clamp(min=hmin); mask = torch.stack([slide, slide, ice, ice]).double()

    slope = torch.as_tensor(np.hypot(*np.gradient(s.numpy(), dx)))
    td = RHO_G * H * slope.clamp(max=1.0)
    scale = torch.stack([torch.full_like(H, 10.0)] * 2 + [(0.5 * A * td ** 3 * H).clamp(1.0, 50.0)] * 2)

    def energy(x):
        U = x * scale * mask; ub, vb, ud, vd = U
        bx, by = _grads(torch.stack([ub, vb]), dx, q); qx, qy = _grads(torch.stack([ud, vd]), dx, q)
        ux, uy = bx[:, 0] + ph * qx[:, 0], by[:, 0] + ph * qy[:, 0]
        vx, vy = bx[:, 1] + ph * qx[:, 1], by[:, 1] + ph * qy[:, 1]
        uz, vz = dph * _mean3(ud, q) / Hs, dph * _mean3(vd, q) / Hs
        e2 = ux ** 2 + vy ** 2 + ux * vy + .25 * ((uy + vx) ** 2 + uz ** 2 + vz ** 2) + eps0 ** 2
        visc = (wq * 2 * N / (N + 1) * B * e2 ** ((N + 1) / (2 * N))).sum(0) * Hq
        grav = RHO_G * Hq * (sx * _mean3(ub + .8 * ud, q) + sy * _mean3(vb + .8 * vd, q))
        fric = Cf * (ub ** 2 + vb ** 2 + 1e-4) ** (2 / 3) * .75
        return (visc + grav).sum() * tri + (fric * slide).sum() * dx * dx

    x = torch.zeros((4, *H.shape)) if u0 is None else t(u0) / scale
    if u0 is None: x[2] = 0
    x.requires_grad_(True); norm = dx * dx * max(int(ice.sum()), 1) * 1e-3
    opt = torch.optim.LBFGS([x], lr=1, max_iter=iters, max_eval=int(iters * 1.3), history_size=30, tolerance_grad=0,
                            tolerance_change=0, line_search_fn="strong_wolfe")
    hist = []

    def closure():
        opt.zero_grad(); e = energy(x) / norm; e.backward(); hist.append(float(e.detach()))
        if len(hist) > 60 and abs(hist[-40] - hist[-1]) < tol * abs(hist[-1]): raise StopIteration
        return e
    try:
        opt.step(closure)
    except StopIteration:
        pass
    return (x.detach() * scale * mask).numpy(), dict(evals=len(hist), energie=hist[-1])


def surface(U):
    return U[0] + U[2], U[1] + U[3]
