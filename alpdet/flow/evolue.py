"""Glacier dont la surface évolue avec l'écoulement, comme chez Jouvet et al. (2011) : dH/dt = bilan - div(H u).

Flux discret : l'adjoint exact du terme de gravité du solveur (mêmes triangles, mêmes épaisseurs moyennes). La glace est donc
conservée au kilogramme près, et le pas d'épaisseur « voit » les mêmes pentes que la vitesse.
Pas semi-implicite : (H1 - H0)/dt = b - div q(H0) + div(D grad(H1 - H0)), D = 3 |q| / |pente|. Le terme ajouté s'annule quand le
glacier ne change plus ; il évite les oscillations sans imposer des pas de quelques heures.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from .solver import solve


def _tri(n, m):
    """Indices des 3 sommets des 4 triangles de coin, et signes des gradients (est, nord), comme solver._grads/_mean3."""
    i = np.arange(n * m).reshape(n, m); a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]))
    # (est+, est-, nord+, nord-), sommets de la moyenne
    return (((b, a, a, c), (a, b, c)), ((b, a, b, d), (a, b, d)), ((d, c, a, c), (a, c, d)), ((d, c, b, d), (b, c, d)))


def divergence(H, U, dx):
    """div(H u) par maille (m/an), somme exactement nulle."""
    n, m = H.shape; h = H.ravel(); u, v = (U[0] + .8 * U[2]).ravel(), (U[1] + .8 * U[3]).ravel(); o = np.zeros(n * m)
    for (ep, em, np_, nm), S in _tri(n, m):
        w = sum(h[k] for k in S) / 3; qx, qy = w * sum(u[k] for k in S) / 3 * dx / 4, w * sum(v[k] for k in S) / 3 * dx / 4
        o += np.bincount(em, qx, n * m) - np.bincount(ep, qx, n * m) + np.bincount(nm, qy, n * m) - np.bincount(np_, qy, n * m)
    return o.reshape(n, m) / dx ** 2 * 1.0


def raideur(D, dx):
    """Matrice de -div(D grad .) sur les mêmes triangles (D par maille)."""
    n, m = D.shape; d = D.ravel(); I, J, V = [], [], []
    for (ep, em, np_, nm), S in _tri(n, m):
        w = sum(d[k] for k in S) / 3 / 4
        for p, q in ((ep, em), (np_, nm)): I += [p, q, p, q]; J += [p, q, q, p]; V += [w, w, -w, -w]
    return coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n * m, n * m)).tocsc() / dx ** 2


def pas(lit, H, U, b, dt, dx, theta=1.5, dmax=3e6):
    """Un pas d'épaisseur. b : bilan (m de glace/an). Renvoie H1 et la glace ajoutée par l'écrêtage à zéro (m, moyenne)."""
    s = lit + H; gy, gx = np.gradient(s, dx); q = H * np.hypot(U[0] + .8 * U[2], U[1] + .8 * U[3]); D = np.minimum(theta * 3 * q / np.maximum(np.hypot(gx, gy), .02), dmax)
    r = dt * (b - divergence(H, U, dx)); A = diags(np.ones(H.size)) + dt * raideur(D, dx); d = splu(A.tocsc()).solve(r.ravel()).reshape(H.shape); H1 = H + d; neg = np.minimum(H1, 0)
    return np.maximum(H1, 0), float(-neg.sum())


def avance(lit, H, t0, t1, dt, dx, A, C, bilan, masque, U=None, iters=40, garde=(), suivi=None, relance=300):
    """Fait vivre le glacier de t0 à t1. bilan(s, t) ; hors `masque`, pas de neige accumulée. C : tableau ou fonction (s, H) -> tableau.

    Renvoie H, U, instantanés {t: (s, H, U)}, et le compte de glace (apports, écrêtage, variation de volume en m3)."""
    c = C if callable(C) else (lambda s, H: C); n = int(np.ceil((t1 - t0) / dt - 1e-9)); h = (t1 - t0) / n; G = {}; V0 = H.sum(); ap = ec = 0.0; reste = sorted(garde)
    if U is None: U, _ = solve(lit + H, H, A, c(lit + H, H), dx, iters=relance * 4)
    for k in range(n):
        t = t0 + k * h; s = lit + H; U, _ = solve(s, H, A, c(s, H), dx, u0=U, iters=relance if k % 40 == 0 else iters)
        while reste and reste[0] <= t + h / 2: G[reste.pop(0)] = (s.copy(), H.copy(), U.copy())
        b = bilan(s, t + h / 2); b = np.where(masque, b, np.minimum(b, 0)); b = np.where(H > 0, b, np.maximum(b, 0)); H1, e = pas(lit, H, U, b, h, dx); ap += b.sum() * h; ec += e
        if suivi: suivi(t + h, H1, U, H1 - H)
        H = H1
    s = lit + H; U, _ = solve(s, H, A, c(s, H), dx, u0=U, iters=relance)
    for g in reste: G[g] = (s, H, U)
    return H, U, G, dict(apport=ap * dx * dx, ecretage=ec * dx * dx, dV=(H.sum() - V0) * dx * dx)
