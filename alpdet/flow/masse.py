"""Conservation de la glace : on corrige le flux du modèle pour que ce qui tombe en neige s'écoule vraiment.

Le solveur calcule la vitesse sur une géométrie figée ; rien ne l'oblige à respecter div(q) = bilan - dH/dt. Or track.py le SUPPOSE
pour le mouvement vertical. Jouvet et Funk n'ont pas ce défaut : leur surface évolue avec la glace.
Correction : q' = q - W grad(phi), avec div(q') = bilan - ds/dt exactement, flux nul au bord de la glace. W = |q| lissé : on corrige
là où la glace coule. Aucune vitesse mesurée ni aucun trajet n'entre dans ce calcul.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def conserve(H, U, r, dx, hmin=5.0, sw=2.0):
    """H épaisseur, U = (ub, vb, ud, vd), r = bilan - ds/dt (m/an). Renvoie U corrigé et un compte rendu."""
    ice = H > hmin; lab, n = ndi.label(ice); qx, qn = H * (U[0] + .8 * U[2]) * ice, H * (U[1] + .8 * U[3]) * ice; qs = -qn      # qs : vers le sud = lignes croissantes
    W = ndi.gaussian_filter(np.hypot(qx, qn), sw); W = W + .01 * np.median(W[ice]) + 1.0
    ex, ey = ice[:, :-1] & ice[:, 1:], ice[:-1] & ice[1:]; fx, fy = .5 * (qx[:, :-1] + qx[:, 1:]) * ex, .5 * (qs[:-1] + qs[1:]) * ey; wx, wy = .5 * (W[:, :-1] + W[:, 1:]) * ex, .5 * (W[:-1] + W[1:]) * ey
    def div(a, b):
        d = np.zeros(H.shape); d[:, :-1] += a; d[:, 1:] -= a; d[:-1] += b; d[1:] -= b; return d / dx
    R = np.where(ice, r, 0.0); m = ndi.mean(R, lab, np.arange(1, n + 1)); R = np.where(ice, R - np.concatenate([[0], np.atleast_1d(m)])[lab], 0)      # bouclage par morceau de glace
    res = R - div(fx, fy); k = -np.ones(H.shape, int); k[ice] = np.arange(ice.sum()); N = ice.sum(); I, J, V = [], [], []; D = np.full(N, 1e-9)
    for a, b, w in ((k[:, :-1][ex], k[:, 1:][ex], wx[ex]), (k[:-1][ey], k[1:][ey], wy[ey])):
        I += [a, b]; J += [b, a]; V += [-w, -w]; np.add.at(D, a, w); np.add.at(D, b, w)
    I.append(np.arange(N)); J.append(np.arange(N)); V.append(D); A = coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(N, N)).tocsc()
    phi = np.zeros(H.shape); phi[ice] = spsolve(A, res[ice] * dx * dx); gx, gy = -wx * (phi[:, 1:] - phi[:, :-1]) / dx, -wy * (phi[1:] - phi[:-1]) / dx; reste = np.abs((R - div(fx + gx, fy + gy))[ice]).max()
    cx, cy = np.zeros(H.shape), np.zeros(H.shape); nx, ny = np.zeros(H.shape), np.zeros(H.shape)
    cx[:, :-1] += gx; cx[:, 1:] += gx; nx[:, :-1] += ex; nx[:, 1:] += ex; cy[:-1] += gy; cy[1:] += gy; ny[:-1] += ey; ny[1:] += ey
    q0 = qx + 1j * qn; q1 = q0 + cx / np.maximum(nx, 1) - 1j * cy / np.maximum(ny, 1); ok = np.abs(q0) > .05 * np.median(np.abs(q0[ice])); f = np.where(ok, q1 / np.where(ok, q0, 1), 1.0); f = f * np.minimum(1, 3 / np.maximum(np.abs(f), 1e-9))
    b, d = (U[0] + 1j * U[1]) * f, (U[2] + 1j * U[3]) * f; plus = np.where(ice, (q1 - H * (b + .8 * d)) / np.maximum(H, hmin), 0); b = b + plus                # reste éventuel : en bloc, sur toute la hauteur
    return np.stack([b.real, b.imag, d.real, d.imag]), dict(bouclage=m, reste=float(reste), rapport=float(np.abs(q1[ice]).sum() / np.abs(q0[ice]).sum()))


if __name__ == "__main__":                            # cas exact : flux radial connu + bruit ; la correction doit retrouver le vrai flux
    n, dx = 81, 50.0; x = (np.arange(n) - 40) * dx; X, Y = np.meshgrid(x, -x); rr = np.hypot(X, Y); H = np.where(rr < 1800, 200.0, 0); b = np.where(rr < 900, 2.0, -2.0 / 3); Q = np.where(rr < 900, rr, 0) + np.where(rr >= 900, (900 ** 2 - (rr ** 2 - 900 ** 2) / 3) / np.maximum(rr, 1), 0)
    ud = Q / 160 * np.stack([X, Y]) / np.maximum(rr, 1); rng = np.random.default_rng(0); no = ndi.gaussian_filter(rng.standard_normal((2, n, n)), (0, 4, 4)); no *= 2 / no.std(); U = np.stack([0 * X, 0 * X, ud[0] + no[0], ud[1] + no[1]]); V, i = conserve(H, U, b, dx); k = rr < 1500
    e = lambda A: np.sqrt(np.mean((A[0] + .8 * A[2] - .8 * ud[0])[k] ** 2 + (A[1] + .8 * A[3] - .8 * ud[1])[k] ** 2)); print("erreur RMS avant", e(U).round(2), "après", e(V).round(2), "m/an ; reste de div", i["reste"])
