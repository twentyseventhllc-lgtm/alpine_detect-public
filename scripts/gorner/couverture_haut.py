"""Les 40 blocs du haut : liste refaite depuis le modèle, et part de la zone réellement photographiée (points tous les 10 m)."""
import numpy as np, pandas as pd
from alpdet import zone as Z
from alpdet.flow import data as D
from alpdet.flow.zones import W, densite, fouille, zone, dans

B = pd.read_pickle(W / "sorties_evolue.pkl"); z = zone(densite(B[B.f == 1]), .8); L = [(False, False), (True, False), (False, True)]; G = []
for Z.LANGUE, Z.HAUT in L: G.append(set(Z.blocks(4)))
print("blocs", [len(g) for g in G], "communs", len(G[0] & G[1]), len((G[0] | G[1]) & G[2]))
for nom, m, S in (("zone à 80 % non fouillée avant", z & ~fouille(), G[0] | G[1] | G[2]), ("zone à 80 % entière, avant", z, G[0] | G[1]), ("zone à 80 % entière, maintenant", z, G[0] | G[1] | G[2])):
    r, c = np.nonzero(m); i, j = (v.ravel() for v in np.mgrid[5:100:10, 5:100:10]); e = (D.E0 + c * 100)[:, None] + i; n = (D.N1 - (r + 1) * 100)[:, None] + j
    if "non" in nom: T = sorted({(int(x // 250 * 250), int(y // 250 * 250)) for x, y in zip(D.E0 + (c + .5) * 100, D.N1 - (r + .5) * 100)}); print("liste refaite identique :", T == sorted(G[2]))
    k = np.fromiter(((int(x), int(y)) in S for x, y in zip((e // 250 * 250).ravel(), (n // 250 * 250).ravel())), bool); print(nom, len(r) * .01, "km2, photographié", f"{k.mean():.1%}")
for h in (False, True): q = dans(fouille(h), B[(B.f == 1) & B.sortie.notna()] if "sortie" in B else B[B.f == 1]); print("sorties 2025-2030 dans les blocs fouillés, haut =", h, f"{q.mean():.1%}", "de", f"{q.min():.0%} à {q.max():.0%}")
