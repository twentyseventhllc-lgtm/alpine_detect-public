"""Carte actuelle contre modèle à surface mobile. Pour information : la règle fixée d'avance (3 scénarios sur 4) n'est pas remplie."""
import numpy as np
import pandas as pd

from alpdet.flow.gorner_evolue import SCEN, W
from alpdet.flow.zones import dans, densite, ecarts, fouille, zone

z = np.load(W / "densites.npz"); p1 = z["p1"]; F = fouille(); A = pd.read_pickle(W / "sorties.pkl"); B = pd.read_pickle(W / "sorties_evolue.pkl"); P0, P1 = pd.read_pickle(W / "perte1990.pkl"), pd.read_pickle(W / "perte1990_evolue.pkl"); o = zone(p1, .8); q = lambda d: np.percentile(d.z1, [5, 25, 50, 75, 95]).round(0).astype(int).tolist()
print("carte actuelle : 80 %", round(o.sum() * .01, 1), "km2 ; altitudes p5/25/50/75/95", q(A[A.f == 1]), "; sorties par version", round(len(A[A.f == 1]) / 48))
for i, n in enumerate(SCEN):
    b = B[(B.f == 0) & (B.scenario == i)]; print(f"{n:15s} {len(b)} sorties ; altitudes {q(b)} ; dans la zone 80 % actuelle {dans(o, b).mean():.0%}, zone 50 % {dans(zone(p1, .5), b).mean():.0%}, zone 95 % {dans(zone(p1, .95), b).mean():.0%} ; dans les blocs déjà fouillés {dans(F, b).mean():.0%}")
b = B[B.f == 1]; d = densite(b); y = zone(d, .8); print(f"central, 12 tirages d'erreur : zone 80 % {y.sum() * .01:.1f} km2, en commun avec l'actuelle {(y & o).sum() * .01:.1f} km2 ; déjà fouillée à {F[y].mean():.0%} ; sorties dans la zone 80 % actuelle {dans(o, b).mean():.0%} (min {dans(o, b).min():.0%}), dans les blocs fouillés {dans(F, b).mean():.0%} (min {dans(F, b).min():.0%})")
k = ["E0", "N0"]; a = P0[(P0.f == 0) & (P0.scenario == 1)]
for i, n in enumerate(SCEN): m = a.merge(P1[(P1.f == 0) & (P1.scenario == i)], on=k, suffixes=("_a", "_b")); c = m.dropna(subset=["sortie_a", "sortie_b"]); r = np.hypot(c.E1_a - c.E1_b, c.N1_a - c.N1_b); print(f"même perte en 1990, {n} contre ancien scénario central : {len(c)} cas, sortie déplacée de {r.median():.0f} m (médiane), {r.quantile(.9):.0f} m (p90) ; année {(c.sortie_b - c.sortie_a).median():+.0f} ans (|.| {(c.sortie_b - c.sortie_a).abs().median():.0f})")
