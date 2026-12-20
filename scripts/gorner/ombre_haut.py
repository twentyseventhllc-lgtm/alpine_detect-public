"""Que voit-on à l'ombre et au soleil, en 2023 et en 2020 ? Mêmes objets plantés que zone._inj."""
import sys, numpy as np, pandas as pd, cv2
from concurrent.futures import ProcessPoolExecutor
from alpdet import zone as Z
VRAI = Z.load          # gardé une fois pour toutes : un processus traite plusieurs années


def ombre(img):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 6); return (g[..., 2] > 1.25 * g[..., 0]) & (g.mean(2) < 130)
def job(a):
    y, b, s = a; Z.load = lambda _, e, n: VRAI(y, e, n); o = Z._inj((b, s)); m = ombre(VRAI(y, *b)); o["ombre"] = m[o.cy.astype(int), o.cx.astype(int)]; o["annee"] = y; return o, m.mean()
if __name__ == "__main__":
    J = [(y, b, i) for y in (2023, 2020) for i, b in enumerate(Z.blocks())]
    with ProcessPoolExecutor(12) as ex: R = list(ex.map(job, J))
    d = pd.concat([r[0] for r in R]); d.to_csv(Z.OUT / "injection_ombre.csv", index=False, float_format="%.2f"); VIF = ["rouge", "orange", "jaune", "rose", "bleu", "vert"]
    for y in (2023, 2020): print(y, "part à l'ombre", f"{np.mean([r[1] for r, j in zip(R, J) if j[0] == y]):.0%}")
    d["g"] = np.where(d.color.isin(["rouge", "orange", "jaune", "rose"]), "vives chaudes", np.where(d.color.isin(["bleu", "vert"]), "bleu et vert", "délavées")); print((100 * d.pivot_table(index=["annee", "ombre", "g"], columns="length_m", values="vu")).round(0).to_string())
