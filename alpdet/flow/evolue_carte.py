"""Figure : zone de recherche actuelle contre modèle à surface mobile (pour information). python -m alpdet.flow.evolue_carte"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .searchmap import BG, INK, SUB, font
from .zones import OUT, W as DIR, densite, fouille, zone
from .zones_carte import C0, C1, H, K, R0, R1, W, fini, fond, mot

if __name__ == "__main__":
    B = pd.read_pickle(DIR / "sorties_evolue.pkl"); a, b, F = zone(np.load(DIR / "densites.npz")["p1"], .8), zone(densite(B[B.f == 1]), .8), fouille(); g = lambda m: np.repeat(np.repeat(m, 2 * K, 0), 2 * K, 1)[R0 * K:R1 * K, C0 * K:C1 * K]
    L = [(a & b, (12, 50, 105), "in both"), (a & ~b, (130, 185, 244), "current map only"), (b & ~a & F, (248, 190, 150), "moving-surface model only, photos already searched"), (b & ~a & ~F, (214, 78, 18), "moving-surface model only, not searched yet")]
    o, s, ic = fond()
    for m, c, _ in L: m = g(m); o[m] = o[m] * .1 + np.array(c) * .9
    A = fini(o, s, ic); d = ImageDraw.Draw(A)
    for e, n, t in ((2623500, 1091150, "Gorner tongue"), (2630050, 1087250, "Grenz glacier"), (2632700, 1091950, "Gorner glacier")): mot(d, e, n, t, font(20, True))
    M, TP = 34, 166; S = Image.new("RGB", (2 * M + W, TP + H + 250), BG); d = ImageDraw.Draw(S); d.text((M, 22), "How the Gorner zone could shift", font=font(36, True), fill=INK)
    for i, t in enumerate(("Areas holding 80 % of simulated exits, 2025-2030. The moving-surface model brings objects", "out higher up, so only about half of its exits fall in the current zone.", "Trial result: it did not pass the test set beforehand. The current map stays.")): d.text((M, 72 + 28 * i), t, font=font(21, i == 2), fill=INK if i == 2 else SUB)
    S.paste(A, (M, TP)); d.rectangle((M, TP, M + W, TP + H), outline=(170, 174, 180)); z = 2000 / 50 * K; d.line((M + W - 20 - z, TP + H - 18, M + W - 20, TP + H - 18), fill=INK, width=4); d.text((M + W - 20 - z / 2, TP + H - 34), "2 km", font=font(18), fill=INK, anchor="mm"); y = TP + H + 18
    for m, c, t in L: d.rectangle((M, y, M + 30, y + 24), fill=c); d.text((M + 42, y), f"{t} ({m.sum() * .01:.1f} km²)", font=font(20), fill=INK); y += 36; print(t, round(m.sum() * .01, 2))
    d.text((M, y + 10), "Losses from 1983 to 2024 above 2,900 m, 20 m deep crevasse. Neither model has been checked on a real Gorner find.", font=font(16), fill=SUB); d.text((M, y + 34), "Height data: swisstopo. Ice thickness: ETH Zurich. Snow: GLAMOS. Melt: Renaud (1952). Photos searched by AI.", font=font(16), fill=SUB)
    S.save(OUT / "essai_surface_mobile_gorner.png"); print(S.size)
