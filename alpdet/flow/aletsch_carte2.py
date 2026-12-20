"""Figure : l'écart de l'Aletsch avant et après conservation de la glace. python -m alpdet.flow.aletsch_carte2"""
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from . import aletsch as L, aletsch_masse as M, aletsch_suivi as S
from .aletsch_carte import BLUE, H, K, ORANGE, OUT, W, fond, trace, xy
from .searchmap import BG, INK, SUB, font

if __name__ == "__main__":
    J = json.load(open(S.DIR / "papier_figs.json")); A, B = S.remonte(S.champ("retenu")), S.remonte(M.champ(M.corrige()[0])); fa, fb = S.resume(A), S.resume(B); C = json.load(open(S.DIR / "masse_essais.json"))["cas"]
    e0, e1 = pd.read_csv(S.DIR / "ensemble.csv").query("graine > 0"), pd.read_csv(S.DIR / "ensemble_conserve.csv"); I0 = fond(); d = ImageDraw.Draw(I0); fin = lambda R: int(np.argmin(np.abs(R["t"] - R["fin"][0]))) + 1
    for q, c in ((e0, (150, 190, 240)), (e1, (250, 178, 130))):
        for e, n in zip(q.E, q.N): x, y = (float(v) for v in xy(e, n)); d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=c, outline="white")
    trace(d, A["E"][:fin(A), 0], A["N"][:fin(A), 0], BLUE, 5); trace(d, B["E"][:fin(B), 0], B["N"][:fin(B), 0], ORANGE, 5); trace(d, J["E"], J["N"], INK, 5)
    rond = lambda e, n, c, r=9: (lambda x, y: d.ellipse((x - r, y - r, x + r, y + r), fill=c, outline="white", width=2))(*[float(v) for v in xy(e, n)]); rond(*L.X1926, INK); rond(fa["E"], fa["N"], BLUE); rond(fb["E"], fb["N"], ORANGE); rond(*L.X2012, INK, 11); F, G = font(21, True), font(19)

    def mot(e, n, dx, dy, t, f=F, c=INK, anc="la"): x, y = (float(v) for v in xy(e, n)); d.text((x + dx, y + dy), t, font=f, fill=c, anchor=anc, stroke_width=4, stroke_fill="white")
    mot(*L.X2012, -18, 4, "Found 27 June 2012", anc="ra"); mot(*L.X1926, 4, -36, "Paper: 1926"); mot(fa["E"], fa["N"], 18, 8, "Before", c=BLUE); mot(fb["E"], fb["N"], -8, 14, "After", c=(190, 80, 25), anc="ra"); mot(2645700, 1150700, 0, 0, "Konkordiaplatz", G, SUB, "ma")
    Q, T, X, PW = 34, 138, 34 + W + 46, 590; I = Image.new("RGB", (X + PW + 30, T + H + 96), BG); I.paste(I0, (Q, T)); d = ImageDraw.Draw(I); d.rectangle((Q, T, Q + W, T + H), outline=(170, 174, 180)); z = T + H - 22; d.line((Q + W - 24 - 2000 * K, z, Q + W - 24, z), fill=INK, width=4); d.text((Q + W - 24 - 1000 * K, z - 16), "2 km", font=G, fill=INK, anchor="mm")
    d.text((Q, 22), "Why our model missed on the Aletsch: its ice flow broke the snow budget", font=font(38, True), fill=INK)
    d.text((Q, 78), f"Made to move only the ice that snow and melt allow, the path from the exact find point ends {fb['dist']:.0f} m from the paper's spot instead of {fa['dist'] / 1000:.1f} km.", font=font(22), fill=SUB)
    x, y = Q, T + H + 18
    for c, t in ((INK, "Jouvet & Funk 2014"), (BLUE, "our model, before"), (ORANGE, "our model, ice conserved")): d.line((x, y + 13, x + 34, y + 13), fill=c, width=5); d.text((x + 44, y), t, font=G, fill=INK); x += 76 + d.textlength(t, font=G)
    for c, t in (((150, 190, 240), "200 runs with random errors, before"), ((250, 178, 130), "and after")): d.ellipse((x, y + 7, x + 12, y + 19), fill=c); d.text((x + 20, y), t, font=G, fill=INK); x += 44 + d.textlength(t, font=G)
    d.text((Q, y + 38), "Snow and melt: GLAMOS. Ice thickness and satellite speeds: ETH Zurich. Height data: swisstopo.", font=font(17), fill=SUB)
    # distance au point de l'article pour les dix réglages de la glace
    R = [("retenu", "chosen settings"), ("A80", "stiffer ice"), ("A120", "softer ice"), ("langue", "tuned on tongue only"), ("article", "paper's settings"), ("surf-", "past surface lower"), ("surf+", "past surface higher"), ("lit+", "15 % thicker ice"), ("lent", "much too slow"), ("rapide", "much too fast")]
    d.text((X, T), "Distance from the paper's spot", font=font(25, True), fill=INK); d.text((X, T + 34), "km, for ten versions of the ice settings", font=G, fill=SUB); gx, gw, gy = X + 206, PW - 226, T + 78; tx = lambda v: gx + v / 4.2 * gw
    for v in range(5): d.line((tx(v), gy, tx(v), gy + 34 * len(R)), fill=(222, 226, 231)); d.text((tx(v), gy + 34 * len(R) + 16), str(v), font=G, fill=SUB, anchor="mm")
    for j, (k, t) in enumerate(R):
        y = gy + 17 + 34 * j; a, b = C[f"brut {k}"]["dist"] / 1000, C[f"corrigé {k}"]["dist"] / 1000; d.text((gx - 14, y), t, font=G, fill=INK, anchor="rm"); d.line((tx(b), y, tx(a), y), fill=(205, 210, 217), width=3)
        for v, c in ((a, BLUE), (b, ORANGE)): d.ellipse((tx(v) - 7, y - 7, tx(v) + 7, y + 7), fill=c, outline="white", width=2)
    y = gy + 34 * len(R) + 60; p = lambda q: 100 * (q.dist < 1500).mean()
    for t, b in (("With random errors added", True), (f"Runs ending within 1.5 km: {p(e0):.0f} % before, {p(e1):.0f} % after.", False), ("What is still wrong", True), ("The corrected tongue is about twice as fast as the", False), ("satellite shows for 2011-2019, so dates along the", False), (f"path are off. It stays shallower too: {fb['prof_max']:.0f} m at most,", False), ("against 250 m in the paper.", False), ("The true place of death is not known:", True), ("the paper's spot is a model result too.", False)): d.text((X, y + (10 if b else 0)), t, font=font(22, b), fill=INK if b else SUB); y += 42 if b else 32
    I.save(OUT / "aletsch_1926_2012_v2.png"); print(I.size, fa["dist"], fb["dist"], p(e0), p(e1))
