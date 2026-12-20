"""Figure des trois fouilles (zone de sortie, langue, haut) : blocs fouillés, zone à 80 % du modèle à surface mobile, cas les moins ordinaires de la troisième. python -m alpdet.zone_map_tout"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from . import zone as Z
from .flow import data as D
from .flow.history import FILE
from .flow.searchmap import BG, INK, SUB, base, font
from .flow.zones import W as TRAVAIL, densite, zone
from .zone_follow import small

BLEU, ORANGE, VERT, OL = (42, 120, 214), (235, 104, 52), (27, 175, 122), Z.ROOT / "outputs" / "zone_haut"
# (année, numéro de candidat, largeur en m, titre, lecture par l'IA)
L = [(2023, 94, 12, "Straight grey line", "Probably silt in a groove."), (2023, 209, 12, "Brown patch in shade", "Stone or silt, not settled."), (2023, 100, 12, "Lone pale patch", "Stone or silt, not settled."),
     (2020, 40, 12, "Two bright dots", "Sunlight in a shadow."), (2020, 22, 12, "Ochre stone", "Same colour as rock nearby."), (2020, 122, 12, "Dark stone in shade", "Among other stones.")]

if __name__ == "__main__":
    Z.LANGUE, Z.HAUT = False, False; b1 = Z.blocks(4); Z.LANGUE = True; b2 = Z.blocks(); Z.LANGUE, Z.HAUT = False, True; b3 = Z.blocks(); A = b1 + b2 + b3; e0, e1, n0, n1 = min(b[0] for b in A), max(b[0] for b in A) + 250, min(b[1] for b in A), max(b[1] for b in A) + 250
    c0, c1, r0, r1 = max(0, int((e0 - D.E0) // 50) - 4), int((e1 - D.E0) // 50) + 4, max(0, int((D.N1 - n1) // 50) - 2), min(D.NY, int((D.N1 - n0) // 50) + 2); k = 8
    img, _ = base(k, r0, r1, c0, c1); o = img.astype(float); ice = np.load(FILE)["H"][3] > 5; ic = ndi.zoom(ice[r0:r1, c0:c1].astype(float), k, order=1) > .5; o[ic] = o[ic] * .25 + np.array((246, 248, 250)) * .75
    xy = lambda e, n: (((e - D.E0) / 50 - c0) * k, ((D.N1 - n) / 50 - r0) * k)
    for S, c in ((b1, BLEU), (b2, ORANGE), (b3, VERT)):
        for e, n in S: x, y = (int(v) for v in xy(e, n + 250)); s = np.s_[max(y, 0):y + 5 * k, max(x, 0):x + 5 * k]; o[s] = o[s] * .62 + np.array(c) * .38
    ed = ic ^ ndi.binary_erosion(ic, iterations=2); o[ed] = (90, 100, 110); h, w = o.shape[:2]; T, S, gap = 150, 250, 18; W = 30 + w + 40 + 2 * (S + gap) + 30; P = Image.new("RGB", (W, T + max(h, 3 * (S + 78)) + 130), BG); P.paste(Image.fromarray(o.clip(0, 255).astype(np.uint8)), (30, T)); d = ImageDraw.Draw(P)
    for e, n in A: x, y = xy(e, n + 250); d.rectangle((30 + x, T + y, 30 + x + 5 * k, T + y + 5 * k), outline=(110, 118, 126))
    B = pd.read_pickle(TRAVAIL / "sorties_evolue.pkl"); m = zone(densite(B[B.f == 1]), .8); m = np.repeat(np.repeat(m, 2 * k, 0), 2 * k, 1)[r0 * k:r1 * k, c0 * k:c1 * k]; m = np.pad(m, ((0, h - m.shape[0]), (0, w - m.shape[1]))); t = m ^ ndi.binary_erosion(m, iterations=3, border_value=1); P.paste(Image.new("RGB", (w, h), INK), (30, T), Image.fromarray((t * 255).astype(np.uint8)))
    N = sum(len(pd.read_csv(Z.ROOT / "outputs" / z / f"{f}_{y}.csv")) for z in ("zone", "zone_langue", "zone_haut") for f in ("couleur", "longs") for y in (2020, 2023)); print("taches regardées", N)
    d.text((30, 26), "Gorner: no equipment found in any of the three search areas", font=font(38, True), fill=INK)
    d.text((30, 78), f"{N:,} coloured spots in the 2020 and 2023 photos, all checked by eye by the AI. The six oddest from the new area are shown.", font=font(23), fill=SUB)
    d.text((30, 108), "This only covers bright objects of about 1.5 m or more. Grey, white and black objects were not searched for.", font=font(23), fill=SUB)
    for i, (y, a, m, t, u) in enumerate(L):
        q = pd.read_csv(OL / f"couleur_{y}.csv").loc[a]; a, b = q.E, q.N
        x0, y0 = 30 + w + 40 + i % 2 * (S + gap + 12), T + i // 2 * (S + 78); P.paste(small(y, a, b, m, .1).resize((S, S), Image.LANCZOS), (x0, y0)); d.ellipse((x0 + 8, y0 + 8, x0 + 42, y0 + 42), fill=INK); d.text((x0 + 25, y0 + 25), str(i + 1), font=font(22, True), fill="white", anchor="mm")
        d.text((x0, y0 + S + 6), t, font=font(17, True), fill=INK); d.text((x0, y0 + S + 28), u, font=font(16), fill=SUB); d.text((x0, y0 + S + 48), f"{y}   E {a:.0f}  N {b:.0f}   {m} m wide", font=font(14), fill=SUB); L[i] = xy(a, b)
    for i, (x, v) in enumerate(L):
        x, v = x + 30, v + T
        for p in range(i):
            u = np.array((x - L[p][0], v - L[p][1])); g = np.hypot(*u)
            if g < 32: x, v = np.array(L[p]) + u / max(g, 1) * 33
        L[i] = (x, v); d.ellipse((x - 15, v - 15, x + 15, v + 15), fill=INK, outline="white", width=2); d.text((x, v), str(i + 1), font=font(19, True), fill="white", anchor="mm")
    y = P.size[1] - 102; x = 30
    for c, t in ((BLEU, f"First search ({len(b1) * .0625:.1f} km²)"), (ORANGE, f"Tongue ({len(b2) * .0625:.1f} km²)"), (VERT, f"Added now ({len(b3) * .0625:.1f} km²)")): d.rectangle((x, y, x + 34, y + 26), fill=tuple(int(.62 * 248 + .38 * v) for v in c), outline=(110, 118, 126)); d.text((x + 44, y), t, font=font(22), fill=INK); x += 80 + int(d.textlength(t, font=font(22)))
    d.rectangle((x, y, x + 34, y + 26), outline=INK, width=3); d.text((x + 44, y), "Where 80% of objects should surface, 2025–2030", font=font(22), fill=INK)
    q = 1000 / 50 * k; d.line((50 + 0, T + h - 24, 50 + q, T + h - 24), fill=INK, width=4); d.text((50 + q / 2, T + h - 42), "1 km", font=font(20), fill=INK, anchor="mm")
    d.text((30, y + 48), "Photos: swisstopo SWISSIMAGE, 15 August 2020 and 7 September 2023. Black outline: trial model with a moving ice surface, not the main map. Picture readings are the AI's, not ground truth.", font=font(19), fill=SUB); P.save(OL / "recherche_tout.png"); print(P.size)
