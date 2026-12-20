"""Figure de la recherche dans la zone : carte des blocs fouillés, endroits regardés de près et lecture de chacun. python -m alpdet.zone_map"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .flow import data as D
from .flow.history import FILE
from .flow.searchmap import BG, INK, RAMP, SUB, base, font
from .zone import OUT, blocks, zone
from .zone_follow import small

# (année, numéro dans couleur_<année>.csv, lecture par l'IA)
L = [(2023, 1249, "Rust patch, not identified", "1.4 m, off the ice, there in 2017."), (2023, 159, "Silty meltwater pool", "Smooth, flat colour, in a hollow."), (2023, 1318, "Rock ledge in thinning snow", "Same brown as the rock around it."),
     (2023, 1281, "Reddish stone", "On rock the ice has just left."), (2020, 145, "Ochre boulder", "Square block on the ice."), (2020, 417, "Ochre stone at a crack", "Not seen again in 2023."),
     (2023, 382, "Ochre boulder", "On bare ice."), (2023, 897, "Blue shade behind a boulder", "Strongest colour of all, 2023."), (2023, 1293, "Green patch on new rock", "Natural. Cause unknown.")]

if __name__ == "__main__":
    a, X, Y = zone(); r0, r1, c0, c1 = 3, 125, 50, 206; k = 8; img, s = base(k, r0, r1, c0, c1); o = img.astype(float); ice = np.load(FILE)["H"][3] > 5; ic = ndi.zoom(ice[r0:r1, c0:c1].astype(float), k, order=1) > .5
    o[ic] = o[ic] * .25 + np.array((246, 248, 250)) * .75; m = ndi.zoom((a >= 4)[r0:r1, c0:c1].astype(float), k, order=0) > .5; o[m] = o[m] * .35 + np.array(RAMP[2]) * .65; ed = ic ^ ndi.binary_erosion(ic, iterations=2); o[ed] = (90, 100, 110)
    w, h = o.shape[1], o.shape[0]; T = 150; S = 250; gap = 18; W = 30 + w + 40 + 3 * (S + gap) + 12; P = Image.new("RGB", (W, T + max(h, 3 * (S + 78)) + 120), BG); P.paste(Image.fromarray(o.clip(0, 255).astype(np.uint8)), (30, T)); d = ImageDraw.Draw(P)
    xy = lambda e, n: (30 + ((e - D.E0) / 50 - c0) * k, T + ((D.N1 - n) / 50 - r0) * k)
    for e, n in blocks(4): x, y = xy(e, n + 250); d.rectangle((x, y, x + 5 * k, y + 5 * k), outline=(60, 70, 80))
    C = {y: pd.read_csv(OUT / f"couleur_{y}.csv") for y in (2020, 2023)}
    d.text((30, 26), "Gorner search zone: no equipment found in the 2020 and 2023 photos", font=font(38, True), fill=INK)
    d.text((30, 78), f"{len(C[2020]) + len(C[2023]):,} coloured spots flagged by the detector, all checked by eye by the AI. These nine looked least ordinary.", font=font(23), fill=SUB)
    d.text((30, 108), "A clean result only covers bright objects of about 1.5 m or more. Grey, white and black objects were not searched for.", font=font(23), fill=SUB)
    for i, (y, j, t, u) in enumerate(L):
        q = C[y].loc[j]; x0 = 30 + w + 40 + i % 3 * (S + gap); y0 = T + i // 3 * (S + 78); P.paste(small(y, q.E, q.N, 12 if j in (1249, 1281, 897) else 20, .1).resize((S, S), Image.LANCZOS), (x0, y0))
        d.ellipse((x0 + 8, y0 + 8, x0 + 42, y0 + 42), fill=INK); d.text((x0 + 25, y0 + 25), str(i + 1), font=font(22, True), fill="white", anchor="mm"); d.text((x0, y0 + S + 6), t, font=font(17, True), fill=INK); d.text((x0, y0 + S + 28), u, font=font(16), fill=SUB); d.text((x0, y0 + S + 48), f"{y}   E {q.E:.0f}  N {q.N:.0f}", font=font(14), fill=SUB)
        x, v = xy(q.E, q.N); L[i] = (x, v)
    for i, (x, v) in enumerate(L):
        for p in range(i):
            if np.hypot(x - L[p][0], v - L[p][1]) < 30: v = L[p][1] + 32
        L[i] = (x, v); d.ellipse((x - 15, v - 15, x + 15, v + 15), fill=INK, outline="white", width=2); d.text((x, v), str(i + 1), font=font(19, True), fill="white", anchor="mm")
    y = P.size[1] - 92; d.rectangle((30, y, 64, y + 26), fill=tuple(int(.35 * 245 + .65 * c) for c in RAMP[2])); d.text((74, y), "All 4 model versions agree", font=font(22), fill=INK); d.rectangle((380, y, 414, y + 26), outline=(60, 70, 80), width=2); d.text((424, y), f"Photo blocks searched ({len(blocks(4)) * .0625:.1f} km²)", font=font(22), fill=INK)
    q = 1000 / 50 * k; d.line((30 + w - q, y + 6, 30 + w, y + 6), fill=INK, width=4); d.text((30 + w - q / 2, y + 26), "1 km", font=font(20), fill=INK, anchor="mm"); d.text((30, y + 44), "Photos: swisstopo SWISSIMAGE, 15 August 2020 and 7 September 2023. Small pictures are 12 or 20 m wide. Readings are the AI's, not ground truth.", font=font(19), fill=SUB)
    P.save(OUT / "recherche_zone.png"); print(P.size)
