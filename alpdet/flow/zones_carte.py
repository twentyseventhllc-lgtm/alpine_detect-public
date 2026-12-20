"""Figure : zones de sortie avec l'erreur de trajet, et dispersion d'une perte unique. python -m alpdet.flow.zones_carte (après zones calcul et bilan)"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from . import data as D
from .history import FILE
from .searchmap import BG, INK, SUB, base, font
from .zones import OUT, W as DIR, ecarts, zone

Z3 = [(.95, (150, 197, 246), "95 %"), (.8, (51, 130, 225), "80 %"), (.5, (12, 50, 105), "half")]
COL = [(37, 125, 224), (226, 92, 28), (0, 150, 120)]; OLD = (226, 92, 28)
R0, R1, C0, C1, K = 4, 165, 0, 238, 4; W, H = (C1 - C0) * K, (R1 - R0) * K
xy = lambda e, n: (((np.asarray(e) - D.E0) / 50 - C0) * K, ((D.N1 - np.asarray(n)) / 50 - R0) * K)


def fond():
    img, s = base(K, R0, R1, C0, C1); o = img.astype(float); ic = ndi.zoom((np.load(FILE)["H"][3] > 5)[R0:R1, C0:C1].astype(float), K, order=1) > .5; o[ic] = o[ic] * .2 + np.array((247, 249, 251)) * .8; return o, s, ic


def fini(o, s, ic):
    for z in range(2400, 4600, 200): f = s - z; ed = (np.sign(f) != np.sign(np.roll(f, 1, 0))) | (np.sign(f) != np.sign(np.roll(f, 1, 1))); o[ed] = o[ed] * .72 + np.array((90, 90, 90)) * .28
    o[ic ^ ndi.binary_erosion(ic, iterations=1)] = (110, 118, 128); return Image.fromarray(o.clip(0, 255).astype(np.uint8))


def mot(d, e, n, t, f, c=INK, dx=0, dy=0, anc="la"): x, y = xy(e, n); d.text((float(x) + dx, float(y) + dy), t, font=f, fill=c, anchor=anc, stroke_width=4, stroke_fill="white")


if __name__ == "__main__":
    q = np.load(DIR / "densites.npz"); P = pd.read_pickle(DIR / "perte1990.pkl"); P = P[P.f == 1]; g = lambda m: np.repeat(np.repeat(m, 2 * K, 0), 2 * K, 1)[R0 * K:R1 * K, C0 * K:C1 * K]
    o, s, ic = fond()
    for part, c, _ in Z3: m = g(zone(q["p1"], part)); o[m] = o[m] * .12 + np.array(c) * .88
    m = g(q["ancienne"]); ed = m ^ ndi.binary_erosion(m, iterations=2); A = fini(o, s, ic); a = np.array(A); a[ed] = OLD; A = Image.fromarray(a); d = ImageDraw.Draw(A); f = font(20, True)
    for e, n, t in ((2623300, 1090350, "Tongue: older losses"), (2630050, 1087350, "Grenz glacier"), (2632700, 1091950, "Gorner glacier")): mot(d, e, n, t, f)
    E = ecarts(P); med = E[["travers", "long"]].median(); E["r"] = np.hypot(np.log(E.travers / med.travers), np.log(E.long / med.long)); E = E[(E.z0 > 3250) & (E.z0 < 3700) & (E.n >= 44)]; X = []
    # trois exemples proches de la dispersion médiane, dans des branches différentes (au moins 2 km entre eux)
    for _, r in E.sort_values("r").iterrows():
        if all(np.hypot(r.E0 - u.E0, r.N0 - u.N0) > 2000 for u in X): X.append(r)
        if len(X) == 3: break
    X = sorted(X, key=lambda r: r.N0); B = fini(*fond()); d = ImageDraw.Draw(B); T = []
    for r, c in zip(X, COL):
        h = P[(P.E0 == r.E0) & (P.N0 == r.N0)]; k = h[h.sortie.notna()]
        for e, n in zip(k.E1, k.N1): x, y = (float(v) for v in xy(e, n)); d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=c, outline="white")
        x, y = (float(v) for v in xy(r.E0, r.N0)); p = [(x + (11 if j % 2 == 0 else 5) * np.sin(j * np.pi / 5), y - (11 if j % 2 == 0 else 5) * np.cos(j * np.pi / 5)) for j in range(10)]; d.polygon(p, fill=c, outline="white"); a1, a2 = np.percentile(k.sortie, [10, 90]); T.append((c, r.z0, len(k), len(h), a1, a2, r.travers, r.long)); print(dict(r.drop("r")), a1, a2, len(k), len(h))
    M, TP, GP = 34, 142, 36; S = Image.new("RGB", (2 * M + 2 * W + GP, TP + 40 + H + 236), BG); d = ImageDraw.Draw(S); X2 = M + W + GP; y0 = TP + 40
    d.text((M, 22), "Gorner search map, redone with the model's measured path error", font=font(38, True), fill=INK)
    d.text((M, 74), "The search zone barely moves. A single loss is far less certain: its exit spreads over hundreds of metres and several years.", font=font(23), fill=SUB); d.text((M, 104), "Model result. Objects in a 20 m deep crevasse above 2,900 m, every starting place counted equally. Lines: every 200 m of height.", font=font(19), fill=SUB)
    for x, I, t in ((M, A, "All losses, 1983 to 2024: where they surface in 2025-2030"), (X2, B, "Three example losses in 1990: where each could surface")): d.text((x, TP), t, font=font(24, True), fill=INK); S.paste(I, (x, y0)); d.rectangle((x, y0, x + W, y0 + H), outline=(170, 174, 180)); z = 2000 / 50 * K; d.line((x + W - 20 - z, y0 + H - 18, x + W - 20, y0 + H - 18), fill=INK, width=4); d.text((x + W - 20 - z / 2, y0 + H - 34), "2 km", font=font(18), fill=INK, anchor="mm")
    y = y0 + H + 18; d.text((M, y), "Smallest area holding this share of simulated exits:", font=font(20), fill=INK); x = M; y += 36
    for part, c, t in Z3[::-1]: d.rectangle((x, y, x + 30, y + 24), fill=c); t2 = f"{t} ({zone(q['p1'], part).sum() * .01:.1f} km²)"; d.text((x + 40, y), t2, font=font(20), fill=INK); x += 70 + d.textlength(t2, font=font(20))
    y += 38; d.rectangle((M, y, M + 30, y + 24), outline=OLD, width=3); d.text((M + 40, y), "zone of the first map (6.5 km²)", font=font(20), fill=INK)
    d.text((M, y + 42), "Caution: on the Aletsch, the model missed the published spot by more than", font=font(20), fill=INK); d.text((M, y + 68), "this error explains. Treat these zones as a guide, not a guarantee.", font=font(20), fill=INK)
    y = y0 + H + 18; d.text((X2, y), "Star: place of loss. Dots: exits in up to 48 versions of the model.", font=font(20), fill=INK); y += 36
    for c, z0, n, N, a1, a2, tr, lo in T: d.ellipse((X2 + 8, y + 6, X2 + 22, y + 20), fill=c); d.text((X2 + 40, y), f"Lost at {round(z0, -1):,.0f} m: out between {a1:.0f} and {a2:.0f}, within {round(tr, -1):.0f} m sideways, {round(lo, -1):.0f} m along", font=font(20), fill=INK); y += 34
    d.text((X2, y + 2), "Years and distances hold 80 % of the exits, measured from the middle. Invented examples, not real cases.", font=font(18), fill=SUB); d.text((M, S.size[1] - 34), "Height data: swisstopo. Ice thickness: ETH Zurich. Snow and melt: GLAMOS. Path error measured on the Aletsch (TanDEM-X speeds, ETH) and the Gorner tongue.", font=font(17), fill=SUB)
    S.save(OUT / "carte_recherche_2025-2030_v2.png"); print(S.size)
