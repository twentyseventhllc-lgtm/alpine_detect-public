"""Figure du cas de l'Aletsch : trajets à rebours de 2012 à 1926. python -m alpdet.flow.aletsch_carte"""
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from . import aletsch as L, aletsch_suivi as S
from .aletsch_sat import sat
from .searchmap import BG, INK, SUB, font

BLUE, ORANGE, AQUA, FAN = (37, 125, 224), (244, 114, 48), (0, 150, 120), (150, 160, 172)
E0, E1, N0, N1, K = 2638600, 2649900, 1144900, 1153100, 0.122          # px par mètre
W, H = int((E1 - E0) * K), int((N1 - N0) * K); xy = lambda e, n: ((np.asarray(e) - E0) * K, (N1 - np.asarray(n)) * K)
HUT = (2640056, 1147246)                                                  # étoile de la figure 2 de l'article
OUT = L.ROOT / "outputs/aletsch"


def fond():
    s, Hg = L.geom(2012.5); gy, gx = np.gradient(s, L.DX); a = np.radians(315); sh = np.clip((1 / np.sqrt(1 + gx ** 2 + gy ** 2)) * (.7 + .7 * (gx * np.sin(a + np.pi / 1) * -1 + gy * np.cos(a) * -1) * -1), 0, 1)
    px, py = np.meshgrid(E0 + (np.arange(W) + .5) / K, N1 - (np.arange(H) + .5) / K); r = lambda f, o=1: ndi.map_coordinates(f, [(L.N1 - py) / 50 - .5, (px - L.E0) / 50 - .5], order=o, mode="nearest")
    g = 150 + 85 * r(sh)[..., None] * np.ones(3); ic = r((Hg > 5).astype(float)) > .5; g[ic] = g[ic] * .18 + np.array((246, 249, 252)) * .82; g[ic ^ ndi.binary_erosion(ic, iterations=1)] = (120, 128, 138); return Image.fromarray(g.clip(0, 255).astype(np.uint8))


def trace(d, e, n, c, w, pointille=False):
    p = list(zip(*[np.round(q, 1) for q in xy(e, n)]))
    if not pointille: d.line(p, fill=c, width=w, joint="curve"); return
    q = np.array(p); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; u = np.arange(0, s[-1], 11); x, y = np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])
    for a, b in zip(x, y): d.ellipse((a - w, b - w, a + w, b + w), fill=c)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); J = json.load(open(S.DIR / "papier_figs.json")); u = np.array([44.0, -121.0]); u /= np.hypot(*u); w = np.array([-u[1], u[0]]); D = np.arange(0, 601, 50.0)
    A, B = S.remonte(S.champ("retenu")), S.remonte(S.champ_sat(vitesse=False), e=L.X2012[0] + D * w[0], n=L.X2012[1] + D * w[1]); fa = S.resume(A); fb = S.resume(B, 6); print(fa, fb, sep="\n")
    Z = sat(); ok = (np.isfinite(Z["u"]) & (np.hypot(Z["u"], Z["v"]) < 400) & (Z["n"] > 15)).astype(float); g = lambda a: ndi.gaussian_filter(np.nan_to_num(a) * ok, 1) / np.maximum(ndi.gaussian_filter(ok, 1), 1e-3); fu, fv = g(Z["u"]), g(Z["v"]); e, n = L.X2012; P = [(e, n)]
    while len(P) < 500:                                                   # ligne d'écoulement mesurée, remontée par pas de 25 m, sans aucun modèle
        a, b = float(L.at(fu, e, n)), float(L.at(fv, e, n)); q = np.hypot(a, b)
        if q < 3: break
        e, n = e - 25 * a / q, n - 25 * b / q; P.append((e, n))
    P = np.array(P); M = fond(); d = ImageDraw.Draw(M); fin = lambda R, i: int(np.argmin(np.abs(R["t"] - R["fin"][i]))) + 1
    for i in range(len(D)): k = fin(B, i); trace(d, B["E"][:k, i], B["N"][:k, i], FAN, 2)
    trace(d, P[:, 0], P[:, 1], AQUA, 3, True); k = fin(B, 6); trace(d, B["E"][:k, 6], B["N"][:k, 6], ORANGE, 5); ka = fin(A, 0); trace(d, A["E"][:ka, 0], A["N"][:ka, 0], BLUE, 5); trace(d, J["E"], J["N"], INK, 5)
    R = [(330, 420), (620, 593), (588, 647), (297, 476)]; R = [tuple(float(v) for v in xy(L.X1926[0] + (x - 440) * 4.794, L.X1926[1] - (y - 498) * 4.790)) for x, y in R]; d.line(R + R[:1], fill=INK, width=3)
    rond = lambda e, n, c, r=8: (lambda x, y: d.ellipse((x - r, y - r, x + r, y + r), fill=c, outline="white", width=2))(*[float(v) for v in xy(e, n)])
    rond(*L.X1926, INK); rond(fa["E"], fa["N"], BLUE); rond(fb["E"], fb["N"], ORANGE); rond(*L.X2012, INK, 11)
    F, G = font(21, True), font(19)

    def mot(e, n, dx, dy, t, f=G, c=INK, anc="la"): x, y = (float(v) for v in xy(e, n)); d.text((x + dx, y + dy), t, font=f, fill=c, anchor=anc, stroke_width=4, stroke_fill="white")
    mot(*L.X2012, -18, 4, "Found 27 June 2012", F, anc="ra"); mot(*L.X1926, 22, -14, "Paper: 1926", F); mot(fa["E"], fa["N"], -14, 12, "Ours: reaches the", F, BLUE, "ra"); mot(fa["E"], fa["N"], -14, 36, f"surface in {fa['fin']:.0f}", F, BLUE, "ra")
    mot(fb["E"], fb["N"], -60, -62, "Ours, started", F, (190, 80, 25)); mot(fb["E"], fb["N"], -60, -38, "300 m further out", F, (190, 80, 25)); mot(2645700, 1150700, 0, 0, "Konkordiaplatz", G, SUB, "ma")
    x, y = (float(v) for v in xy(*HUT)); d.polygon([(x, y - 11), (x - 10, y + 8), (x + 10, y + 8)], fill=INK, outline="white"); mot(*HUT, 16, -10, "Hollandia hut, where they set out")
    Q, T, X, PW = 34, 138, 34 + W + 46, 560; I = Image.new("RGB", (X + PW + 30, T + H + 120), BG); I.paste(M, (Q, T)); d = ImageDraw.Draw(I); d.rectangle((Q, T, Q + W, T + H), outline=(170, 174, 180))
    d.text((Q, 22), "Aletsch, 1926 to 2012: our model misses the paper's spot from the exact find point", font=font(38, True), fill=INK)
    d.text((Q, 78), "All paths run backward from the find. Starting 300 m further out on the tongue brings our model close to the paper's spot: a sideways error that size can explain the gap.", font=font(22), fill=SUB)
    z = T + H - 22; d.line((Q + W - 24 - 2000 * K, z, Q + W - 24, z), fill=INK, width=4); d.text((Q + W - 24 - 1000 * K, z - 16), "2 km", font=G, fill=INK, anchor="mm")
    x, y = Q, T + H + 18
    for c, t, pt in ((INK, "Jouvet & Funk 2014 (box: their uncertainty)", 0), (BLUE, "our model, exact find point", 0), (ORANGE, "our model + satellite directions, 300 m out", 0)): d.line((x, y + 13, x + 34, y + 13), fill=c, width=5); d.text((x + 44, y), t, font=G, fill=INK); x += 80 + d.textlength(t, font=G)
    x, y = Q, y + 36
    for c, t in ((AQUA, "flow line from measured speeds only (satellite, 2011-2019)"), (FAN, "same model, start moved in 50 m steps from 0 to 600 m out")):
        if c == AQUA: [d.ellipse((x + q, y + 10, x + q + 6, y + 16), fill=c) for q in (0, 14, 28)]
        else: d.line((x, y + 13, x + 34, y + 13), fill=c, width=2)
        d.text((x + 44, y), t, font=G, fill=INK); x += 80 + d.textlength(t, font=G)
    # profondeur au cours du temps
    gx, gy, gw, gh = X + 62, T + 78, PW - 90, 420; tx = lambda t: gx + (t - 1926) / 86.5 * gw; ty = lambda p: gy + p / 260 * gh; d.text((X, T), "Depth below the ice surface", font=font(25, True), fill=INK); d.text((X, T + 34), "metres, by year", font=G, fill=SUB)
    for p in range(0, 251, 50): d.line((gx, ty(p), gx + gw, ty(p)), fill=(222, 226, 231), width=1); d.text((gx - 10, ty(p)), str(p), font=G, fill=SUB, anchor="rm")
    for t in range(1930, 2011, 20): d.text((tx(t), gy + gh + 22), str(t), font=G, fill=SUB, anchor="mm")
    pr = np.array(J["surface"]) - np.array(J["traj"]); an = np.array(J["an"]); d.line([(tx(1926.2), ty(26))] + [(tx(t), ty(max(p, 0))) for t, p in zip(an, pr) if 1927 <= t < 2006] + [(tx(2012.5), ty(8))], fill=INK, width=4, joint="curve")
    d.line([(tx(t), ty(p)) for t, p in zip(A["t"][:ka], A["prof"][:ka, 0])], fill=BLUE, width=4, joint="curve"); d.line([(tx(t), ty(p)) for t, p in zip(B["t"][:k], B["prof"][:k, 6])], fill=ORANGE, width=4, joint="curve")
    y = gy + gh + 62
    for t, b in (("Straight comparison", True), (f"Exact find point: {fa['dist'] / 1000:.1f} km from the paper's spot,", False), (f"and at the surface {fa['fin'] - 1926.2:.0f} years too late.", False), (f"300 m further out: {fb['dist']:.0f} m from it, {fb['dts']:.0f} m deep in 1926.", False), ("The 300 m was chosen after seeing the paper's path:", False), ("it shows a likely cause and is not a success.", False), ("The true place of death is not known:", True), ("the paper's spot is a model result too.", False)): d.text((X, y), t, font=font(23, b), fill=INK if b else SUB); y += 33
    I.save(OUT / "aletsch_1926_2012.png"); print(I.size)
