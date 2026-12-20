"""Vitesses annuelles 1949-1950 sur tout le Gorner, relevées à la main sur la carte 22 de Renaud (1952), J. Glaciol. 2(11), p. 55.

Relevé en pixels sur deux agrandissements : pied et pointe de flèche, et valeur écrite (cm/jour) quand elle est lisible sans doute.
Contrôle du relevé : longueur de flèche / valeur écrite doit être constante. Géoréférencement : quadrillage de 4 km de la carte (LV03).
Géométrie de 1950, modèle de 1982 au plus tôt : la direction se compare bien, la vitesse seulement en ordre de grandeur.
"""
import numpy as np

# agrandissement 1 : page = (640 + x/5, 960 + y/5) ; agrandissement 2 : page = (340 + x/4.444, 940 + y/4.444)
Z1 = {11: (155, 305, 103, 297, 3.7), 12: (122, 510, 55, 503, 7.5), 13: (100, 642, 22, 635, 8.4), 14: (432, 345, 335, 402, None), 15: (538, 303, 330, 445, None), 18: (1197, 338, 1068, 322, 14.6), 19: (1445, 362, 1283, 355, 19.9), 26: (410, 752, 316, 618, 18.9),
      27: (495, 985, 222, 693, 49.3), 28: (610, 1083, 365, 767, 49.4), 29: (745, 1150, 568, 968, 32.4), 30: (885, 1143, 825, 1120, None)}
Z2 = {3: (218, 157, 155, 125, None), 4: (420, 313, 343, 262, 11.9), 6: (513, 497, 452, 462, None), 61: (530, 465, 443, 412, 13.3), 7: (490, 543, 445, 515, None), 8: (1040, 368, 993, 365, 4.5), 9: (1020, 513, 957, 508, 6.7), 10: (998, 683, 952, 680, 4.3), 32: (1118, 882, 1117, 795, 11.8), 33: (1138, 1002, 1078, 840, 23.5),
      37: (503, 728, 530, 660, None), 38: (390, 800, 467, 740, 13.6), 39: (265, 828, 330, 798, None), 40: (190, 942, 222, 893, 6.5), 41: (170, 1202, 197, 1093, 14.9)}
QUAD = {(624, 92): (455.7, 1018.7), (628, 92): (701.6, 994), (632, 92): (946, 969), (628, 88): (727.6, 1235.5), (624, 88): (479, 1259), (632, 88): (974, 1213)}

_k = np.array(list(QUAD)); _p = np.array([(*QUAD[tuple(q)], 1) for q in _k]); AFF = np.linalg.lstsq(_p, _k * 1000. + [2e6, 1e6], rcond=None)[0]; RES = float(np.abs(_p @ AFF - _k * 1000. - [2e6, 1e6]).max())
R = [(n, 640 + a / 5, 960 + b / 5, 640 + c / 5, 960 + d / 5, v) for n, (a, b, c, d, v) in Z1.items()] + [(n, 340 + a / 4.444, 940 + b / 4.444, 340 + c / 4.444, 940 + d / 4.444, v) for n, (a, b, c, d, v) in Z2.items()]
NUM = np.array([r[0] for r in R]); _a = np.array([[*r[1:3], 1] for r in R]) @ AFF; _b = np.array([[*r[3:5], 1] for r in R]) @ AFF; _f = _b - _a; LONG = np.hypot(*_f.T); VAL = np.array([np.nan if r[5] is None else r[5] for r in R])
ECH = float(np.nanmedian(LONG / VAL)); V = np.where(np.isnan(VAL), LONG / ECH, VAL) * 3.6525; E, N = _a.T; O = V * (_f[:, 0] + 1j * _f[:, 1]) / LONG       # m/an
HAUT = np.isin(NUM, (14, 15, 18, 19, 26, 27, 28, 29, 30, 32, 33))                                # pieux en amont de la langue plate


def compare(U, H, quoi=HAUT):
    from scipy import ndimage as ndi
    from . import data as D
    from .solver import surface
    u, v = surface(U); ij = [(D.N1 - N) / D.DX - .5, (E - D.E0) / D.DX - .5]; m = ndi.map_coordinates(u, ij, order=1) + 1j * ndi.map_coordinates(v, ij, order=1); h = ndi.map_coordinates(H, ij, order=1); k = (h > 30) & quoi & (np.abs(m) > .5); a = np.degrees(np.angle(m / O))
    return dict(n=int(k.sum()), angle=float(np.median(np.abs(a[k]))), biais=float(np.median(a[k])), fois=float(np.median(np.abs(m[k]) / V[k])), corr=float(np.corrcoef(np.abs(m[k]), V[k])[0, 1])), m, a


if __name__ == "__main__":
    from .history import FILE
    print(f"quadrillage : résidu max {RES:.0f} m ; échelle {ECH:.1f} m de carte par cm/jour, dispersion {np.nanstd(LONG / VAL / ECH):.0%} sur {np.isfinite(VAL).sum()} valeurs lues")
    z = np.load(FILE); T = []
    for i in range(4):
        for nom, q in (("amont", HAUT), ("langue et affluents ouest", ~HAUT)): r, m, a = compare(z["U"][i, 0].astype(float), z["H"][0].astype(float), q); print(f"ancien modèle, scénario {i}, 1982, {nom} :", {x: round(y, 2) for x, y in r.items()})
        T.append((m, a))
    print("pieu  E  N  mesuré (m/an) | ancien modèle : vitesse (écart de direction)"); [print(int(NUM[j]), int(E[j]), int(N[j]), round(V[j]), "|", *[f"{abs(m[j]):.0f} ({a[j]:+.0f})" for m, a in T]) for j in range(len(NUM))]
