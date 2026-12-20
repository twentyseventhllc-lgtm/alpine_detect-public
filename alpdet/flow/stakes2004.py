"""Vitesses annuelles des balises, oct. 2003 - sept. 2004, relevées à la main sur la fig. 1b de Sugiyama et al. (2007).

Relevé en pixels (600 dpi) : départ (cercle) et pointe de flèche. Précision de lecture estimée à 1-2 m/an.
Les balises du bord du lac Gornersee sont écartées (mouvement lié au lac).
"""
import numpy as np

PX = [(455, 410, 359, 379), (761, 443, 647, 426), (1108, 462, 998, 405), (1072, 523, 946, 465), (1190, 557, 1083, 469),
      (1150, 625, 1021, 518), (1029, 617, 875, 552), (1102, 756, 935, 611), (1230, 423, 1175, 368), (1450, 353, 1342, 385),
      (1407, 424, 1368, 427), (1370, 490, 1345, 453), (1365, 536, 1300, 453), (1385, 601, 1312, 483), (1411, 690, 1372, 537),
      (1561, 1203, 1016, 83)]
KX, KY = (1773 - 531) / 3.0, (1265 - 153) / 3.0          # pixels par km
SC = 20 / (132 / KX)                                     # m/an par km de flèche

P = np.array(PX, float)
E = 2626000 + (P[:, 0] - 531) / KX * 1000
NO = 1092000 - (P[:, 1] - 153) / KY * 1000
U, V = (P[:, 2] - P[:, 0]) / KX * SC, -(P[:, 3] - P[:, 1]) / KY * SC
