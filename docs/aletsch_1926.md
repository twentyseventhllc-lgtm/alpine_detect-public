# Aletsch, 1926 → 2012 : refaire le cas de Jouvet et Funk avec notre modèle (20 décembre 2026)

**Mise à jour : cause trouvée et corrigée, 528 m au lieu de 3,4 km. Voir `docs/aletsch_cause.md`.** Ce qui suit décrit le premier essai.

**Résultat du premier essai : notre modèle ne retrouve pas leur point.** Depuis le lieu exact de la découverte, il finit à 3,4 km de là, et l'objet atteint la surface en 1943 au lieu de 1926. Leur point de 1926 est lui-même un résultat de modèle : le vrai lieu de la mort n'est pas connu.

Figure : `outputs/aletsch/aletsch_1926_2012.png`

## Ce qui est connu, et ce qui ne l'est pas

| | |
|---|---|
| Disparition | 4 mars 1926, partis de la Hollandiahütte vers Konkordiaplatz. **Lieu inconnu.** |
| Découverte | 27 juin 2012, E 2648218 N 1146353, 2430 m, GPS ±10 m. Connu. |
| Point de 1926 de l'article | E 2639859 N 1148592, 26 m sous la surface. **Calculé**, boîte d'incertitude 1600 × 300 m. |

## Données (toutes publiques)

| Donnée | Source | Remarque |
|---|---|---|
| Surface 2017, épaisseur | ETH, SwissGlacierThickness-R2020 | lit 55 m plus haut que celui de l'article en moyenne, 9 points du trajet, jusqu'à 152 m |
| Surface ancienne | DHM25, calé sur le rocher (NMAD 3,1 m) | d'après la baisse moyenne, il daterait d'environ 1992 et non de 1977 (déduit) |
| Surfaces 1926 à 2012 | DHM25 - 2017, mis à l'échelle des baisses publiées par GLAMOS | contre la surface lue sur la figure 3 de l'article : biais +1,5 m, RMS 10,6 m, 9 dates |
| Fonte et neige | GLAMOS, Aletsch, chaque année | |
| Vitesses pour régler | tableau 2 de Jouvet et al. 2011 (199 et 114 m/an) ; balise P3 de GLAMOS (33,5 m/an) | positions des deux premières lues sur leur figure 1 |
| Vitesses de contrôle | TanDEM-X 2011-2019, médianes, Leinss 2021 (ETH, CC BY 4.0) | obtenues après le réglage, jamais utilisées pour régler |

La surface « 1931 » de Mannerfelt et al. 2022 est téléchargée mais **pas utilisée** : dans l'Aletschfirn, elle passe jusqu'à 137 m sous celle de 2017.

## Réglage, figé avant tout trajet

A = 105, glissement c = 5 000, seulement où le lit est sous 2400 m. Modèle 177 / 119 / 35 m/an, mesuré 199 / 114 / 33,5. Article : A = 100, c = 23 300.

Contrôle par satellite, à plus de 150 m du bord :

| Zone | Mailles | Mesuré | Modèle | Erreur RMS | Corrélation | Écart de direction médian |
|---|---|---|---|---|---|---|
| Sous 2900 m | 7 895 | 72 m/an | 78 | 21 m/an | 0,84 | 4° |
| Au-dessus | 2 679 | 66 m/an | 94 | 130 m/an | 0,02 | 9° |

Au-dessus de 2900 m, **le modèle ne vaut rien en détail**. Le satellite y est aussi moins sûr : 20 m/an à la balise P3, où le GPS donne 30 à 34.

## Trajets

| Départ | Fin | Écart au point de l'article | Profondeur max. |
|---|---|---|---|
| Article | 1926, 26 m sous la surface | | 250 m |
| **Lieu exact** | **surface en 1943** | **3,4 km** | 188 m |
| Lieu exact, 22 variantes | entre 1926 et 1944 | 3,4 à 4,0 km | 123 à 237 m |
| Lieu exact + directions satellite | surface en 1933 | 2,9 km | 175 m |
| 300 m plus au large + directions satellite | 1926, 6 m sous la surface | 414 m | 160 m |
| 450 m plus au large, modèle seul | 1926, 32 m sous la surface | 725 m | 175 m |

Variantes : départ déplacé de 15 m ou enfoncé de 2 à 12 m, bilan ±0,5 m/an, sortie dès 2007, 2002 ou 1997, autres couples (A, c) dont celui de l'article, surface ±15 %, glace 15 % plus épaisse, deux couples non calés. **Toutes s'arrêtent du côté sud de l'Aletschfirn, entre E 2643030 et E 2643750** (la plus lente y est encore à 143 m sous la surface en 1926). Le réglage de la glace n'explique donc pas l'écart.

Aller-retour de contrôle 1950-2012 : 1,7 m d'écart sur un trajet. Le calcul lui-même n'est pas en cause.

## Pourquoi l'écart

- Sur 600 m de large, la langue rassemble la glace de toutes les branches. Déplacer le départ de 50 m déplace l'origine de plusieurs centaines de mètres, parfois de bassin.
- La ligne d'écoulement tracée sur les **seules vitesses satellite**, sans modèle, part aussi vers le flanc sud : à E 2643500, elle est à 20 m de la ligne de notre modèle de 2012. Il faut partir environ 300 m plus au large pour suivre le trajet de l'article.
- Cela ne prouve pas que l'article se trompe. Le satellite voit 2011-2019, pas 1926 ; sa fenêtre fait environ 200 m et la découverte est à environ 300 m du bord ; il donne 15 m/an au point exact et 67 m/an 100 m plus loin, un saut peu crédible.
- Les 300 m ont été choisis **après** avoir vu le trajet de l'article. C'est une explication possible, pas une réussite.

## Ce que cela change pour le Gorner

- Un trajet unique ne suffit pas : une prévision doit être donnée comme une zone.
- Fait depuis (`docs/zones_gorner_erreur.md`) : la zone de recherche du Gorner tient ; la prévision pour une perte unique s'étale sur des centaines de mètres et plusieurs années.

## Limites

- Modèle plus simple que le Stokes complet de l'article, lit différent, surfaces anciennes reconstruites.
- Trois vitesses seulement pour régler deux paramètres.
- Le trajet de l'article est relevé au pixel sur leurs figures : longueur 10,58 km contre 10,5 annoncés.

## Commandes

`python -m alpdet.flow.aletsch` (géométrie), `alpdet.flow.aletsch_cale` (environ 20 min), `alpdet.flow.aletsch_suivi champs` (environ 30 min), `alpdet.flow.aletsch_suivi trajets`, `alpdet.flow.aletsch_carte`. Relevés des figures, téléchargements partiels et décalages : `scripts/aletsch/` (chemins temporaires en dur).
