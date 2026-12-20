# Modèle d'écoulement du Gorner : méthode, contrôles, résultats (20 décembre 2026)

But : partir d'un lieu et d'une date de disparition, et dire où et quand la glace rend l'objet. Même idée que Jouvet et Funk (2014) sur l'Aletsch, en sens direct.

## Données

| Donnée | Source | Remarque |
|---|---|---|
| Épaisseur et lit | ETH, SwissGlacierThickness-R2020 | grille 10 m, ramenée à 50 m |
| Surface vers 2015 | swissALTI3D r2019 | |
| Surface vers 2023 | swissALTI3D édition 2024 | date déduite : -12,5 m mesurés, contre -12,1 m pour GLAMOS 2015-2023 |
| Surface ancienne | DHM25, aperçu à 50 m | calée sur le rocher (résidu 4,9 m). **Date incertaine**, voir les limites |
| Fonte et neige | GLAMOS, glacier voisin du Findel | pas de mesure sur le Gorner dans ce jeu |
| Vitesses | notre suivi 2017-2020 et 2020-2023 | langue seulement |
| Balises 2003-2004 | Sugiyama et al. 2007, fig. 1b, lue à la main | contrôle, jamais utilisées pour régler |

## Méthode (`alpdet/flow/`)

1. `solver.py` : vitesse de la glace en 3D (Blatter-Pattyn, loi de Glen, profil vertical à deux termes). Plus simple que le Stokes complet de Jouvet et Funk.
2. `tune.py`, `tune2.py` : mollesse A et frottement C réglés sur les vitesses 2017-2020. Meilleur A : 100 à 110 sans glissement, 80 à 100 avec. Jouvet et Funk : 100 sur l'Aletsch.
3. `friction.py` : au-dessus de 2600 m, le glissement est réglé pour laisser passer la glace que la neige apporte.
4. `history.py` : glacier de 1982 à 2050. Après 2023, on prolonge la baisse mesurée de 2015 à 2023 : hypothèse, pas prévision.
5. `track.py`, `emerge.py`, `searchmap.py` : trajet des objets, carte de recherche.

Quatre scénarios : bilan de surface -0,3 / 0 / +0,3 m d'eau par an avec A = 100, et bilan 0 avec A = 80.

## Contrôles

| Contrôle | Résultat |
|---|---|
| Solveur, plaques à solution exacte | écart de 0,6 % au plus |
| Suivi d'objet, cas exacts | identique à 0,01 m près |
| Aller-retour de 34 ans sur le vrai glacier | 0,1 m (médiane), 0,7 m au plus, 47 objets |
| Vitesses 2020-2023, non utilisées pour régler | erreur 1,6 à 2,6 m/an selon le scénario |
| 15 balises de 2003-2004 | erreur 4,1 à 6,6 m/an, direction à 3-4° près |
| Balise rapide du Grenz, 207 m/an | modèle 72 / 147 / 222 / 145 m/an selon le scénario |

- Sans glissement en amont, le modèle donnait 28 à 42 m/an à la balise rapide. Cet échec a mené à l'étape 3.
- Repère naïf : supposer que rien ne change depuis 2017-2020 fait mieux que le modèle réglé sur 2020-2023 (1,9 contre 3,6 m/an, erreur en vecteur). Ce contrôle montre que le modèle est cohérent, pas qu'il prévoit l'avenir.

## Résultats

- **Sous 2400 m, ce qui affleure en 2026 a été perdu avant 1982**, dans les quatre scénarios. Attention : cela vaut pour ce qui **sort** à cet endroit. Un objet sorti plus haut descend ensuite, posé sur la glace, et peut finir sur la langue (`docs/cas_reels_gorner.md`).
- **Pertes de 1983 à 2024 au-dessus de 2900 m** (crevasse de 20 m) : les sorties de 2025 à 2030 se font surtout entre 2800 et 3200 m (84 % des cas simulés).
- Zone où les quatre scénarios s'accordent : 6,5 km². Fouillée à 99,9 % dans les photos à 25 cm de 2020 et 2023, sans rien trouver : `docs/recherche_zone_gorner.md`. Elle ne contient que 43 à 73 % des objets déjà sortis en 2023 ; avec les 40 blocs de la langue fouillés ensuite, 85 à 95 %, sans rien trouver non plus. Carte : `outputs/glacier/carte_recherche_2025-2030.png`.
- Perte en 1985 entre 3200 et 3500 m : sortie après 28 à 30 ans (médiane). Au-dessus de 3500 m : 49 à 59 % des objets ne sont toujours pas sortis en 2050.

## Limites

- **Test sur l'Aletsch (`docs/aletsch_1926.md`) : échec depuis le lieu exact.** La carte d'ici a été refaite avec l'erreur de trajet mesurée (`docs/zones_gorner_erreur.md`) : l'ancienne zone garde 88 % des sorties simulées. Une perte unique s'étale sur 150 m en travers, 480 m le long et 5 ans. Cette erreur ne suffit pas à expliquer l'écart de l'Aletsch : la cause était le budget de neige non respecté (`docs/aletsch_cause.md`). Corriger le Gorner de la même façon échoue contre les balises ; effet sur la carte non mesuré.
- **Aucune vraie découverte sur le Gorner n'a servi de contrôle.** C'est le test qui manque. Une découverte de juillet 2009 est connue par la presse, sans lieu de perte publié : `docs/cas_reels_gorner.md`.
- Chaque point de départ compte autant : la carte ignore où les gens passent vraiment. 20 m de profondeur est une hypothèse.
- Bilan pris sur le Findel. C'est la plus grande incertitude : ±0,3 m d'eau par an fait passer la balise rapide de 72 à 222 m/an.
- DHM25 : GLAMOS donne -23,0 m de 1982 à 2015, nous trouvons -14,0 m sur le contour de 1973. La surface est donc sans doute plus récente que 1982 ; nous l'avons remise à l'échelle avec GLAMOS.
- Vitesses mesurées absentes au-dessus du coude, sauf la balise de 2004. Glace froide du Grenz non modélisée.
- Épaisseur fausse au moins à un bord de rocher (E 2631850, N 1091450) : 60 à 90 m de glace sur la carte de 2015, rocher nu en 2023.
- Les petites taches isolées près des rochers sur la carte sont peu fiables.
