# Modèle à surface mobile (20 décembre 2026)

## En bref

- `alpdet/flow/evolue.py` : la surface monte et descend avec la neige, la fonte et l'écoulement, comme dans l'article. Calotte à solution exacte : sommet à 0,3 m près (343 m), erreur intérieure 0,9 m, aucune glace perdue.
- **Aletsch : même ligne que l'article (26 m à côté), mais 1,56 km trop court.** Vitesses et volume réalistes.
- **Gorner : la règle fixée d'avance n'est pas remplie (1 scénario sur 4 au lieu de 3). La carte n'est pas remplacée.** Mais la zone pourrait se déplacer : voir plus bas, et `outputs/glacier/essai_surface_mobile_gorner.png`.

## Aletsch, 1916-2012

Départ : surface de 1926, 10 ans de détente, puis 1926-2012 avec les bilans annuels GLAMOS. Contrôles regardés avant le trajet.

| | Surface figée | Conservation ajoutée (`masse.py`) | **Surface mobile** | Article |
|---|---|---|---|---|
| Écart au point de 1926, réglage retenu | 3,4 km | 0,53 km | **1,56 km** | |
| dont en travers | | | **26 m** | |
| Dix réglages de la glace | 3,4 à 4,0 km | 0,52 à 1,54 km | **0,97 à 2,11 km** | |
| Longueur du trajet | 7,2 km | 10,5 km | **9,0 km** | 10,5 km |
| Profondeur en 1926 | sorti en 1943 | 53 m | **82 m** | 26 m |
| Profondeur maximale | | 126 m | **161 m** | 250 m |
| Vitesse de la langue / satellite | x 1,10 | x 2,18 | **x 1,11** | |
| Vitesse à Konkordia / satellite | x 0,93 | x 2,2 | **x 1,33** | |

- Volume : 14,7 km³ en 1980 (mesuré 14,7), 13,3 en 2009 (12,7). Surface de 1980 : biais 0 m, RMS 27 m.
- Pas de temps deux fois plus fin : 1578 m au lieu de 1 559.
- Sans les 10 ans de détente : 691 m (575 le long, 383 en travers). Le démarrage compte donc beaucoup.
- **Les 528 m de la version précédente étaient en partie de la chance** : sa langue allait deux fois trop vite. C'était écrit comme un soupçon ; c'est confirmé ici.
- Trop court parce que trop lent : 72 m/an au point bas (mesuré 114), 18 à P3 (33,5), x 0,81 du satellite dans l'Aletschfirn. Le glissement et la mollesse avaient été réglés sur la surface figée. Les régler de nouveau avec la surface mobile n'a pas été fait.

## Seuils du contrôle du Gorner, écrits AVANT le premier résultat

La carte n'est refaite que si le scénario central passe tout, et au moins 3 scénarios sur 4 en tout. Aucune de ces mesures ne sert au réglage, sauf les vitesses 2017-2020 de la langue (déjà utilisées pour A et C au départ).

| Contrôle | Seuil |
|---|---|
| Vitesse de la langue 2017-2020 et 2020-2023, médiane modèle/mesure | x 0,75 à 1,33 |
| Direction sur la langue, écart médian | 8° au plus |
| 15 balises 2003-2004, direction, écart médian | 8° au plus |
| 15 balises, erreur de vitesse | 8 m/an au plus (modèle d'origine : 4,0 à 6,7) |
| Balise rapide du Grenz, 207 m/an | x 0,6 à 1,6 |
| Volume en 2023 contre la géométrie mesurée | 7 % au plus |
| Surface de 2023 contre la mesure, RMS sur le glacier | 35 m au plus |
| 11 pieux de Renaud en amont, 1949-1950 (ajouté avant tout résultat du nouveau modèle) : direction, écart médian | 10° au plus |
| les mêmes : vitesse médiane modèle 1983 / mesure 1950 | x 0,6 à 1,3 |

## Résultat du contrôle du Gorner : règle NON remplie, carte non remplacée

Le scénario central passe tout, mais un seul scénario sur quatre passe au lieu de trois. Les seuils n'ont pas été changés après coup.

| | Central | Peu de neige | Beaucoup de neige | Fonte forte |
|---|---|---|---|---|
| Langue, vitesse modèle/mesure | 0,94 et 0,94 | 0,79 et 0,80 | 1,05 et 1,04 | **1,44 et 1,41** |
| Langue, direction | 3 et 5° | 3 et 4° | 3 et 4° | 4 et 5° |
| 15 balises, direction | 6,1° | 7,5° | 5,7° | **10,2°** |
| 15 balises, vitesse (m/an) | 6,6 | **8,6** | 6,0 | **12,6** |
| Grenz (mesuré 207 m/an) | 177 | 147 | 196 | 221 |
| Volume 2023 | +6 % | +5 % | **+8 %** | **+8 %** |
| Surface 2023, RMS | 24 m | 26 m | 23 m | 23 m |
| Renaud amont, direction | 7,3° | 7,0° | 7,9° | 7,3° |
| Renaud amont, vitesse 1982,7 | 0,67 | **0,59** | 0,78 | 0,94 |
| Verdict | passe | échoue | échoue | échoue |

En gras : raté. Deux réserves de plus :
- Renaud, vitesse du central : 0,67 à la date de départ, 0,57 en 1985. Il passe donc de peu.
- Le central précédé de 10 ans de détente (essai hors des quatre) rate le Grenz : 99 m/an. Le résultat dépend du démarrage.

**C'est quand même un net progrès sur l'essai précédent** (conservation avec le bilan du Findel : langue 4 fois trop rapide, balises à 16-18°).

## Ce qui a débloqué le Gorner : des mesures de fonte faites sur place

Renaud (1952), plus de 40 pieux, 1948-1950 : 0,6 m de fonte en plus tous les 100 m plus bas, fonte nulle vers 3250 m en 1949 et 1950. Le Findel donne 1,1 m par 100 m. À 2460 m : environ 5,5 à 6 m/an lus sur sa courbe de 1949-1950, 8,2 avec le Findel (1982-2004), 5,3 avec `gorner_bilan.py` (2004).
Ligne d'équilibre réglée sur la seule perte de volume : 3217 m en 1983-2004, 3349 en 2004-2016, 3524 en 2016-2023.

Sa carte 22 donne aussi les vitesses de 1949-1950. 27 pieux relevés à la main sur le scan (`renaud1950.py`, lecture IA). **Ancien modèle, jamais réglé dessus : direction à 7° (médiane, 11 pieux en amont), vitesse x 0,6 à 1,4 selon le scénario.** Sur la langue et les affluents ouest : 22° d'écart, non expliqué.

## Effet sur la carte, pour information seulement

| Sorties 2025-2030 du modèle à surface mobile | Central | Les quatre |
|---|---|---|
| Altitude médiane (carte actuelle : 3052 m) | 3133 m | 3049 à 3137 m |
| Part dans la zone à 80 % actuelle | 52 % | 49 à 60 % |
| Part dans les blocs déjà fouillés | 74 % | 70 à 87 % |

- Les 1,7 km² que ce modèle désigne et que personne n'avait regardés ont été fouillés ensuite : aucun équipement (`docs/recherche_zone_gorner.md`, « Le haut »).
- Une même perte de 1990 ressort 400 m ailleurs (médiane), jusqu'à 1 km (un cas sur dix), environ 5 ans plus tard.
- **La carte actuelle est donc trop sûre d'elle.** Sa zone à 80 % en contiendrait à peu près la moitié si ce modèle-ci a raison. Lequel des deux a raison n'est pas tranché : aucun des deux n'a été vérifié sur une vraie découverte.
