# Carte de recherche du Gorner, refaite avec l'erreur de trajet (20 décembre 2026)

**La zone de recherche bouge peu. La prévision pour une perte unique, elle, est floue.** J'avais écrit que la carte était « sans doute trop précise aux confluences » : pour la zone d'ensemble, c'est en grande partie faux.

Figure : `outputs/glacier/carte_recherche_2025-2030_v2.png` (l'ancienne est gardée, sans le `_v2`).

## Pourquoi dévier les trajets et pas les départs

L'ancienne carte fait déjà partir un objet tous les 100 m sur toute la glace au-dessus de 2900 m. Déplacer ces départs de 50 à 300 m ne changerait presque rien. L'erreur est donc mise dans le trajet.

## Erreur mesurée (modèle contre mesures)

| Où | Mailles | Direction, écart-type | Penchant | Vitesse (log), écart-type |
|---|---|---|---|---|
| Aletsch sous 2900 m, satellite | 7 445 | 5,9° | +2,1° | 0,24 |
| Aletsch au-dessus, satellite fiable | 1 343 | 6,0° | +4,7° | 0,46 |
| Langue du Gorner, photos 2017-2020 | 320 | 5,6 à 5,8° | +5 à +6° | 0,07 à 0,10 |
| Langue du Gorner, photos 2020-2023 | 313 | 11 à 12° | +14° | 0,07 à 0,09 |

- Les écarts de direction restent semblables sur quelques centaines de mètres (corrélation 0,42 à 300 m).
- **Penchant du même côté partout : cause inconnue.** Ce n'est pas le solveur : le Gorner retourné de trois façons (est-ouest, nord-sud, diagonale) donne la même réponse à 0,03° près. Sur le Gorner, 320 mailles voisines ne suffisent pas à l'affirmer.
- Les 14° de 2020-2023 ne sont **pas** repris dans l'erreur. Un recalage des photos faux de quelques mètres pourrait les expliquer (la glace n'avance que de 15 à 50 m en trois ans) ; non vérifié. L'erreur doublée (12° et 10°) est du même ordre : c'est la colonne à lire si ces 14° sont réels.

Tirage (`alpdet/flow/incertain.py`) : direction 6° (corrélée sur 350 m) plus un penchant d'ensemble de 5° de signe quelconque, vitesse 0,24 sous 2900 m et 0,45 au-dessus, déviation ramenée à zéro sur les 150 m du bord. 4 scénarios × 12 tirages, puis les mêmes avec l'erreur doublée.

## Zone d'ensemble : sorties de 2025 à 2030, pertes de 1983 à 2024

| | Sans erreur | Erreur mesurée | Erreur doublée |
|---|---|---|---|
| Zone contenant 50 % des sorties | 2,2 km² | 2,4 | 2,8 |
| Zone contenant 80 % | 4,9 | **5,2** | 5,9 |
| Zone contenant 95 % | 7,9 | 8,3 | 9,0 |
| Part des sorties dans l'ancienne zone (6,5 km²) | 90 % | **88 %** (67 % au pire) | 82 % (53 % au pire) |
| Altitude médiane de sortie | 3042 m | 3052 m | 3074 m |

Contrôle : la zone à 80 % faite avec six tirages contient 82 % des sorties des six autres.

## Une perte unique (1990, 20 m de profondeur, suivie jusqu'en 2050)

Distance au milieu qui contient 80 % des versions, médiane sur environ 1 900 départs :

| | En travers | Le long | Année de sortie |
|---|---|---|---|
| Erreur mesurée | 150 m | 480 m | ± 5 ans |
| dont pertes au-dessus de 3500 m | 180 m | 660 m | ± 9 ans |
| Erreur doublée | 240 m | 650 m | ± 9 ans |

Pour un vrai disparu, il faut donc donner une zone d'environ 300 m sur 1 km et une dizaine d'années, pas un point.

## Limites

- **L'erreur mesurée ne couvre pas l'écart de l'Aletsch.** Sur 200 tirages depuis le lieu exact, 3 % arrivent à moins de 1,5 km du point de l'article, et 98 à 100 % (selon le lissage) tombent dans une zone plus probable que ce point. La doubler n'arrange rien (0 sur 120). Cause trouvée depuis : l'écoulement ne respectait pas le budget de neige (`docs/aletsch_cause.md`). **Mise à jour : avec une surface mobile et la fonte mesurée sur le Gorner, cette zone à 80 % ne contient plus que 52 % des sorties (`docs/surface_mobile.md`, essai qui n'a pas rempli la règle fixée d'avance).** Le Gorner a sans doute le même défaut, et la correction y échoue faute de bons bilans : « la zone bouge peu » ne vaut que pour des erreurs au hasard.
- Les erreurs de vitesse en altitude viennent de l'Aletsch, pas du Gorner.
- Le mouvement vertical n'est pas dévié.
- Chaque lieu de perte compte autant. La carte ignore où les gens passent.
- Les photos fouillées datent de 2020 et 2023 : elles ne disent rien des sorties de 2025 à 2030. 99 % de la zone à 80 % est dans les blocs déjà fouillés, donc la méthode est prête pour de nouvelles photos.

## Commandes

`python -m alpdet.flow.incertain` (contrôle Aletsch), `alpdet.flow.zones calcul` (1 min 30), `alpdet.flow.zones bilan`, `alpdet.flow.zones_carte`.
