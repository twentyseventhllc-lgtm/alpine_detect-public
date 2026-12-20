# Recherche d'objets colorés sur le Gorner, d'après le modèle (20 décembre 2026)

## En bref

- **Aucun équipement trouvé** dans les photos du 15 août 2020 et du 7 septembre 2023.
- Trois fouilles, 234 blocs de 250 m, soit 14,6 km², 4 043 taches regardées :
  - **zone de sortie** : 154 blocs (9,6 km²), 99,9 % de la zone où les quatre scénarios s'accordent ;
  - **langue** : 40 blocs (2,5 km²), là où les objets déjà sortis sont descendus. Section « La langue » plus bas ;
  - **haut** : 40 blocs (2,5 km²), là où seul le modèle à surface mobile envoie des objets. Section « Le haut » plus bas.
- Ce résultat ne vaut que pour des objets de **couleur vive d'environ 1,5 m ou plus** (bleu et vert : 2 m). Il ne dit rien des objets délavés plus petits, ni des objets gris, blancs ou noirs, qui n'ont pas été cherchés.
- Selon le modèle, les deux premières fouilles réunies contiennent **85 à 95 %** des objets déjà sortis en septembre 2023, contre 43 à 73 % pour la première seule. Ce chiffre dit où on a regardé, pas ce qu'on aurait vu.
- Aucune photo plus récente que septembre 2023 n'est disponible. Le modèle parle de 2025 à 2030.

Carte de sortie refaite ensuite avec l'erreur de trajet (`docs/zones_gorner_erreur.md`) : 99 % de la nouvelle zone à 80 % est dans les blocs déjà fouillés.

Figures : `outputs/zone_haut/recherche_tout.png` (les trois fouilles), `outputs/zone_langue/recherche_tout.png` (les deux premières), `outputs/zone/recherche_zone.png` (la première).

## Méthode

1. `python -m alpdet.zone fetch 2023` : images à 25 cm du service de cartes swisstopo. Même netteté que nos fichiers à 10 cm ramenés à 25 cm (corrélation 0,99), mais la compression ternit les petites couleurs : bleu 64 → 39, rouge 59 → 48 en chroma.
2. `python -m alpdet.zone inject` : 9 984 objets fabriqués plantés dans les images 2023.
3. `python -m alpdet.zone detect 2023,2020` : deux réglages réunis, sensible (3 / 4,5) pour les teintes chaudes, strict (5 / 8) pour le reste.
4. `python -m alpdet.zone_sheet` : planches de vignettes. Les 2 055 candidats (1 373 en 2023, 682 en 2020) ont tous été regardés par l'IA.
5. `python -m alpdet.zone_blind` : test à l'aveugle de ce tri à l'œil.
6. `python -m alpdet.zone_follow` : vignettes à 10 cm des cas bizarres, et position prévue par le modèle dans les autres années.
7. `python -m alpdet.zone_long 2023,2020` : taches colorées de plus de 3,75 m, que le détecteur écarte. Ajouté après coup, voir « Un trou dans la méthode ».

`ZONE=langue` devant une commande la lance sur la langue, `ZONE=haut` sur le haut.

## Ce que la recherche peut voir (zone de sortie)

Part des objets plantés que le détecteur trouve, en %, dans les images 2023 (non mesuré sur 2020) :

| Couleur | 0,75 m | 1 m | 1,25 m | 1,5 m | 2 m | 3 m |
|---|---|---|---|---|---|---|
| rouge | 22 | 90 | 99 | 100 | 100 | 100 |
| orange | 6 | 75 | 97 | 100 | 100 | 94 |
| jaune | 26 | 80 | 96 | 99 | 100 | 90 |
| rose | 8 | 71 | 97 | 99 | 100 | 95 |
| bleu | 0 | 3 | 56 | 84 | 99 | 94 |
| vert | 0 | 0 | 15 | 60 | 92 | 98 |
| rouge délavé | 0 | 0 | 5 | 30 | 83 | 96 |
| orange délavé | 0 | 0 | 8 | 39 | 89 | 97 |
| bleu délavé | 0 | 0 | 0 | 1 | 26 | 78 |

Tri à l'œil, à l'aveugle : 47 objets plantés reconnus sur 47, aucun des 169 vrais candidats pris à tort. Les objets plantés sont des ellipses nettes, plus faciles qu'un vrai sac à moitié enfoui, et seulement 4 étaient délavés. Ce score est donc une borne haute.

## Les cas regardés de près (lecture de l'IA, pas une vérité terrain)

| Année, n° | E, N | Lecture |
|---|---|---|
| 2023, 1249 | 2631528, 1092670 | Tache rouille de 1,4 m, **non identifiée**. Même endroit en 2017. Sur l'éboulis à 3 408 m, hors glacier : n'est pas sortie de la glace récemment. Pierre tachée ou trou, probablement. |
| 2023, 159 | 2627841, 1088519 | Forme de barre jaune pâle : petite mare trouble au fond d'un creux. Une mare semblable à 17 m en 2020. |
| 2023, 1318 | 2631898, 1092742 | Ligne droite sur la neige : arête de rocher qui se découvre. |
| 2023, 1281 | 2631838, 1091447 | Pierre rougeâtre sur du rocher tout juste dégagé. |
| 2023, 1293 | 2631851, 1091454 | Plaques vertes sur le même rocher. Naturelles, cause inconnue. |
| 2020, 145 ; 2023, 382 | 2629085, 1088795 ; 2628948, 1089034 | Blocs ocre sur la glace. Même bloc ou non : non établi. |
| 2020, 417 | 2630334, 1091364 | Pierre ocre au bord d'une fissure, pas revue en 2023. |
| 2023, 897 | 2630525, 1091188 | Ombre bleue derrière un bloc, couleur la plus forte de 2023. |

Le reste : blocs ocre, lichens, ombres bleutées, crevasses, bords de neige, glace flottante.

## La langue

Les 40 blocs de `outputs/cas_reels/blocs_langue.csv`, mêmes photos, mêmes réglages. Pour 2023, 20 blocs viennent de la mosaïque à 10 cm déjà sur le disque. Sur 9 blocs communs, les deux sources se ressemblent (corrélation 0,992 à 0,997), mais le disque donne plus de candidats (81 contre 55).

**Résultat : 1 083 candidats (580 en 2023, 503 en 2020), tous regardés par l'IA, aucun équipement reconnu.** Ce sont des pierres ocre, du rocher rouillé, des lichens, du limon sur la glace et des ombres.

Part des objets plantés trouvés, en %, images 2023, 10 240 objets (non mesuré sur 2020) :

| Couleur | 0,75 m | 1 m | 1,25 m | 1,5 m | 2 m | 3 m |
|---|---|---|---|---|---|---|
| rouge | 22 | 89 | 98 | 99 | 100 | 99 |
| orange | 9 | 77 | 100 | 100 | 100 | 95 |
| jaune | 24 | 84 | 100 | 100 | 100 | 88 |
| rose | 12 | 73 | 96 | 100 | 100 | 96 |
| bleu | 0 | 6 | 56 | 85 | 98 | 98 |
| vert | 0 | 0 | 15 | 54 | 94 | 97 |
| rouge délavé | 0 | 0 | 6 | 31 | 81 | 99 |
| orange délavé | 0 | 0 | 8 | 37 | 89 | 98 |
| bleu délavé | 0 | 0 | 0 | 1 | 27 | 80 |

Tri à l'œil, à l'aveugle, refait sur la langue : 72 objets plantés reconnus sur 74, aucun des 142 vrais candidats pris à tort. Ratés : un jaune de 0,75 m et un orange de 1 m. Borne haute ici aussi (ellipses nettes, 9 délavées seulement).

Cas regardés de près (lecture de l'IA) :

| Année, n° | E, N | Lecture |
|---|---|---|
| 2020, 229 | 2627644, 1090522 | Bande blanche de 3 m avec une ombre nette, sur des débris bruns. **Non identifiée.** Ressemble à une dalle claire ; beaucoup de pierres claires dans la même zone en 2023. Pas retrouvée en 2017 ni en 2023. |
| 2020, 495 | 2629431, 1091882 | Bloc brun d'environ 4 m sur la glace blanche. |
| 2023, long 22 | 2629358, 1091942 | Bloc ocre d'environ 4 m. Peut-être le même, 95 m plus loin ; le modèle prévoit 51 à 109 m. Forme et teinte diffèrent : **non établi**, ne compte pas comme un test du modèle. |
| 2023, 432, 528, 557, 558, 565 | 2628731, 1089341 ; 2628759, 1089393 ; 2629271, 1088769 ; 2629265, 1088751 ; 2629412, 1091556 | Glace à l'ombre. Le 558 est blanc au soleil et bleu à l'ombre. |
| 2023, 436 et 96 ; 2020, 476 | 2628589, 1089723 ; 2626346, 1089665 ; 2629327, 1088956 | Taches rouille ou brunes sur le rocher. |
| 2023, 402 ; 2020, 118 | 2628079, 1089385 ; 2626319, 1090069 | Pierres ocre. |

## Le haut

Les 40 blocs de `outputs/zone_haut/blocs.csv`. Le modèle à surface mobile (`docs/surface_mobile.md`) y envoie des objets, et ils n'avaient jamais été photographiés. Ce modèle est un essai : il n'a pas remplacé la carte. Mêmes photos, mêmes réglages.

**Résultat : 404 candidats (236 en 2023, 168 en 2020) et 71 taches longues (44 et 27), tous regardés par l'IA, aucun équipement reconnu.**

Zone à 80 % de ce modèle (6,5 km²) : 72,6 % photographiée avant, **99,7 % maintenant**. Part de ses sorties 2025-2030 dans les blocs fouillés : 70 % avant, 95 % maintenant (91 à 96 % selon le tirage). Vérifié par `scripts/gorner/couverture_haut.py`.

Part des objets plantés trouvés, en %, images 2023, 10 240 objets :

| Couleur | 0,75 m | 1 m | 1,25 m | 1,5 m | 2 m | 3 m |
|---|---|---|---|---|---|---|
| rouge | 18 | 82 | 99 | 100 | 100 | 99 |
| orange | 12 | 81 | 97 | 100 | 100 | 95 |
| jaune | 29 | 85 | 100 | 100 | 100 | 92 |
| rose | 12 | 73 | 96 | 99 | 100 | 94 |
| bleu | 0 | 4 | 53 | 85 | 93 | 97 |
| vert | 0 | 0 | 19 | 60 | 95 | 96 |
| rouge délavé | 0 | 0 | 5 | 26 | 84 | 98 |
| orange délavé | 0 | 0 | 9 | 48 | 91 | 100 |
| bleu délavé | 0 | 0 | 0 | 1 | 25 | 75 |

Nouveau : mesuré aussi sur 2020, et à l'ombre (`scripts/gorner/ombre_haut.py`). Part trouvée, en % :

| | Vives chaudes 1,5 m | Bleu et vert 1,5 m | Bleu et vert 2 m |
|---|---|---|---|
| 2023, soleil | 100 | 74 | 96 |
| 2023, ombre (6 % de la surface) | 98 | 47 | 70 |
| 2020, soleil | 100 | 84 | 99 |
| 2020, ombre (4 % de la surface) | 100 | 62 | 84 |

2020 se lit donc aussi bien que 2023 ici. À l'ombre, le bleu et le vert se voient nettement moins bien.

Tri à l'œil, à l'aveugle : 74 objets plantés reconnus sur 75, aucun des 141 vrais candidats pris à tort. Raté : un jaune de 1 m. Borne haute, comme avant (ellipses nettes, 7 délavées seulement).

Cas regardés de près, à 10 cm (lecture de l'IA) :

| Année, n° | E, N | Lecture |
|---|---|---|
| 2023, 94 | 2629130, 1087650 | Trait gris droit d'environ 5 m. Même direction que les rigoles voisines : sans doute du limon dans une rigole. Sous la neige en 2020. |
| 2023, 209 | 2631758, 1090020 | Tache brune d'environ 4 m, à l'ombre. Pierre ou limon, **non tranché**. |
| 2023, 100 | 2629044, 1087610 | Tache claire isolée d'environ 3 m sur la neige lisse. Pierre ou limon, **non tranché**. |
| 2020, 40 | 2629413, 1087643 | Deux points blancs : soleil dans une ombre. |
| 2020, 22 | 2627410, 1087842 | Pierre ocre, même teinte que la roche voisine. |
| 2020, 122 | 2631794, 1090025 | Pierre sombre à l'ombre, parmi d'autres. |

## Un trou dans la méthode, trouvé et comblé

Le bloc ocre de 2023 (4 m, sur glace nue) n'était pas dans la liste des candidats. Cause : le détecteur écarte toute tache de plus de 3,75 m. Une grande tente ou une bâche de plus de 3,75 m aurait été écartée aussi, **dans les deux fouilles**.

Ces taches ont été ressorties (`longs_2020.csv`, `longs_2023.csv`) et toutes regardées : 363 dans la zone de sortie, 67 sur la langue. Crevasses, rochers, bords de neige, lichens ; aucun équipement reconnu. Total regardé dans ces deux fouilles : 3 568 taches. Le taux de détection au-delà de 3 m n'est **pas mesuré**.

## Limites

- Objets gris, blancs, noirs, métal nu, cordes fines, os : **non cherchés**. Le détecteur de luminance donnait environ 280 candidats par hectare sur glacier, trop pour un tri.
- Objets dans l'ombre noire des crevasses ou sous la neige : invisibles. 2020 a plus de neige que 2023.
- Suivi d'une année à l'autre peu fiable ici : selon le scénario, un objet du Grenz est attendu dans une bande de 50 à 100 m.
- **Erreur du modèle trouvée en passant.** Vers E 2631850, N 1091450, le rocher s'est découvert sur quelques dizaines de mètres entre 2020 et 2023, là où la carte d'épaisseur donne 60 à 90 m de glace en 2015. L'épaisseur est donc fausse à ce bord. Les autres bords n'ont pas été vérifiés.
