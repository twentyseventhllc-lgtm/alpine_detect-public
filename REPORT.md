# Rapport : détection de petits objets (animaux) sur SWISSIMAGE, alpages de Zermatt

Date : 19 décembre 2026. Zone : E 2623–2627 × N 1091–1094 (20 km²), campagnes **2017, 2020 et 2023**, travail à 25 cm effectifs.

Règle suivie partout : un chiffre qui n'a pas été mesuré est écrit « non mesuré ».

**Les étiquettes de ce rapport viennent d'agents IA, pas d'un humain** (§4 bis) :
- deux passes à l'aveugle par lecture visuelle des vignettes ;
- un troisième agent arbitre les désaccords ;
- chaque étiquette garde sa provenance dans `labels/labels.csv` et `detections.csv`.

Les précisions et rappels ci-dessous sont donc mesurés **contre ces étiquettes IA**. Ce n'est pas une vérité terrain.

## En bref

- Le pipeline complet tourne en une commande sur une liste de carreaux. Il a d'abord tourné sur un seul carreau (2625-1092), puis sur les 20, sur deux puis trois années.
- **Étiquetage IA de 1 004 vignettes.** Les deux passes aveugles concordent à **92,3 % (kappa de Cohen 0,826)**.
  - Résultat : 7 animaux, 79 personnes, 125 objets humains, 738 « pas animal » et 55 « incertain ».
- **Animaux : très rares parmi les candidats, et pas détectables de façon fiable à 25 cm.**
  - Il n'y a que 7 animaux sur 1 004 vignettes : des moutons et une file de bêtes sombres, probablement des vaches.
  - Sur 90 taches tirées au hasard : 0 animal. Sur 40 changements tirés au hasard : 0 animal.
  - Animaux/km² : **borne basse seulement**, 0,10 à 0,15. Le vrai total n'est pas mesuré, car le rappel sur les animaux est inconnu.
- **Ce qui ne bouge pas :** parmi les taches les mieux classées par l'heuristique, 66 à 77 % sont au même endroit les trois années (rochers, buissons). Le filtre « vu une seule année » est le plus utile de tous.
- **Ce qui bouge :** 2 097 à 3 091 objets par an ne sont vus qu'une seule année.
  - Ceux qui sont vivants sont surtout des **randonneurs**. Sur les changements étiquetés, il y a 25 personnes pour 5 animaux.
- **Classifieur :**
  - « animal » : non mesuré, avec seulement 3 animaux à l'entraînement ;
  - « vivant » (animal ou personne), ResNet18 : AP 0,745, précision 0,75, rappel 0,55, sur un test de 147 vignettes dont 11 positives. L'heuristique fait AP 0,13.
- **OWLv2 échoue sur les animaux** : 0 animal trouvé, quelle que soit la requête. Il fait mieux sur les personnes, avec une précision de 0,52 et un rappel de 0,38.
- **Détecteur de couleur, précision mesurée** (vrai positif = personne ou objet humain) :
  - **rouge 97/97 (IC95 96–100 %)** ;
  - orange 25 % ;
  - bleu 16 %.
  - Combiné au statut « vu une seule année » sur trois années, la précision monte à **58/74 = 78 %, toutes teintes**.
  - Le **matériel coloré nouveau de 2023** sur 2623-1092 est confirmé comme « objet ».
- **Pièges saisonniers vus grâce à 2017 :** les mélèzes jaunis donnent des centaines de faux « orange », et il y a de la neige fraîche par endroits en 2023.

## 1. Données

| Élément | Valeur mesurée |
|---|---|
| Carreaux traités | 20 carreaux × 3 années (2017, 2020, 2023) = 60 images 10000×10000 px |
| Téléchargés | 56 carreaux, 2,64 Go, dont les 20 carreaux 2017 (0,93 Go), ajoutés ensuite |
| Déjà présents | 4 carreaux 2023 (N 1091) réutilisés par lien symbolique depuis `gorner_2023_pleine_resolution/`, rien supprimé |
| Total compté contre la limite de 5 Go | **4,38 Go** : carreaux 2,64 + environnement Python (borne haute) 1,07 + OWLv2 0,62 + ResNet18 0,047. Journal : `data/download_ledger.csv` |
| Grounding DINO | non téléchargé (0,69 Go), voir §6 |
| Résolution réelle | sur 2625-1091 (2023), seulement 1,9 % de l'énergie spatiale est au-dessus de la fréquence de Nyquist à 25 cm, donc l'image 10 cm contient en pratique du 25 cm. Sur 2625-1092 : 0,97 % (2020) et 3,7 % (2023). |
| Netteté | 2020 est plus flou que 2023 : netteté moyenne 0,252 contre 0,306. Pour la comparaison, l'image 2023 a été floutée sur les 20 carreaux (sigma 0,43–0,65 px, médiane 0,54). |
| Date de prise de vue | absente du STAC (seulement l'année) |

## 2. Méthode sans entraînement (étape 4)

1. Rééchantillonnage 10 cm → 25 cm (moyenne de surface), avec une marge de 16 m prise dans les carreaux voisins.
2. Fond local robuste : écart à la médiane locale (31 px), divisé par le MAD.
3. Taches LoG multi-échelle (sigma 1–2,8 px), clair et sombre séparés. Composantes par hystérésis (z 2,5 / 4,0), longueur 3–15 px (clair) ou 3–20 px (sombre).
4. Direction du soleil estimée sur les paires clair→sombre adjacentes (rochers, bâtiments) :
   - 2020 : médiane 146° (137–151,5°).
   - 2023 : médiane 163,8° (157,3–176°).
   - Trois carreaux par année retombent sur la médiane des autres, parce que leur estimation était faible ou s'écartait de plus de 25°.
5. Indice d'ombre portée : contraste du côté opposé au soleil. Score heuristique combinant contraste, ombre, végétation autour, forme et pénalité « vert ».

Candidats bruts : **244 583 en 2020, 286 100 en 2023**, soit environ 120 à 140 par hectare.

## 3. Changement 2020 ↔ 2023 (étape 5)

Le recalage se fait par corrélation de phase par blocs (256 px, sous-pixel au 1/20). Le champ de déplacement est lissé, appliqué, puis **vérifié** en recorrélant après correction.

- Décalage initial déjà faible : médiane 0,05–0,55 px selon le carreau.
- Résidu après correction : **médiane 0,21 px (≈ 5 cm)**, p90 médian 0,93 px. Sous 1 px au p90 sur 10 carreaux sur 20.
- **Pas sous-pixel** en forêt, sur forte pente ou sur zone sans texture : 2623-1094 (résidu médian 2,38 px, p90 9,34 px), 2624-1091 (p90 6,0), 2624-1094 (5,3), 2627-1094 (4,0), 2623-1093 (3,4), 2625-1091 (2,5, seulement 163/961 blocs utilisables).

| carreau | résidu médian (px) | résidu p90 (px) | blocs utilisés | soleil 2020 | soleil 2023 | changements 2020 / 2023 |
|---|---|---|---|---|---|---|
| 2623-1091 | 0.21 | 0.81 | 726/961 | 148° | 164° (méd.) | 310 / 367 |
| 2623-1092 | 0.21 | 0.61 | 786/961 | 146° (méd.) | 157° | 327 / 521 |
| 2623-1093 | 0.21 | 3.43 | 607/961 | 141° | 163° | 308 / 462 |
| 2623-1094 | 2.38 | 9.34 | 214/961 | 146° (méd.) | 164° (méd.) | 693 / 785 |
| 2624-1091 | 0.30 | 6.00 | 260/961 | 147° | 159° | 265 / 198 |
| 2624-1092 | 0.18 | 0.52 | 855/961 | 137° | 164° | 333 / 541 |
| 2624-1093 | 0.16 | 0.74 | 845/961 | 146° | 162° | 537 / 652 |
| 2624-1094 | 0.40 | 5.31 | 521/961 | 152° | 170° | 680 / 770 |
| 2625-1091 | 0.25 | 2.52 | 163/961 | 143° | 162° | 281 / 282 |
| 2625-1092 | 0.16 | 0.43 | 939/961 | 140° | 162° | 158 / 232 |
| 2625-1093 | 0.15 | 0.40 | 929/961 | 146° | 167° | 163 / 297 |
| 2625-1094 | 0.25 | 1.48 | 642/961 | 149° | 173° | 423 / 736 |
| 2626-1091 | 0.27 | 1.46 | 214/961 | 141° | 158° | 327 / 374 |
| 2626-1092 | 0.20 | 0.67 | 914/961 | 142° | 164° | 233 / 359 |
| 2626-1093 | 0.25 | 1.04 | 863/961 | 146° | 169° | 158 / 394 |
| 2626-1094 | 0.16 | 0.65 | 782/961 | 151° | 170° | 234 / 369 |
| 2627-1091 | 0.14 | 0.76 | 360/961 | 147° | 158° | 226 / 340 |
| 2627-1092 | 0.16 | 0.69 | 889/961 | 146° (méd.) | 164° (méd.) | 159 / 203 |
| 2627-1093 | 0.35 | 1.46 | 866/961 | 142° | 165° | 160 / 166 |
| 2627-1094 | 0.16 | 3.96 | 782/961 | 149° | 176° | 81 / 128 |

Un objet compte comme « présent une année, absent l'autre » si toutes ces conditions sont réunies :
- aucun candidat de même polarité à moins de 4 px l'autre année ;
- |z| < 1,5 l'autre année au même endroit ;
- le contexte autour (41×41 px, centre exclu) se ressemble : NCC ≥ 0,4, ce qui écarte les zones mal recalées ;
- ce n'est pas une ombre collée à un objet clair stable.

**Changements : 6 056 (présents en 2020) et 8 176 (présents en 2023).** Ils forment une source à part dans `detections.csv`. Ces chiffres valent pour la comparaison à deux années. Avec 2017, voir §3 bis.

## 3 bis. Trois années : 2017, 2020, 2023 — ce qui bouge et ce qui ne bouge pas

**Données 2017 :** 20 carreaux, 933 726 223 octets, tous disponibles et téléchargés.

**Méthode :**
- Chaque année plus ancienne est recalée sur 2023.
- Pour chaque paire d'années (2017/2020, 2017/2023, 2020/2023), la netteté est égalisée, puis on cherche les objets présents d'un côté et absents de l'autre, avec les critères du §3.
- Un même objet trouvé dans plusieurs paires est fusionné s'il est de la même année et de la même polarité, à moins de 1 m.
- Pour chaque objet, on note les autres années où il est absent.
- Les résultats 2020/2023 du §3 restent identiques. Vérifié sur 2625-1092 : 390 lignes sur 390 retrouvées.

| | 2017 → 2023 | 2020 → 2023 |
|---|---|---|
| décalage initial (médiane des carreaux) | 0,49 px (0,11–1,71) | 0,30 px (0,07–0,67) |
| **résidu après recalage, médiane des carreaux** | **0,22 px ≈ 5,5 cm** (0,14–1,45) | **0,21 px** (0,14–2,38) |
| résidu p90, médiane des carreaux | 0,86 px | 0,93 px |
| pire carreau | 2623-1094 (forêt) : 1,45 / 6,6 px | même carreau : 2,38 / 9,34 px |

- **Netteté** (médiane des carreaux) : 2017 0,236, 2020 0,238, 2023 0,282. 2017 est aussi flou que 2020. 2023 est flouté pour chaque comparaison : sigma médian 0,48 px contre 2017, 0,54 px contre 2020.
- **Soleil 2017 :** estimé sur l'image pour seulement 7 carreaux sur 20 (139,6–152,6°, médiane 150,7°). Les 13 autres reprennent cette médiane.
- **Saison :** la prise de vue 2017 est plus tardive, avec des ombres plus longues et plus sombres et des mélèzes jaunis (voir plus bas). La date exacte est absente du STAC.

**Ce qui ne bouge pas.** Une tache (blob) compte comme présente une autre année si une tache de même polarité s'y trouve à moins de 1 m, après recalage (`python -m alpdet.multiyear`).

| | 2017 | 2020 | 2023 |
|---|---|---|---|
| taches (tous candidats) | 152 592 | 244 583 | 286 100 |
| présentes les 3 années au même endroit | 62 201 (41 %) | 62 135 (25 %) | 62 441 (22 %) |
| présentes une seule année | 64 876 (43 %) | 113 897 (47 %) | 153 095 (54 %) |
| **taches de score heuristique ≥ 0,6** | 47 | 106 | 344 |
| dont présentes les 3 années | **31 (66 %)** | **73 (69 %)** | **264 (77 %)** |
| dont présentes une seule année | 7 | 17 | 42 |

- **Le haut du classement heuristique est fait aux deux tiers ou plus d'objets fixes** (rochers, buissons, poteaux). C'est ce que je voyais à l'œil au §5, maintenant mesuré.
- Le filtre « présent une seule année » à lui seul écarte 66 à 77 % de ces candidats. Un animal ou une personne n'est en général pas au même endroit trois fois.
- Environ 62 000 taches se retrouvent les trois années au même endroit, et ce sont les mêmes d'une année à l'autre. Elles servent aussi de contrôle : le recalage tient.

**Ce qui bouge.** Les objets « changement » sont fusionnés sur les trois années :

| | 2017 | 2020 | 2023 |
|---|---|---|---|
| objets présents cette année et absents d'au moins une autre | 9 142 | 11 073 | 14 727 |
| dont **absents des deux autres années** (vus une seule fois) | **2 319** | **2 097** | **3 091** |
| dont absents d'une seule des deux autres | 6 823 | 8 976 | 11 636 |

Les objets « vus une seule fois » sont les meilleurs candidats d'objets mobiles : personnes, animaux, véhicules, matériel posé. Ce sont aussi ceux que l'on cherchera sur le Gorner. Ce qu'ils sont vraiment, d'après les étiquettes IA, est au §4 bis.

**Couleur sur trois années.** Le statut d'un candidat couleur dépend maintenant des deux autres années :
- **« une seule année »** : absent des deux autres ;
- **« persistant »** : présent dans les deux ;
- **« partiel »** : présent dans une seule ;
- **« incertain »** : au moins une autre année ne permet pas de conclure.

| rouge + orange + bleu | 2017 | 2020 | 2023 |
|---|---|---|---|
| total | 351 (212 orange, 104 bleu, 35 rouge) | 74 | 310 |
| une seule année / persistant / partiel / incertain | 37 / 11 / 6 / 297 | 26 / 5 / 1 / 42 | 60 / 13 / 12 / 225 |

- **Les orange de 2017 sont des mélèzes jaunis.** 193 des 212 sont sur la rangée N 1094, la forêt sous Riffelalp. Sur 8 tirés au hasard dans les deux carreaux les plus touchés (2625-1094 et 2626-1094), j'ai vu 8 couronnes d'arbres, orange en 2017 et vertes en 2020 et 2023.
- C'est un faux positif saisonnier. Il faut s'y attendre sur le Gorner si les campagnes ne sont pas à la même saison : lichens, herbe sèche, neige fraîche (vue par endroits en 2023).
- Pour l'étiquetage, les orange sont tirés au hasard (60 au plus par année et par teinte) pour ne pas noyer la file sous les mélèzes.

## 4. Ce que j'ai vu dans les vignettes (observation visuelle, PAS une vérité terrain)

Ces constats viennent de ma lecture des vignettes, pas d'étiquettes. Ils ne sont comptés nulle part comme « animaux confirmés ».

- **Randonneurs.** La détection de changement trouve surtout eux : silhouettes sombres avec une longue ombre, souvent par deux, sur les sentiers, certains en rouge, orange ou bleu. Il y en a des dizaines autour de Riffelberg et du Gornergrat, par exemple le groupe 2023 vers E 2626800 / N 1092474.
- **Groupe probable de moutons (Nez noir du Valais), 2020 seulement**, au pied d'une falaise vers E 2625870 / N 1093585 (carreau 2625-1093) :
  - objets blancs allongés d'environ 1,3 m, extrémités noires, avec ombre ;
  - absents en 2023, alors qu'une pierre blanche voisine reste en place et sert de témoin ;
  - 11 changements clairs de 2020 dans un rayon de 60 m.
  - Ids dans la file d'étiquetage (rubrique `grappe_qui_change`) : `2020_2625-1093_c8638x4085`, `c8847x4208`, `c8780x4175`, `c8835x4219`, `c8800x4244`, `c8010x3831`.
  - Carte : https://map.geo.admin.ch/#/map?lang=fr&center=2625870,1093585&z=13&crosshair=marker,2625870,1093585&bgLayer=void&layers=ch.swisstopo.swissimage-product@year=2020
  - Les agents IA ont ensuite étiqueté ce site « animal » sans le connaître : `2020_2625-1093_b8484x3910`, voir §4 bis. Une vérification humaine reste utile.
- **Pas de troupeau de vaches vu.** Les changements « type mouton » tirés au hasard sont surtout des pierres, des ombres et des effets d'éclairage. Un objet blanc isolé d'environ 1 m reste ambigu à 25 cm.

## 4 bis. Étiquetage par agents IA (étiquettes IA, pas une vérité terrain)

**Pourquoi.** Personne n'a étiqueté à la main. J'ai fait étiqueter les 1 004 vignettes de la file par des agents IA, qui lisent les images comme le ferait une personne.

**Protocole** (`alpdet/ai_label.py`, guide `alpdet/ai_label_guide.md`) :
1. Chaque vignette montre trois choses :
   - le contexte de 25,6 m de l'année du candidat, avec un repère au centre ;
   - un zoom de 9,6 m pour **chacune des trois années** au même endroit ;
   - l'année du candidat écrite en magenta.
2. Les vignettes sont mises sur des planches numérotées, 8 par planche, dans **deux ordres différents** (passes A et B).
3. **Huit agents indépendants** ont travaillé, quatre par passe. Chacun ne voyait que le guide et ses planches : ni scores, ni source, ni l'avis de l'autre passe.
4. Étiquettes possibles :
   - animal ;
   - personne ;
   - objet (fait par l'homme) ;
   - pas_animal ;
   - incertain.
5. Les **77 désaccords** ont été re-étiquetés à l'aveugle par un **troisième agent**, puis tranchés par vote majoritaire. Sans majorité, l'étiquette devient « incertain ».
6. La provenance de chaque étiquette est gardée : `ia_consensus` (927), `ia_arbitrage` (69) ou `ia_desaccord` (8).

**Accord entre les deux passes : 92,3 %, kappa de Cohen 0,826** (1 004 vignettes).

| A \ B | animal | personne | objet | pas_animal | incertain |
|---|---|---|---|---|---|
| animal | 5 | 0 | 0 | 0 | 1 |
| personne | 0 | 69 | 5 | 0 | 2 |
| objet | 0 | 7 | 107 | 5 | 8 |
| pas_animal | 0 | 0 | 3 | 712 | 10 |
| incertain | 3 | 4 | 4 | 24 | 34 |

Les désaccords portent surtout sur « incertain » contre une étiquette tranchée, et sur personne contre objet. Exemple : des silhouettes rouge et blanc à longue ombre en 2017, qui restent un point blanc au même endroit les autres années. Ce sont des personnes ou des balises fixes.

**Résultat final :** 738 pas_animal, 125 objets, 79 personnes, 55 incertains, **7 animaux**.

| rubrique de la file | n | animal | personne | objet | pas_animal | incertain |
|---|---|---|---|---|---|---|
| taches tirées au hasard (2017, 2020, 2023) | 90 | **0** | 0 | 0 | 90 | 0 |
| meilleures taches (heuristique) | 120 | 2 | 5 | 5 | 105 | 3 |
| changements tirés au hasard | 40 | **0** | 1 | 3 | 34 | 2 |
| meilleurs changements | 80 | 1 | 9 | 7 | 56 | 7 |
| changements « type mouton » | 134 | 3 | 6 | 9 | 97 | 19 |
| grappes qui changent | 72 | 1 | 0 | 0 | 63 | 8 |
| 2017 : vus une seule année (60 meilleurs, 39 au hasard) | 99 | 0 | 9 | 1 | 82 | 7 |
| couleur (rouge, orange, bleu au hasard) | 369 | 0 | 49 | 100 | 211 | 9 |

**Les 7 animaux** (`outputs/confirmed.csv`), avec ma propre lecture de chaque vignette :

| id | provenance | E / N (LV95) | ma lecture |
|---|---|---|---|
| `2017_2624-1093_c2572x5576` | consensus | 2624257 / 1093442 | groupe d'ovales crème près d'un sentier, 2017 seulement : moutons plausibles |
| `2017_2624-1094_c7291x8922` | consensus | 2624729 / 1094108 | ovale gris isolé, 2017 seulement : **faible** |
| `2020_2624-1094_c1922x5538` | consensus | 2624192 / 1094446 | **file de cinq bêtes sombres d'environ 1,4 m sur un sentier**, 2020 : vaches probables |
| `2020_2625-1093_b8484x3910` | arbitrage | 2625848 / 1093609 | blanc à extrémité noire, avec ombre. C'est **le site des moutons Nez noir de 2020** déjà repéré au §4 : les agents le retrouvent sans le savoir |
| `2023_2623-1092_c0219x0839` | consensus | 2623022 / 1092916 | formes blanches à partie noire entre les arbustes, 2023 seulement : moutons plausibles |
| `2023_2624-1092_b5241x0131` | consensus | 2624524 / 1092987 | **ambigu**, voir ci-dessous |
| `2023_2627-1093_c3218x4798` | arbitrage | 2627322 / 1093520 | blanc avec partie noire sur l'herbe, 2023 seulement : plausible |

**Le cas ambigu, `2023_2624-1092_b5241x0131`** (vu en pleine résolution 10 cm) : quatre formes blanches d'environ 0,8 m, chacune avec une partie noire d'environ 0,7 m, **toujours au nord**.
- La partie noire est donc une ombre portée, pas une tête : quatre moutons ne regarderaient pas tous dans la même direction.
- La hauteur correspond à des moutons ou à des **personnes assises** en blanc, et elles sont à côté d'un sentier.
- Les deux passes ont dit « animal ». Pour moi, ce n'est pas tranchable à 25 cm.

**Animaux par km² : borne basse seulement.** On compte 2 (2017), 2 (2020) et 3 (2023) animaux étiquetés sur 20 km², soit 0,10 à 0,15/km². Seule une petite partie des candidats a été regardée, et le rappel sur les animaux est **non mesuré** : le vrai nombre peut être bien plus élevé.

**Ce qui bouge, d'après les étiquettes.**
- Parmi les changements étiquetés vus une seule année : 19 personnes, 11 objets et 3 animaux sur 239.
- Parmi les changements absents d'une seule autre année : 6 personnes, 9 objets et 2 animaux sur 186.

Le filtre « une seule année » enrichit donc en objets mobiles, mais la plupart restent des ombres, des pierres ou des effets d'éclairage.

## 5. Faux positifs typiques

- **Blob, classement heuristique :** le haut du classement est fait de **blocs rocheux avec leur ombre**. Avant d'ajouter la pénalité « vert », une **couronne d'arbre** arrivait en tête. Pierres claires sur pâturage, buissons et petits conifères isolés, bords de sentier, neige résiduelle.
- **Changement :**
  - ombres de blocs et de crevasses qui tournent entre les deux azimuts solaires (146° → 164°) ;
  - couronnes d'arbres ;
  - paravalanches ;
  - **poteaux de caténaire** du train du Gornergrat ;
  - différences de flou entre 2020 et 2023 ;
  - zones mal recalées (forêt, pentes raides).
- **OWLv2 :**
  - meilleur « an aerial photo of a sheep » (0,33) : un tas de pierres ;
  - meilleur « an aerial photo of a cow » (0,383) : un affleurement rocheux et son ombre.
- **Saison, vu grâce à 2017 :**
  - **mélèzes jaunis** en 2017 : 57 des 60 « orange » 2017 étiquetés sont « pas animal » ;
  - **neige fraîche** par endroits en 2023 ;
  - ombres plus longues en 2017.
- **Couleur bleue :** ombres de rochers éclairées par le ciel et neige dans l'ombre. Sur 109 bleus 2023 étiquetés, 95 sont « pas animal ».
- **Balises rouge et blanc** (piquets, marques de sentier) : vues comme des silhouettes à longue ombre en 2017. Les agents hésitent entre personne et objet.

## 6. Classifieur et modèles ouverts (étapes 6 et 7)

Le classifieur (`alpdet/classify.py`) est entraîné sur les étiquettes IA, en ne gardant que les candidats blob et changement : 589 vignettes, sans les « incertain ».
- Le test est fixe : une vignette sur 4, choisie par hachage de l'id. Il compte 147 vignettes.
- Trois modèles : régression logistique sur caractéristiques, petit CNN et ResNet18 pré-entraîné, sur des vignettes 64×64.

**Cible « animal » : non mesuré.** Il n'y a que 7 animaux en tout, 3 à l'entraînement et 4 au test. Le minimum fixé est de 15 positifs à l'entraînement. Entraîner avec 3 exemples n'aurait aucun sens.

**Cible « vivant » (animal ou personne) : mesuré.** 37 positifs, dont 26 à l'entraînement et 11 au test. Le taux de positifs au test est de 7,5 %.

| modèle (test : 147 vignettes, 11 positives) | AP | précision (IC95) | rappel (IC95) |
|---|---|---|---|
| score heuristique, seuil 0,6 (référence) | 0,131 | 0,11 | 0,82 |
| régression logistique sur caractéristiques | 0,563 | 0,26 (0,14–0,43) | 0,73 (0,43–0,90) |
| petit CNN | 0,279 | 0,17 (0,09–0,31) | 0,64 (0,35–0,85) |
| **ResNet18 pré-entraîné** | **0,745** | **0,75 (0,41–0,93)** | **0,55 (0,28–0,79)** |

- **Le ResNet18 fait nettement mieux que l'heuristique** : AP 0,745 contre 0,131. Mais 11 positifs au test, c'est très peu, et les intervalles sont larges.
- Ces chiffres valent sur la file d'étiquetage, qui sur-représente les bons candidats. Sur l'ensemble des candidats, la précision serait plus basse : **non mesuré**.
- Appliqué aux 34 942 objets « changement » des trois années, il retient (p ≥ 0,5) 191 objets en 2017, 257 en 2020 et 506 en 2023 (`outputs/classifier_scores_vivant.csv.gz`).
  - Parmi les objets vus une seule année, il en retient 112, 113 et 231.
  - J'ai regardé 8 de ces détections tirées au hasard, en dehors des étiquettes : 5 personnes, 1 bord de toit, 2 taches sombres sur éboulis ou glace. C'est une lecture visuelle, pas une mesure.

**OWLv2** (`google/owlv2-base-patch16-ensemble`, local) a été lancé sur les 1 004 vignettes de la file, en fenêtres natives de 38,4 m, et évalué contre les étiquettes IA (949 tranchées, dont 7 animaux et 79 personnes).

| requête | score max sur 1 004 | animaux trouvés (seuil 0,1) | AP « animal » |
|---|---|---|---|
| sheep | 0,145 | 0 / 7 | 0,065 |
| cow | 0,162 | 0 / 7 | 0,007 |
| goat | 0,323 | 0 / 7 | 0,007 |
| animal | 0,391 | 0 / 7 | 0,006 |
| an aerial photo of a sheep | 0,33 | 0 / 7 | 0,028 |
| an aerial photo of a cow | 0,497 | 1 / 7 (et 25 faux) | 0,032 |

- Pour les animaux, les scores moyens sont presque nuls (0 à 0,04), aussi bas sur les animaux que sur le reste.
- **Personnes**, requête « a person » contre les 79 vignettes « personne » : précision 0,52 (0,39–0,64), rappel 0,38 (0,28–0,49), AP 0,43.
- **Verdict franc : OWLv2 échoue complètement sur les animaux à 25 cm.** Il trouve une partie des personnes, moins bien que le ResNet18 entraîné sur 26 positifs.

**Grounding DINO : non testé.** OWLv2 échouait déjà nettement. Le modèle coûtait 0,69 Go de plus sur le budget, et le même problème est attendu : un animal ne fait que 4 à 6 pixels, alors que ces modèles ont appris sur des objets de dizaines de pixels.

## 7. Taille minimale détectable de façon fiable à 25 cm

Mesure par **test d'injection** :
- objets synthétiques (ellipse plus ombre portée) rendus à 10 cm, flous (PSF 0,55 px), compressés JPEG q85, puis ramenés à 25 cm ;
- 8 192 objets par détecteur, sur 4 fonds réels de 16 ha chacun, 31 à 52 objets par case du tableau ;
- un objet compte comme « détecté » si un candidat tombe à moins de max(0,5 m ; demi-longueur).

**« Fiable » = ≥ 90 % de détection.** Les objets synthétiques sont idéalisés, donc ces chiffres sont **optimistes** pour de vrais animaux.

### Détecteur de luminance (blob), pour les animaux

| fond | objet | 0,5 m | 0,75 m | 1 m | 1,25 m | 1,5 m | 2 m | 2,5 m | 3 m |
|---|---|---|---|---|---|---|---|---|---|
| prairie | blanc (mouton) | 9 % | 29 % | 48 % | 59 % | 73 % | 76 % | 82 % | 79 % |
| prairie | noir (vache d'Hérens) | 26 % | 46 % | 61 % | 72 % | 73 % | 76 % | 64 % | 65 % |
| prairie | brun (chamois/bouquetin) | 5 % | 14 % | 26 % | 43 % | 39 % | 50 % | 47 % | 44 % |
| alpage (Riffelberg) | blanc (mouton) | 9 % | 38 % | 43 % | 54 % | 79 % | 84 % | 88 % | 90 % |
| alpage (Riffelberg) | noir (vache d'Hérens) | 16 % | 63 % | 87 % | 86 % | 93 % | 92 % | 98 % | 96 % |
| alpage (Riffelberg) | brun (chamois/bouquetin) | 2 % | 8 % | 24 % | 31 % | 53 % | 60 % | 60 % | 66 % |
| moraine | blanc (mouton) | 10 % | 23 % | 33 % | 40 % | 62 % | 60 % | 72 % | 76 % |
| moraine | noir | 51 % | 71 % | 89 % | 80 % | 85 % | 84 % | 88 % | 86 % |
| moraine | brun | 22 % | 66 % | 66 % | 72 % | 74 % | 82 % | 82 % | 72 % |
| glacier | blanc | 0 % | 2 % | 36 % | 44 % | 76 % | 62 % | 79 % | 73 % |
| glacier | noir | 6 % | 37 % | 48 % | 61 % | 70 % | 65 % | 72 % | 80 % |
| glacier | brun | 0 % | 6 % | 11 % | 14 % | 20 % | 38 % | 44 % | 28 % |

Candidats sur le fond réel avant injection : prairie 159/ha, alpage 254/ha, moraine 192/ha, glacier 282/ha.

À cette densité, un candidat tombe par hasard dans le rayon de tolérance environ 2 % du temps pour un objet de 1 m, et jusqu'à environ 20 % pour 3 m sur glacier. C'est un calcul à partir de la densité, pas une mesure. Les taux des grandes tailles sont donc un peu gonflés. Beaucoup d'échecs viennent d'une fusion avec un sentier ou un rocher, qui rend l'objet trop long, ou d'un contraste de luminance trop faible (rouge et orange sur l'herbe, brun sur tout fond).

**Réponse :** avec la luminance seule, **aucune taille d'animal n'est détectée de façon fiable sur tous les fonds**.
- Seul un objet noir d'au moins 1,5 m sur alpage passe 90 % (93 %), ce qui correspond à une vache d'Hérens.
- Un mouton blanc de 1,5 m est trouvé dans 73–79 % des cas sur prairie et alpage, 62 % sur moraine.
- Un chamois ou bouquetin brun de 1,5 m : 20–74 % selon le fond.

Et être trouvé ne suffit pas : il faut ensuite ressortir du lot des 150 à 280 candidats par hectare. La capacité du classement à le faire est **non mesurée**.

### Détecteur de couleur (écart a*/b* au fond local), pour le matériel coloré

| fond | objet | 0,5 m | 0,75 m | 1 m | 1,25 m | 1,5 m | 2 m |
|---|---|---|---|---|---|---|---|
| prairie | rouge / orange / bleu | 4 / 3 / 24 % | 82 / 74 / 87 % | 94 / 91 / 95 % | 98 / 100 / 100 % | 97 / 97 / 100 % | 100 % |
| alpage (Riffelberg) | rouge / orange / bleu | 6 / 0 / 13 % | 72 / 56 / 87 % | 100 / 86 / 98 % | 100 % | 100 % | 100 % |
| moraine | rouge / orange / bleu | 17 / 30 / 13 % | 94 / 98 / 100 % | 100 % | 100 % | 100 % | 100 / 100 / 98 % |
| glacier | rouge / orange / bleu | 9 / 14 / 24 % | 88 / 93 / 92 % | 100 / 93 / 96 % | 100 % | 100 % | 100 % |

Candidats sur le fond réel avant injection : alpage 1/ha, prairie 2/ha, glacier 8/ha, moraine 11/ha. Il ne voit pas le blanc (0–2 %), ce qui est attendu.

**Réponse :** un objet rouge, orange ou bleu saturé est détecté de façon fiable **dès 1,25 m sur tous les fonds**. Dès 1 m, c'est vrai partout sauf l'orange sur alpage (86 %). Dès 0,75 m sur moraine et glacier, sauf le rouge sur glacier (88 %).

Ce premier tableau compte un objet comme trouvé dès qu'un candidat tombe à côté, quelle que soit sa teinte. Sur les vrais carreaux, il a fallu ajouter un seuil pour le bleu (§7 bis) : les ombres de rochers, éclairées par le ciel, sont bleutées.

**Nouveau test, plus strict :**
- l'objet doit être trouvé **et** classé dans la bonne teinte, avec le seuil bleu C ≥ 28 ;
- 4 fonds × 2 tirages, 59 à 85 objets par case ;
- rouge 15–50°, orange 50–80°, bleu 200–330° de teinte Lab, chroma ≥ 20 (≥ 28 pour le bleu).

| fond | objet | 0,5 m | 0,75 m | 1 m | 1,25 m | 1,5 m | 2 m | 2,5 m | 3 m |
|---|---|---|---|---|---|---|---|---|---|
| prairie | rouge | 5 % | 68 % | 92 % | 96 % | 98 % | 100 % | 100 % | 98 % |
| prairie | orange | 2 % | 77 % | 91 % | 97 % | 98 % | 100 % | 100 % | 100 % |
| prairie | bleu | 0 % | 10 % | 93 % | 98 % | 98 % | 98 % | 100 % | 100 % |
| alpage (Riffelberg) | rouge | 0 % | 73 % | 92 % | 97 % | 100 % | 100 % | 100 % | 100 % |
| alpage (Riffelberg) | orange | 1 % | 69 % | 95 % | 93 % | 98 % | 100 % | 100 % | 100 % |
| alpage (Riffelberg) | bleu | 0 % | 3 % | 96 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| moraine | rouge | 1 % | 98 % | 100 % | 100 % | 100 % | 100 % | 100 % | 98 % |
| moraine | orange | 6 % | 100 % | 100 % | 100 % | 100 % | 100 % | 98 % | 100 % |
| moraine | bleu | 0 % | 35 % | 98 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| glacier | rouge | 0 % | 97 % | 100 % | 100 % | 100 % | 100 % | 98 % | 100 % |
| glacier | orange | 4 % | 92 % | 98 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| glacier | bleu | 1 % | 49 % | 98 % | 100 % | 100 % | 100 % | 100 % | 100 % |

Candidats classés rouge, orange ou bleu sur les fonds réels sans injection (16 ha chacun) : 0,19/ha sur alpage, 0,06/ha sur moraine, 0 sur prairie et glacier. Toutes teintes confondues : 1,4 à 11,1/ha.

**Réponse corrigée :** un objet rouge, orange ou bleu saturé est trouvé et bien classé de façon fiable **dès 1 m sur tous les fonds** (91–100 %). À 0,75 m, le rouge et l'orange restent fiables sur moraine et glacier (92–100 %), mais pas le bleu (35–49 %).

## 7 bis. Détecteur couleur sur les vrais carreaux

Lancé sur les 20 carreaux et les deux années (`python -m alpdet.colour`, 48 s pour tout). Pour chaque candidat :
- **Teinte et chroma** prises au pixel le plus anormal.
- **Contrôle de l'autre année, au même endroit**, après recalage :
  - **« nouveau »** : aucun candidat couleur à moins de 1 m, écart de chrominance < 3 dans un disque de 0,5 m, contexte 10 × 10 m ressemblant (NCC ≥ 0,4) ;
  - **« persistant »** : même teinte à moins de 1 m, ou anomalie encore là ;
  - **« incertain »** : le reste.

**Premier passage, avec chroma ≥ 20 pour toutes les teintes.** Le bleu dominait en 2023 : 2 406 candidats, dont 1 452 sur la rangée N 1091 (moraines, bord du glacier). Sur 16 de ces bleus tirés au hasard, j'ai vu 16 ombres de rochers, qui sont éclairées par le ciel et donc bleutées.
- Les ombres ont une chroma de 20,4 à 26,6 (p10–p90). Les objets bleus injectés d'au moins 1 m ont une chroma médiane de 40 à 73.
- Un critère géométrique (sombre, avec un objet clair côté soleil) séparait mal : pour écarter 50 % des ombres, on perdait 11 % des objets bleus injectés.
- **Seuil retenu : bleu seulement si C ≥ 28.** Il écarte 94 % des bleus réels de la rangée N 1091 en 2023 et garde 99–100 % des objets bleus injectés détectés d'au moins 1 m. En dessous, le candidat est classé « bleu_faible » et n'entre pas dans `detections.csv`.

**Comptes mesurés après ce seuil :**

| | 2020 | 2023 |
|---|---|---|
| candidats couleur, toutes teintes | 4 539 | 9 847 |
| dont « bleu_faible » (écartés) | 508 | 2 177 |
| **rouges** | 27 | 37 |
| **orange** | 24 | 44 |
| **bleus** (C ≥ 28) | 23 | 229 |
| total rouge + orange + bleu | **74** | **310** |
| statut nouveau / persistant / incertain | 35 / 9 / 30 | 88 / 39 / 183 |
| à moins de 1,5 m d'un candidat « changement » | 15 | 32 |

- **Densité :** 0 à 10 candidats colorés par km² en 2020 (médiane 2,5), 1 à 75 en 2023 (médiane 10,5).
- **Maximum :** 2626-1092 (Gornergrat) les deux années.
- **Statut « incertain » :** il domine en 2023 sur la rangée N 1091. Le contexte n'y ressemble pas d'une année à l'autre (NCC souvent < 0,4) : neige en 2020 par endroits, glace et moraine qui bougent.

**Lecture visuelle (pas une vérité terrain) de 24 candidats rouge/orange/bleu tirés au hasard :**
- **Rouge et orange : 6 sur 7** sont des personnes ou des objets humains :
  - un groupe de personnes ;
  - une foule et un parasol près de la gare de Riffelalp ;
  - un véhicule rouge ;
  - une personne à une table de pique-nique ;
  - des gens sur la plateforme du Gornergrat ;
  - des objets rouges réguliers près d'une cabane, en 2020.
  - Le 7ᵉ, un point orange sur moraine, est ambigu.
- **Bleu : 4 sur 17** sont de vrais objets :
  - un ensemble bleu et blanc sur un pierrier ;
  - une bâche bleue présente les deux années sur une pente ;
  - du matériel près d'une cabane ;
  - des gens sur la plateforme.
  - Les 13 autres sont des ombres de rochers sur moraine (chroma 28–31), de la neige dans l'ombre (bleue) et des rochers sombres.

**Exemple marquant : du matériel coloré nouveau en 2023, carreau 2623-1092.** Sur un pierrier, un ensemble d'objets rectangulaires bleus, rouges, jaunes et blancs de 1 à 2 m, absents en 2020 : un chantier ou un bivouac. Il est trouvé avec le statut « nouveau ».
- `2023_2623-1092_o3988x6154` (bleu, C 62, E 2623398.8 / N 1092384.6)
- `2023_2623-1092_o5074x7503` (rouge, C 57, E 2623507.5 / N 1092249.7)
- d'autres bleus voisins

C'est exactement le genre de cible visé sur le Gorner.

**Autres faux positifs vus :** toits rouillés, cailloux brun-orange sur la glace, et un point orange dans une ombre profonde.

**Précision mesurée contre les étiquettes IA (§4 bis).**
- Échantillon : 369 candidats couleur.
  - Les rouges sont tous pris.
  - Les orange sont tous pris, sauf en 2017, où 60 sont tirés au hasard sur 212.
  - Les bleus sont tirés au hasard.
- Un vrai positif est une **personne ou un objet humain**. Les « incertain » sont exclus du dénominateur.

| | 2017 | 2020 | 2023 | **toutes années** |
|---|---|---|---|---|
| **rouge** | 33/33 | 27/27 | 37/37 | **97/97 = 100 % (IC95 96–100 %)** |
| **orange** | 3/60 (mélèzes jaunis) | 11/21 | 16/41 | **30/122 = 25 % (18–33 %)** |
| **bleu** | 0/22 | 8/10 | 14/109 | **22/141 = 16 % (10–23 %)** |

**Le statut sur trois années est le meilleur filtre :**

| statut couleur (3 années) | humain / tranché | précision |
|---|---|---|
| **vu une seule année** | 58 / 74 | **78 % (68–86 %)** |
| persistant (présent les 3 années) | 11 / 24 | 46 % |
| incertain (contexte qui change) | 72 / 248 | 29 % |

Par teinte, pour « vu une seule année » :
- rouge 39/39 ;
- orange 9/13 ;
- bleu 10/22 (au lieu de 11/113 en « incertain »).

**Le matériel nouveau de 2023 sur 2623-1092 est confirmé :** `2023_2623-1092_o3988x6154` (bleu) et `2023_2623-1092_o5130x7502` sont étiquetés « objet » par les agents.

## 8. Ce qui a marché, ce qui n'a pas marché

**Marché :**
- Téléchargement ciblé et budget tenu : 4,38 Go sur 5, trois années comprises.
- Recalage sur trois années : 2017 → 2023 a un résidu médian de 0,22 px, comme 2020 → 2023.
- Le critère « vu une seule année, à partir de trois années » : c'est le filtre le plus efficace mesuré.
  - Il écarte 66 à 77 % des meilleures taches heuristiques, qui sont fixes.
  - Il fait passer la précision couleur de 29 % (« incertain ») à 78 %.
- L'étiquetage par agents IA en double aveugle : accord de 92 %, kappa 0,83, avec des cas difficiles bien isolés.
- Le classifieur ResNet18 « vivant » (animal ou personne) : AP 0,745 contre 0,131 pour l'heuristique (test de 147 vignettes).
- Le détecteur rouge : 97/97.
- Estimation de l'azimut du soleil sur les ombres, cohérente d'un carreau à l'autre.
- Recalage sous-pixel vérifié sur les pâturages et rochers (résidu médian 0,21 px).
- Détection de changement capable de trouver des personnes, avec leurs vêtements colorés.
- Le test d'injection lui-même : il a trouvé **trois bugs réels**, corrigés avant les résultats ci-dessus :
  1. Décalage d'un indice entre graine LoG et composante : chaque tache recevait le score de sa voisine, et tous les carreaux ont été recalculés.
  2. L'écart-type local gonflé par l'objet lui-même : remplacé par médiane/MAD.
  3. Une graine sombre effacée par une voisine claire : polarités désormais séparées.
- Détecteur couleur en injection, et sur les vrais carreaux pour le rouge : il retrouve des personnes et du matériel coloré, dont un ensemble d'objets nouveaux en 2023, confirmé par les étiquettes IA.

**Pas marché :**
- Le classement heuristique des taches : il remonte des rochers, pas des animaux.
- **Les animaux eux-mêmes.** Ils sont trop rares et trop petits à 25 cm :
  - seulement 7 dans 1 004 vignettes, et 0 dans 130 candidats tirés au hasard ;
  - un mouton isolé ressemble à une pierre claire, une personne assise en blanc à un mouton ;
  - le classifieur « animal » n'a pas pu être entraîné.
- OWLv2 sur les animaux : 0 sur 7.
- Le changement en forêt et sur forte pente, à cause des ombres qui tournent et du recalage qui n'est plus sous-pixel.
- Le flou plus fort de 2017 et 2020 par rapport à 2023.
- L'orange de 2017 : les mélèzes jaunis donnent 3 vrais sur 60.
- Le bleu sur les vrais carreaux : 16 % de précision. Les ombres éclairées par le ciel et la neige dans l'ombre sont bleues.
- L'azimut du soleil de 2017 n'a pu être estimé que sur 7 carreaux sur 20, à cause des ombres longues et de la faible texture.

## 9. Fichiers produits

- `outputs/detections.csv` : **36 174 détections** sur trois années. Colonnes : id, year, tile, x_px/y_px (grille 10 cm du carreau), E/N LV95, lat/lon, score, source, plus des colonnes de diagnostic.
  - Taches de score heuristique ≥ 0,6 : 47 (2017), 106 (2020), 344 (2023).
  - Tous les objets « changement » : 9 142 (2017), 11 073 (2020), 14 727 (2023). Les colonnes `absent_in` et `single_year` disent dans quelles autres années ils manquent.
  - Candidats « couleur » rouge, orange ou bleu : 351 (2017), 74 (2020), 310 (2023), avec teinte, statut sur trois années et chroma.
  - `label` et `label_source` : étiquette IA et provenance pour les 914 candidats étiquetés.
- `outputs/confirmed.csv` : les 7 animaux, 79 personnes et 125 objets étiquetés, avec coordonnées et provenance.
- `outputs/label_stats.json` : étiquettes par rubrique, par année, par source, et précision couleur.
- `outputs/multiyear_summary.json` et `work/blob_persistence.csv.gz` : ce qui bouge et ce qui ne bouge pas.
- `outputs/classifier_metrics_vivant.json`, `outputs/classifier_scores_vivant.csv.gz` (p_vivant pour les 34 942 objets « changement »), `outputs/classifier_metrics.json` (cible animal : non mesuré).
- `outputs/owlv2_scores.csv` (1 004 vignettes), `outputs/owlv2_metrics.json`.
- **`outputs/carte.html`** : carte des 20 km² sur fond SWISSIMAGE 2017, 2020 ou 2023, à 1 m. Fonds dans `outputs/carte/`.
  - Code couleur : **jaune = animal**, **magenta = personne**, cyan = objet humain, cercle blanc = « vivant » probable non vérifié (classifieur).
  - Un clic sur un point ouvre sa vignette des trois années, la provenance de l'étiquette et le lien map.geo.admin.ch.
  - À ouvrir via le serveur local : http://127.0.0.1:8765/outputs/carte.html. On la régénère avec `python -m alpdet.make_map`.
- `outputs/gallery.html` : vignettes zoomées, avec le contexte et un zoom par année, et un lien map.geo.admin.ch sur la bonne année. À ouvrir via le serveur local.
- `work/label/index.html` : page d'étiquetage, 1 004 vignettes. Les étiquettes IA sont dans `labels/labels.csv`, avec la colonne `time` = provenance. Une étiquette humaine ajoutée par la page reste prioritaire.
- `work/ai_label/` : planches des passes A, B et C, réponses brutes de chaque agent (`results/`), `passes_AB.csv`, `disagreements.csv`, `agreement.json`, `final_detail.csv`.
- `outputs/stats.json`, `outputs/injection_test.csv`, `outputs/injection_summary.json`.

## 10. Comment relancer

Commandes à lancer depuis le dossier du projet.

Tout le pipeline sur une liste de carreaux : téléchargement, détection, changement, détecteur couleur, export, et classifieur s'il y a des étiquettes.

```bash
.venv/bin/python run_pipeline.py --tiles 2623-2627x1091-1094 --years 2017,2020,2023
```

Le détecteur couleur seul, sur les carreaux déjà traités (il réutilise le recalage) :

```bash
.venv/bin/python -m alpdet.colour --tiles 2623-2627x1091-1094 --years 2017,2020,2023
```

Ce qui bouge et ce qui ne bouge pas (persistance des taches, objets vus une seule année) :

```bash
.venv/bin/python -m alpdet.multiyear
```

Étiquetage IA :
1. Fabriquer les planches des passes A et B.
2. Faire étiqueter chaque planche par un agent IA, en suivant `alpdet/ai_label_guide.md`. Chaque agent écrit `work/ai_label/results/<passe>_<nom>.json`.
3. Fusionner, fabriquer les planches d'arbitrage C, faire étiqueter C, puis écrire `labels/labels.csv`.

```bash
.venv/bin/python -m alpdet.ai_label sheets
```

```bash
.venv/bin/python -m alpdet.ai_label merge && .venv/bin/python -m alpdet.ai_label sheets_c
```

```bash
.venv/bin/python -m alpdet.ai_label final && .venv/bin/python -m alpdet.label_stats
```

Classifieur « vivant » (animal ou personne), entraînement puis évaluation :

```bash
.venv/bin/python -m alpdet.classify train --target vivant
```

Étiquetage humain, en complément ou pour corriger les étiquettes IA. Touches : A = animal, N = pas animal, P = personne, O = objet humain, U = incertain, J/K pour naviguer, M pour la carte. Page : http://127.0.0.1:8765/work/label/, une fois le serveur lancé :

```bash
.venv/bin/python -m alpdet.label_server --port 8765
```

Puis réévaluer OWLv2 et régénérer `detections.csv` et la galerie :

```bash
.venv/bin/python -m alpdet.openvocab eval && .venv/bin/python run_pipeline.py --skip-processing
```

## 11. Verdict : peut-on passer au Gorner (matériel coloré et objets nouveaux, 2017 / 2020 / 2023) ?

**Oui pour le matériel rouge, et pour l'orange vu une seule année, avec tri des candidats par agents IA. Non pour les objets sans couleur vive. Non pour les « objets nouveaux » sur la glace tant que le glacier n'est pas recalé sur lui-même.**

Toutes les précisions ci-dessous sont mesurées contre des étiquettes IA (§4 bis), pas contre une vérité terrain.

- **Rouge : prêt.**
  - Précision réelle de 97/97 (IC95 96–100 %) sur trois années.
  - En injection, il trouve et classe correctement ≥ 92 % des objets dès 0,75 m sur moraine et glacier.
  - Le volume est faible : 27 à 37 rouges par année sur 20 km². Chaque candidat peut être regardé.
- **Orange : seulement avec le filtre trois années.**
  - Précision brute de 25 %. Les mélèzes jaunis de 2017 donnent 3 vrais sur 60, contre 11 sur 21 en 2020.
  - Pour l'orange « vu une seule année » : 9 sur 13.
  - Sur le Gorner, il n'y a pas de mélèzes, mais il faudra surveiller les lichens, la rouille et les cailloux brun-orange sur la glace.
- **Bleu : pas fiable seul.**
  - Précision brute de 16 %, à cause des ombres éclairées par le ciel et de la neige dans l'ombre.
  - Pour le bleu « vu une seule année » : 10 sur 22.
  - Sur la langue du Gorner (glace bleue, crevasses), il faut s'attendre à pire. À garder pour un tri par agents ou par humain, pas pour une alerte automatique.
- **Le statut trois années est l'outil clé.** Une couleur vue une seule année est humaine à 78 % (58 sur 74). Quand le contexte change (« incertain »), c'est seulement 29 %.
  - 2017 apporte donc beaucoup, à condition de connaître la saison de chaque campagne.
  - La date exacte des prises de vue est absente du STAC.
- **Objets nouveaux sur la glace : pas prêt.**
  - Le test « présent une année, absent les autres au même endroit » suppose un sol fixe.
  - La glace avance entre les campagnes. Sa vitesse n'est pas mesurée ici, mais sur une langue de glacier elle peut dépasser la limite de 20 px (5 m) du recalage actuel. Il faut un recalage propre au glacier, par suivi des motifs de la glace, ou une comparaison par voisinage large.
  - Sur glacier, le recalage est **non mesuré**.
- **Restes ou équipements de couleur terne** (brun, gris, noir) : non détectables de façon fiable.
  - En injection, le brun est trouvé à 11–44 % sur glacier, entre 1 et 3 m.
  - Le détecteur de luminance sort environ 280 candidats par hectare sur glacier.
- **Tri des candidats par agents IA : utilisable.**
  - Deux passes indépendantes concordent à 92 % (kappa 0,83). Les cas difficiles sortent tout seuls, comme désaccords à arbitrer.
  - Pour quelques centaines de candidats couleur par campagne, c'est faisable.
  - Il faut garder une vérification humaine des positifs : par exemple, des personnes assises en blanc sont prises pour des moutons (§4 bis).
- **Animaux (le test de cette étape) : partiellement validé.**
  - Les **groupes** sont trouvés : moutons Nez noir de 2020, groupes de moutons de 2017, file de vaches de 2020.
  - Un **animal isolé** n'est pas distinguable de façon fiable d'une pierre claire ou d'une personne assise à 25 cm.
  - Il n'y a que 7 animaux sur 1 004 vignettes. Le classifieur « animal » n'a pas pu être entraîné, et le rappel sur les animaux est non mesuré.
  - Le classifieur « vivant » (animal ou personne) fonctionne : AP 0,745 sur 147 vignettes de test. C'est le plus proche de la cible « personne disparue ».
- **Données pour le Gorner.**
  - Les carreaux 2023 de la langue (N 1089–1091) sont déjà là. Il manque 2017 et 2020 pour N 1089–1090, soit 16 carreaux.
  - À environ 47 Mo par carreau (moyenne mesurée en 2017 ici), cela fait environ 0,75 Go. C'est une estimation, pas une mesure.
  - Il ne reste que 0,50 Go sur les 5 Go (articles de `docs/papers/` compris, 0,12 Go). L'environnement Python est compté pour 1,07 Go, une borne haute. Le mesurer exactement libérerait probablement de la place ; sinon, il faudra choisir les carreaux.

## Glacier : suivi de la glace et modèle d'écoulement (20 décembre 2026)

Cette section remplace ce qui est dit plus haut sur le mouvement de la glace (« non mesuré ») et sur le budget restant.

- Vitesse de surface de la langue mesurée sur 2017-2020-2023 : `docs/suivi_glace_gorner.md`.
- Modèle d'écoulement et carte de recherche 2025-2030 : `docs/modele_gorner.md`.
- Recherche d'objets colorés dans la zone prévue, sur la langue et dans le haut que seul le modèle à surface mobile désigne (14,6 km²), photos 2020 et 2023 : 4 043 taches regardées, aucun équipement trouvé, pour des objets vifs d'environ 1,5 m ou plus. Détail et limites : `docs/recherche_zone_gorner.md`.
- Vraies découvertes sur le Gorner : aucune publiée avec un lieu de perte. Le modèle reste non testé sur un cas réel. Selon le modèle, les deux premières fouilles contiennent 85 à 95 % des objets déjà sortis en 2023 : `docs/cas_reels_gorner.md`.
- **Test sur un vrai cas, l'Aletsch 1926 → 2012 (Jouvet et Funk 2014) : pas retrouvé.** Depuis le lieu exact de la découverte, notre modèle finit à 3,4 km de leur point et 17 ans trop tard. Partir 300 m plus au large ramène à 414 m, choix fait après coup. Détail : `docs/aletsch_1926.md`.
- Carte de recherche refaite avec l'erreur de trajet mesurée : la zone tient (88 % des sorties simulées restent dans l'ancienne), une perte unique s'étale sur des centaines de mètres et plusieurs années. `docs/zones_gorner_erreur.md`.
- **Cause de l'écart de l'Aletsch trouvée : l'écoulement ne respectait pas le budget de neige.** Corrigé : 528 m au lieu de 3,4 km, 96 % des tirages à moins de 1,5 km contre 3 %. La même correction échoue sur le Gorner (bilans du Findel) : carte inchangée, effet du défaut non mesuré. `docs/aletsch_cause.md`.
- **Surface mobile, comme dans l'article (`docs/surface_mobile.md`).** Aletsch : même ligne que l'article à 26 m près, mais 1,56 km trop court. Gorner, avec la fonte mesurée sur place par Renaud (1952) : 1 scénario sur 4 passe les seuils fixés d'avance, il en fallait 3, donc carte non remplacée. La zone à 80 % actuelle ne contiendrait que 52 % des sorties de ce modèle.
- Budget : 5,111 Go comptés. Limite relevée de 5 à 5,1 Go avec accord, pour l'Aletsch, puis de 12,5 Mo avec accord, pour les 40 blocs du haut (19,8 Mo pris). Une lecture mal conçue a gaspillé 60 Mo.
- Commandes, dans l'ordre : `python -m alpdet.flow.friction`, `alpdet.flow.history`, `alpdet.flow.emerge`, `alpdet.flow.searchmap`.
