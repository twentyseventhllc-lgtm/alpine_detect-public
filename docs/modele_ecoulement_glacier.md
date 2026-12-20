# Comment un glacier transporte et rend ce qu'il a avalé

Note de lecture pour l'étape suivante du projet : prédire **où et quand** un glacier rend du matériel ou les restes d'une personne disparue, à partir du lieu et de la date de disparition.

La liste commentée des articles lus est dans `docs/papers/INDEX.md` (PDF non fournis).

Sur les chiffres :
- Les ordres de grandeur ci-dessous sont des valeurs de manuel de glaciologie.
- Les exemples de calcul sont des illustrations, pas des mesures sur le Gorner.
- Les faits attribués à un article ont été lus dans le PDF correspondant.
- Sur le Gorner, presque tout reste « à mesurer ».

**L'exemple à garder en tête (Jouvet et Funk 2014) :** trois frères disparus en mars 1926 en haut de l'Aletsch, retrouvés en juin 2012 sur la langue.
- Trajet calculé : 10,5 km en 86 ans, soit 122 m/an en moyenne.
- Ils sont descendus jusqu'à 250 m sous la surface vers 1980, puis remontés.
- En remontant le temps, le modèle réduit la zone de disparition à 0,6 % du glacier.
- Les auteurs proposent de faire l'inverse : prédire où et quand d'autres disparus ressortiront. C'est notre projet.

---

## 1. L'idée en une image

```
   zone d'accumulation                 ligne d'équilibre (ELA)         zone d'ablation          front
   (la neige s'ajoute)                 bilan = 0                       (la glace fond)
 ─────────────────────────────────────────┬──────────────────────────────────────────────┐
  ↓ ↓ ↓  la glace « s'enfonce »            │      ↑ ↑ ↑  la glace « remonte »              │
  X1 ───────╮                              │                                    ╭──► X1 ressort ici (loin, près du front)
             ╰──────────── trajectoire profonde ───────────────────────────────╯         │
       X2 ───────╮                         │                  ╭──► X2 ressort ici        │
                  ╰──── trajectoire peu profonde ─────────────╯                          │
                                      X3 (perdu sous l'ELA) ─► reste en surface, ressort vite
 ──────────────────────────── lit rocheux ──────────────────────────────────────────────┘
```

Un glacier est un **tapis roulant de glace** qui va du haut, où la neige s'accumule, vers le bas, où la glace fond.

- **Un objet perdu dans la zone d'accumulation** est enfoui par la neige des années suivantes. Il descend dans la glace en suivant une trajectoire courbe, puis remonte vers la surface dans la zone d'ablation, où la fonte enlève la glace au-dessus de lui.
- **Plus il est perdu haut** (loin en amont de la ligne d'équilibre), **plus il s'enfonce profondément, plus il ressort bas** (près du front) et **plus le voyage est long** : souvent des décennies, parfois des siècles sur un grand glacier.
- **Perdu juste au-dessus de la ligne d'équilibre**, il ressort juste en dessous, assez vite.
- **Perdu dans la zone d'ablation** (sous la ligne d'équilibre), il ne s'enfonce presque pas. Il dérive avec la surface et réapparaît en quelques années, un peu plus bas que le lieu de perte.
- **Tombé au fond d'une crevasse, jusqu'au lit,** il suit une autre physique : glissement basal, écrasement, eau sous le glacier. Le modèle « tapis roulant » marche mal dans ce cas.

C'est ce qui explique les découvertes de l'été en Valais : les années très chaudes font fondre beaucoup de glace, donc l'émergence s'accélère, et des restes perdus il y a 30 à 80 ans apparaissent sur la langue.

---

## 2. La physique, pas à pas

### 2.1 Bilan de masse et ligne d'équilibre

- **Bilan de masse local ḃ** (en m d'équivalent eau par an) : ce que la neige ajoute moins ce que la fonte enlève, en un point.
  - ḃ > 0 dans la zone d'accumulation, ḃ < 0 dans la zone d'ablation.
- **Ligne d'équilibre (ELA)** : l'altitude où ḃ = 0. Dans les Alpes valaisannes, elle se situe en gros vers 3 000 m ou au-dessus ces dernières années. Elle varie beaucoup d'une année à l'autre. À vérifier avec les données GLAMOS du glacier étudié.
- **Bilan cumulé négatif** : le glacier s'amincit et recule. C'est le cas de presque tous les glaciers suisses depuis des décennies.

### 2.2 Continuité : pourquoi la glace monte ou descend

La variation d'épaisseur H en un point est :

```
∂H/∂t = ḃ − ∇·(H ū)
```

- **ū** : vitesse moyenne sur l'épaisseur.
- **∇·(H ū)** : divergence du flux de glace, c'est-à-dire la quantité de glace qui sort moins celle qui entre.

**Si le glacier est à l'équilibre** (∂H/∂t = 0) :
- dans la zone d'accumulation, la neige ajoutée chaque année est évacuée vers le bas par le flux. Les couches s'enfoncent : c'est la **vitesse de submergence** ;
- dans la zone d'ablation, le flux apporte de la glace qui remonte vers la surface pour remplacer celle qui fond : c'est la **vitesse d'émergence**, égale à la fonte.

**Si le glacier est en recul** (aujourd'hui), la fonte dépasse l'émergence. La surface baisse en plus, et elle « descend » vers les objets enfouis. Ils ressortent **plus tôt** et souvent **plus haut** que le calcul à l'équilibre ne le dit.

### 2.3 Règle simple pour l'endroit où un objet ressort (à l'équilibre, le long d'une ligne d'écoulement)

Un objet déposé à la surface au point x₀ (zone d'accumulation) **ressort au point x₁ où toute la glace déposée au-dessus de lui a fondu**. Avec w(x) la largeur du glacier :

```
accumulation entre x₀ et l'ELA            fonte entre l'ELA et x₁
∫[x₀ → ELA] ḃ(x) · w(x) dx        =        − ∫[ELA → x₁] ḃ(x) · w(x) dx
```

**Ce qu'il faut retenir :**
- La glace déposée **en amont** de x₀ passe **sous** l'objet, et ressort **plus bas** que lui.
- La glace déposée **entre x₀ et l'ELA** passe **au-dessus** de l'objet. L'objet réapparaît quand cette couche a entièrement fondu.

C'est un « miroir » autour de la ligne d'équilibre, pondéré par la largeur et par l'intensité de l'accumulation et de la fonte. Cette règle est approximative, mais elle donne en une ligne de calcul la **zone de la langue où chercher**.

### 2.4 Comment la glace coule : la loi de Glen

La glace est un fluide très visqueux et non linéaire. Sa loi de comportement (loi de Glen) s'écrit :

```
taux de déformation  ε̇ = A · τⁿ
```

- **n ≈ 3**.
- **A** est le facteur de fluidité. Il dépend surtout de la température. Pour de la glace tempérée, à 0 °C, comme dans la plupart des glaciers alpins, la valeur de manuel est A ≈ 2,4 × 10⁻²⁴ Pa⁻³ s⁻¹ (Cuffey et Paterson, 2010).
- **τ** est la contrainte de cisaillement. Au fond du glacier, elle vaut τ_b ≈ ρ g H sin α, avec ρ ≈ 910 kg/m³, H l'épaisseur et α la pente de la surface.

**Attention au Gorner :** il n'est pas entièrement tempéré. La branche du Grenzgletscher contient une épaisse couche de glace froide venue de très haut (Eisen et al. 2009). La glace froide est plus raide, donc A y est plus petit.

**L'approximation de la couche mince** (SIA, *Shallow Ice Approximation*) donne la vitesse en surface :

```
u_surface = u_glissement + 2A/(n+1) · (ρ g sin α)ⁿ · Hⁿ⁺¹
```

La vitesse varie donc comme **H⁴** et comme **(sin α)³**. Exemples avec A, n et ρ ci-dessus, sans glissement :

| Épaisseur H | Pente α | τ_b | Vitesse en surface (déformation seule) |
|---|---|---|---|
| 100 m | 5° | 78 kPa | ≈ 1,8 m/an |
| 200 m | 5° | 156 kPa | ≈ 28 m/an |
| 200 m | 10° | 310 kPa | ≈ 226 m/an |
| 400 m | 5° | 311 kPa | ≈ 457 m/an |

Ce sont des illustrations de la sensibilité, pas des prédictions. Dans un vrai glacier, l'épaisseur et la pente se compensent : là où la glace est épaisse, la pente est en général faible.

**Conséquences pour la recherche :**
- **La vitesse varie fortement en travers et en profondeur.**
  - Elle est maximale au centre et en surface.
  - Elle est faible près des bords, où les parois freinent la glace, et près du lit.
  - Un objet perdu près d'un bord voyage beaucoup plus lentement qu'un objet perdu au centre.
  - En profondeur, avec la loi de Glen et sans glissement, la vitesse moyenne sur l'épaisseur vaut (n+1)/(n+2) = 0,8 fois la vitesse de surface.
- **Le glissement sur le lit** dépend de l'eau sous le glacier. Il varie selon la saison, avec un pic au début de l'été. Il peut représenter une part importante du mouvement.
- **Une langue qui s'amincit ralentit très vite**, puisque la vitesse varie comme H⁴. Les fronts en recul deviennent souvent presque immobiles. Les objets s'y concentrent, puis restent sur la glace morte ou dans la moraine jusqu'à la fonte complète.

### 2.5 Temps de voyage

Le long d'une ligne d'écoulement, le temps de voyage s'écrit :

```
t = ∫ dx / u(x)
```

avec u la vitesse de la particule à sa profondeur, et non la vitesse de surface.

- Une partie de la trajectoire peut se faire dans de la glace lente : près du lit, ou sur la langue morte. **Le temps total est dominé par les tronçons lents.**
- C'est pour cela qu'il faut **un champ de vitesse mesuré**, et pas une vitesse moyenne.

---

## 3. Le front du glacier (si « modèle du front » était ta question)

Le front est la position où la glace s'arrête. Sa position est le **résultat** du bilan de masse et de l'écoulement.

- Avec un bilan cumulé négatif, la langue s'amincit d'abord. Puis elle se détache en glace morte, et le front recule par à-coups.
- Les modèles d'écoulement (§4) recalculent la surface chaque année. Ils prédisent donc aussi le recul du front, en partant de scénarios climatiques.
- **Pour la recherche d'objets**, la conséquence pratique est que les objets qui arrivent au front ne sont pas « livrés » proprement :
  - ils peuvent rester sur la glace morte couverte de débris ;
  - tomber dans le torrent ou le lac proglaciaire ;
  - ou être enfouis dans la moraine.
- **La zone la plus propice à la détection sur image** est donc la **zone d'ablation de glace propre**, en amont du front, plutôt que le front lui-même.

---

## 4. Les familles de modèles, de la plus simple à la plus complète

| Niveau | Méthode | Données nécessaires | Ce que ça donne |
|---|---|---|---|
| 0 | **Règle du miroir** (§2.3) | profil de bilan de masse, largeur | zone approximative de réapparition |
| 1 | **Ligne d'écoulement + vitesses mesurées** | vitesses de surface (images), épaisseur | lieu et date approximatifs, en 1D |
| 2 | **Modèle 2D en couche mince (SIA)** | modèle numérique de terrain (MNT) de surface, lit rocheux, bilan de masse | champ de vitesse et évolution, rapide |
| 3 | **Modèle d'ordre supérieur ou émulé par apprentissage** (IGM) | idem, plus calibration sur les vitesses observées | vitesses 3D réalistes ; IGM fournit aussi le suivi de particules |
| 4 | **Full-Stokes** (Elmer/Ice) | idem | le plus juste, mais lourd en calcul |

**Le suivi de particules (lagrangien)** est la brique clé, quel que soit le niveau :
1. On place une particule virtuelle au lieu et à la date de disparition.
2. On l'avance pas à pas dans le champ de vitesse 3D, tout en recalculant la surface année par année avec le bilan de masse observé, puis projeté.
3. La particule « émerge » quand la surface descend jusqu'à elle.
4. On en lance des milliers, en faisant varier :
   - le lieu exact (une zone, pas un point) ;
   - la profondeur initiale (en surface ou au fond d'une crevasse) ;
   - les paramètres incertains : glissement, lit rocheux.

On obtient alors une **carte de probabilité d'émergence**, année par année.

**Les principales incertitudes :**
- **Le lit rocheux.** L'épaisseur n'est mesurée qu'en certains points (radar). Le reste est interpolé, par exemple dans le jeu de données d'épaisseur de tous les glaciers suisses.
- **Le glissement basal**, qui varie dans l'espace et selon la saison.
- **L'historique du bilan de masse** depuis la disparition : il faut les données passées, année par année.
- **Le point de départ réel** : surface, crevasse, ou une avalanche qui a déplacé le corps.
- **Les objets qui ne sont pas des particules passives** : les eaux de fonte (moulins, chenaux sous le glacier) les déplacent, la déformation les fragmente. Les restes humains sont souvent dispersés le long de la ligne d'écoulement.

**La validation sur des cas connus** est indispensable :
- **Les trois frères de l'Aletsch (1926 → 2012).** Le meilleur test trouvé : les deux dates et le lieu de la découverte sont connus et publiés. Le lieu de la mort ne l'est pas (le point de 1926 est calculé par leur modèle). Refait dans `docs/aletsch_1926.md`.
- **L'avion Dakota du Gauligletscher (1946).** Utile surtout comme leçon de prudence :
  - en 2019, le modèle prévoyait la sortie du fuselage entre 2027 et 2035, 1 km en amont des pièces déjà trouvées ;
  - en 2020, après calage sur la radioactivité de la glace, la prévision a été nettement révisée : sortie proche, près de ces pièces ;
  - les pièces trouvées avaient sans doute été déplacées par des humains en 1947.
- Les découvertes récentes en Valais (Théodule, Stockji, Aletsch), rapportées par la presse : à vérifier, puis à utiliser comme tests « disparition connue → émergence observée ».

---

## 5. Données suisses gratuites utiles

Toutes à vérifier au moment de l'utilisation (licences, couverture du Gorner).

- **swissALTI3D** (swisstopo) : modèle numérique de terrain (MNT) de surface récent.
- **Historique des MNT et des orthophotos.** Les anciennes campagnes SWISSIMAGE et les orthophotos historiques (« Voyage dans le temps ») permettent de mesurer l'amincissement et les vitesses passées.
- **GLAMOS** (Glacier Monitoring Switzerland) :
  - bilans de masse, longueurs et vitesses de glaciers suivis ;
  - vérifier ce qui existe pour le Gornergletscher et pour son voisin le Findelgletscher.
- **Épaisseurs des glaciers suisses** (radar et modèle) : publiées avec l'article de Grab et al. 2021, si présent dans `docs/papers/`.
- **Produits de vitesse par satellite** (ITS_LIVE, vitesses de Millan et al.). La résolution est grossière pour une langue alpine, mais ils donnent l'ordre de grandeur.
- **Nos propres images SWISSIMAGE 2017 / 2020 / 2023** à 10 cm : la meilleure source pour mesurer le **mouvement de surface** de la langue (§6).

---

## 6. Plan concret pour notre projet

1. **Mesurer la vitesse de surface du Gorner** entre 2017, 2020 et 2023.
   - Le code de corrélation de phase par blocs existe déjà (`alpdet/coreg.py`). Il faut :
     - une fenêtre de recherche beaucoup plus large (le recalage actuel s'arrête à 5 m. Un point GPS du Gorner avançait de 0,063 m par jour début été 2004, ce qui ferait de l'ordre de 70 m en trois ans ; probablement moins aujourd'hui, la langue ayant aminci) ;
     - des blocs plus grands ;
     - un masque « glace » contre un masque « rocher stable ». Le rocher stable sert de référence : son déplacement doit être nul.
   - Risque connu : sur une glace lente qui fond beaucoup, le suivi automatique devient difficile (Dobler et al. 2026). Prévoir un suivi de gros blocs rocheux, à la main ou par agents IA.
   - Résultat attendu : une carte des vitesses en m/an et la zone morte du front.
   - Il manque les carreaux 2017 et 2020 de la langue (N 1089–1090) : environ 0,75 Go, estimation. Il reste 0,50 Go sur le budget de 5 Go, articles compris.
2. **Appliquer la règle du miroir (§2.3) au Gorner.**
   - Bilan de masse : GLAMOS ou un profil d'altitude standard. Largeur : prise sur la carte.
   - Pour un point de disparition donné (Mont Rose, col du Lys, Grenzgletscher...), on obtient une première **bande de recherche** sur la langue.
3. **Passer à IGM** (code Python ouvert, rapide sur GPU, avec suivi de particules) avec :
   - la surface swissALTI3D ;
   - le lit rocheux issu du jeu de données suisse ;
   - le bilan de masse année par année ;
   - une calibration sur nos vitesses mesurées.
4. **Valider sur un cas connu** : les trois frères de l'Aletsch d'abord, puis une découverte valaisanne documentée.
5. **Croiser avec la détection** : faire tourner le détecteur couleur et le classifieur « vivant » **seulement dans les bandes d'émergence prédites**. Moins de surface, donc beaucoup moins de faux positifs. Mettre les candidats « vus une seule année » en tête de liste.
6. **Pour les cas réels** (liste des personnes disparues de la police cantonale du Valais) :
   - on n'utilise que le lieu et la date de disparition ;
   - on produit une carte par cas : « où regarder, quelles années » ;
   - aucune donnée personnelle ne sort du projet.

---

## 7. Questions à méditer

- **Grande zone ou point précis ?** Faut-il chercher partout sur la langue avec un bon détecteur, ou seulement là où le modèle dit, avec un détecteur plus sensible ? La réponse dépend de l'incertitude du modèle. Pour l'Aletsch, elle était de 1 600 m sur 300 m, en sens inverse.
- **Un corps au fond d'une crevasse** suit-il la glace, ou le lit ? Les deux cas donnent des trajectoires très différentes. Il faut lire ce que disent les articles de glaciologie médico-légale.
- **Le recul rapide** (étés 2022 et 2023) a-t-il fait émerger en peu d'années ce que l'équilibre aurait étalé sur des décennies ? Si oui, les campagnes 2020 et 2023, puis 2026, sont précieuses.
- **À 25 cm de résolution réelle**, on voit du matériel coloré de plus de 0,75 m (mesuré par injection), mais pas des restes ternes. Faut-il compléter par des drones sur les bandes prédites ? Les articles sur la détection de personnes par drone (HERIDAL, SARD) traitent ce cas.
- **Que chercher en premier ?** Dans les huit cas de la Vallée d'Aoste (Curti et al. 2020), les restes étaient toujours accompagnés d'effets personnels : vêtements, équipement. Cela plaide pour chercher le **matériel coloré**, que notre détecteur voit, plutôt que les restes eux-mêmes.
- **Quel délai viser ?** Dans ces huit cas, l'écart moyen était de 20 ans, contre 86 ans à l'Aletsch. Faut-il commencer par les disparitions de 1980 à 2005 ?

---

## 8. Que lire, dans quel ordre

La liste commentée est dans `docs/papers/INDEX.md`. Pour un vol court : Jouvet et Funk 2014 (7 pages), puis Curti 2020 (1 page), puis Compagno 2019 (8 pages).
