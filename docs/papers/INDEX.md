# Articles : modèle d'écoulement des glaciers et réapparition de corps ou d'objets

Les PDF ne sont pas dans ce dépôt : ils appartiennent à leurs auteurs et éditeurs. Chercher le titre ou le doi. Les noms de fichiers ci-dessous sont ceux de notre copie de travail. Titre et auteurs de chacun vérifiés sur la première page. Les faits cités viennent du texte des articles.

## Par où commencer (ordre conseillé)

1. **`2014_Jouvet_aletsch-1926-mountaineers-trajectory.pdf`** (7 p.) : exactement notre question. À lire en premier.
2. **`2020_Curti_ice-cold-cases-AAFS-abstract.pdf`** (1 p.) : huit cas réels, côté médecine légale.
3. **`2019_Compagno_gauli-airplane-reappearance.pdf`** (8 p.) : la même méthode en sens direct, pour prédire.
4. **`2020_Jouvet_gauli-ice-age-radionuclides.pdf`** (19 p.) : pourquoi la prédiction de 2019 a dû être révisée.
5. **`2022_Jouvet_deep-learning-ice-flow-IGM.pdf`** (14 p.) : l'outil à utiliser.
6. Les autres selon l'envie.

---

## A. Corps et objets rendus par les glaciers

### Jouvet et al. 2011 · le modèle de l'Aletsch utilisé par l'article de 2014
*Modelling the retreat of Grosser Aletschgletscher, Switzerland, in a changing climate.* Journal of Glaciology 57(206), 1033–1045. Fichier : `2011_Jouvet_aletsch-retreat-model.pdf`
- Donne les réglages de la glace (A = 100, glissement c = 23 300, seulement où le lit est sous 2400 m) et les deux vitesses mesurées qui nous servent à régler : 199 et 114 m/an (tableau 2, balises d'environ 1950 à 1980).

### Jouvet et Funk 2014 · Aletsch, trois frères disparus en 1926
*Modelling the trajectory of the corpses of mountaineers who disappeared in 1926 on Aletschgletscher, Switzerland.* Journal of Glaciology 60(220), 255–261. doi 10.3189/2014JoG13J156
- Trois frères disparus en mars 1926, retrouvés le 27 juin 2012 sur la langue, à 2 430 m. Le modèle remonte le temps depuis le point de découverte.
- **Trajet calculé : 10,5 km en 86 ans, soit 122 m/an en moyenne.** Profondeur maximale de 250 m vers 1980, puis remontée.
- Zone de disparition estimée : un rectangle de 1 600 m sur 300 m, soit **0,6 % de la surface du glacier**.
- Un mauvais calage des paramètres de glace change carrément le bassin d'origine.
- **La conclusion propose notre projet** : faire le calcul en sens direct pour prédire où et quand d'autres disparus réapparaîtront. Les auteurs le disent d'intérêt immédiat pour la police.

### Curti et al. 2020 · Huit cas en Vallée d'Aoste
*Ice Cold Cases: When Glaciers Give Back Corpses.* Résumé de conférence, American Academy of Forensic Sciences, E18.
- Huit personnes rendues par des glaciers entre 1974 et 2018 ; six identifiées.
- **Dans tous les cas, des effets personnels accompagnaient les restes** : vêtements, équipement technique, médicaments. C'est un argument fort pour chercher le matériel coloré.
- Écart moyen entre disparition et découverte : **20 ans**. Altitude moyenne : 3 400 m à la disparition, 2 675 m à la découverte.
- Découvertes faites pendant les périodes les plus chaudes.

### Compagno et al. 2019 · L'avion Dakota du Gauligletscher
*Modeling the Re-appearance of a Crashed Airplane on Gauligletscher, Switzerland.* Frontiers in Earth Science 7:170. doi 10.3389/feart.2019.00170
- Avion posé en catastrophe en 1946, puis enfoui. Modèle de Stokes et bilan de masse, trajectoire calculée vers l'avant.
- Prédiction : le fuselage ressort **entre 2027 et 2035**, 1 km en amont des pièces trouvées entre 2012 et 2018.
- **Piège à retenir :** ces pièces avaient sans doute été déplacées par des humains en 1947. Le point de départ supposé était donc faux.

### Jouvet et al. 2020 · L'âge de la glace du Gauligletscher
*Mapping the age of ice of Gauligletscher combining surface radionuclide contamination and ice flow modeling.* The Cryosphere 14, 4233–4251. doi 10.5194/tc-14-4233-2020
- Les retombées des essais nucléaires (pics de 1960 et 1963) datent la glace en surface et servent à recaler le modèle.
- **Révise nettement la prédiction de 2019** : l'avion devrait sortir bientôt, près des pièces déjà trouvées.
- Leçon : des vitesses de surface seules ne suffisent pas à bien caler un modèle.

## B. Modèles d'écoulement

### Jouvet et al. 2022 · IGM
*Deep learning speeds up ice flow modelling by several orders of magnitude.* Journal of Glaciology 68(270), 651–664.
- Un réseau de neurones remplace la partie la plus lourde du calcul : jusqu'à 1 000 fois plus rapide qu'un modèle de Stokes sur processeur, avec plus de 90 % de fidélité.
- Code Python ouvert. C'est le candidat naturel pour lancer des milliers de trajectoires.

### Wirbel, Jarosch et Nicholson 2018 · Transport de débris dans la glace
*Modelling debris transport within glaciers by advection in a full-Stokes ice flow model.* The Cryosphere 12, 189–204. doi 10.5194/tc-12-189-2018
- Comment des débris enfouis se déplacent, se déforment et ressortent. Utile pour comprendre la **dispersion** des restes.

## C. Le Gorner

### Sugiyama et al. 2007
*Reversal of ice motion during the outburst of a glacier-dammed lake on Gornergletscher, Switzerland.* Journal of Glaciology 53(181).
- **Vitesse mesurée à un point GPS : 0,063 m par jour** (24 juin – 1er juillet 2004). Ramenée à l'année, cela ferait environ 23 m/an ; c'est mon extrapolation d'une semaine d'été, pas une mesure annuelle.
- Épaisseur maximale entre le lac et le front : environ 450 m à l'époque.

### Eisen et al. 2009
*Deducing the thermal structure in the tongue of Gornergletscher, Switzerland, from radar surveys and borehole measurements.* Annals of Glaciology 50(51).
- La branche du Grenzgletscher contient une épaisse couche de **glace froide** venue de très haut, jusqu'à 100–200 m de profondeur.
- Un modèle à température uniforme, comme celui de l'Aletsch, est donc moins adapté ici.

### Riesen, Sugiyama et Funk 2010
*The influence of the presence and drainage of an ice-marginal lake on the flow of Gornergletscher, Switzerland.* Journal of Glaciology 56(196), 278–286.
- Modèle 3D local, calé sur des mesures de 2004 et 2006. Donne des paramètres de glace utilisables au Gorner.

### Grab et al. 2021 · Épaisseur de tous les glaciers suisses
*Ice thickness distribution of all Swiss glaciers based on extended ground-penetrating radar data and glaciological modeling.* Journal of Glaciology 67(266), 1074–1092. doi 10.1017/jog.2021.55
- Radar héliporté et modèles. Les données sont publiques (SwissGlacierThickness-R2020) : c'est le **lit rocheux** qu'il nous faut.

## D. Mesurer la vitesse depuis des images

### Dobler et al. 2026 · Vernagtferner
*Understanding slow glacier flow under climate change: A case study on Vernagtferner, Austria.* The Cryosphere 20, 2531–2555. doi 10.5194/tc-20-2531-2026
- **Avertissement pour nous :** quand la glace est lente et fond beaucoup, le suivi automatique devient difficile. Les auteurs ont donc suivi les repères à la main sur des images de drone et d'avion.

### Heid et Kääb 2012
*Repeat optical satellite images reveal widespread and long term decrease in land-terminating glacier speeds.* The Cryosphere 6, 467–478. doi 10.5194/tc-6-467-2012
- Corrélation d'images satellite. Les glaciers qui perdent de la masse ralentissent : une vitesse mesurée aujourd'hui sous-estime celle d'il y a 50 ans.

## E. Détection de personnes

### Pyrrö, Naseri et Jung 2021
*Rethinking Drone-Based Search and Rescue with Aerial Person Detection.* arXiv 2111.09406
- Détecteur de personnes sur images de drone (jeu de données HERIDAL), pensé pour les secours.

- **Renaud 1952**, *Observations on the surface movement and ablation of the Gorner Glacier*, Journal of Glaciology 2(11). `1952_Renaud_gorner-movement-ablation.pdf`. Fonte et vitesses mesurées sur le Gorner de 1948 à 1950 : la source de `gorner_bilan.py` et `renaud1950.py`.

---

## Pas obtenu

- **Article de 2026 sur les restes humains rendus par les glaciers**, Archaeological and Anthropological Sciences, doi 10.1007/s12520-026-02435-3. Le site de Springer bloque le téléchargement automatique. À ouvrir dans un navigateur : https://link.springer.com/article/10.1007/s12520-026-02435-3
- **Pilloud et al. 2016**, *The taphonomy of human remains in a glacial environment*, Forensic Science International 261. Cité par Curti et al. ; téléchargement non tenté.
- **Ambach et al. 1992**, aspects médico-légaux de corps rendus par des glaciers. Cité par Jouvet et Funk ; téléchargement non tenté.
