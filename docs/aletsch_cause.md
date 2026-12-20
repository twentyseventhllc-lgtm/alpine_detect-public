# Pourquoi notre modèle ratait le point de l'Aletsch (20 décembre 2026)

**Cause : l'écoulement ne respectait pas le budget de neige.** Notre modèle calcule la vitesse sur une forme de glacier figée ; rien ne l'obligeait à faire passer exactement la glace que la neige apporte. Le code de suivi, lui, le supposait. Le modèle de Jouvet et Funk n'a pas ce défaut : leur surface évolue avec la glace.

Une fois la conservation imposée (`alpdet/flow/masse.py`), sans aucune vitesse mesurée ni aucun trajet, l'écart depuis le lieu exact passe de **3,4 km à 528 m**.

Figure : `outputs/aletsch/aletsch_1926_2012_v2.png` (l'ancienne est gardée).

## Comment on l'a trouvée

1. **Où ça diverge.** Notre trajet suit la même ligne que l'article jusque vers 1970, puis part vers le flanc sud dans l'Aletschfirn. Repartir de la position de l'article en 1950, 1960, 1970, 1980 ou 1990 finit quand même à 2,5 km ou plus.
2. **Dans quel sens.** Dans l'Aletschfirn, notre glace coule 7 à 9° trop à gauche de l'article entre 1950 et 1975. Le satellite, lui, est à 5° au plus de l'article sur la même portion (écart médian d'environ 2°).
3. **Pourquoi.** À la tête de l'Aletschfirn (E < 2640000, 5,5 km²), la neige apporte environ 10 millions de m³ de glace par an ; notre modèle en faisait sortir 75 à 82, **six à huit fois trop**. À cet endroit, une chute de glace : 400 à 630 m/an dans le modèle, 70 à 105 au satellite.

## Contrôles

| | Avant | Après |
|---|---|---|
| Direction contre satellite, Aletschfirn (biais médian) | +5,7° | -1,6° |
| Écart, réglage retenu | 3,4 km | 0,53 km |
| Écart, 10 réglages de la glace | 3,4 à 4,0 km | 0,52 à 1,54 km |
| 200 tirages d'erreur mesurée : écart médian | 4,5 km | 0,69 km |
| idem, à moins de 1,5 km | 3 % | 96 % |
| Profondeur en 1926 (article : 26 m) | sorti en 1943 | 53 m |
| Longueur (article : 10,5 km) | 7,2 km | 10,5 km |

- Le satellite a été regardé avant le trajet. La correction n'a pas été réglée sur l'article.
- Directions corrigées mais vitesses d'origine : 810 m. C'est donc surtout la direction qui comptait.
- Correction en amont seulement (> 2900 m) : 2,3 km. En aval seulement : 2,9 km. Il faut les deux.
- Erreur ajoutée **après** la conservation, qui la casse de nouveau : médiane 4,5 km, 14 % à moins de 1,5 km. C'est bien la conservation qui tient le trajet.

## Ce qui reste faux

- **La langue corrigée va trop vite** : 2,2 fois le satellite vers 2012, 251 m/an contre 199 mesurés au point haut vers 1981. Les positions de 1960 à 2000 sont 1,0 à 1,4 km en avance sur l'article ; l'accord final profite donc en partie d'erreurs qui se compensent le long du trajet. Avec la langue ralentie (× 0,7 et × 0,5 après 1985) : 1,2 et 1,8 km.
- Profondeur maximale : 126 m, contre 250 dans l'article. Lit différent et vitesses fausses, part de chacun non mesurée.
- Jungfraufirn : direction pire qu'avant contre le satellite (+4,7° puis +15,3°). Le trajet n'y passe pas.
- Le point de l'article est un résultat de modèle. Nous avons retrouvé leur calcul, pas le vrai lieu.

**Suite, surface mobile comme dans l'article (`docs/surface_mobile.md`) : 1,56 km, dont 26 m seulement en travers, avec des vitesses réalistes. Les 528 m ci-dessus étaient donc en partie de la chance.**

## Et le Gorner ?

**La même correction y échoue, et la carte n'a pas été changée.** Contrôle fixé avant de refaire la carte :

| Contre les mesures | Modèle d'origine | Corrigé | Corrigé + réglage d'altitude |
|---|---|---|---|
| Vitesse de la langue 2017-2020 | × 0,9 à 1,1 | × 4,1 à 4,2 | × 1,1 |
| Direction, 15 balises 2003-2004 | 3 à 4° | 16 à 18° | 68 à 74° |
| Vitesse, 15 balises | 4,0 à 6,7 m/an | 42 à 49 | 21 à 29 |

- Raison probable : neige et fonte viennent du Findel voisin et ne s'accordent pas avec l'amincissement mesuré du Gorner (0,3 à 1,1 m de glace par an d'écart selon le scénario et la date, avant 2050).
- La carte `carte_recherche_2025-2030_v2.png` reste la meilleure disponible, mais « la zone tient » ne vaut que pour des erreurs au hasard. **L'effet de ce défaut-ci sur la carte n'est pas mesuré.** La version corrigée, rejetée, plaçait les sorties environ 200 m plus bas en altitude, avec 55 % de sa zone à 80 % en commun : le risque est réel.
- Il faut : bilans propres au Gorner, ou une surface qui évolue avec la glace comme dans l'article.

## Commandes

`python -m alpdet.flow.masse` (cas exact : erreur 2,07 puis 1,28 m/an), `alpdet.flow.aletsch_masse` (satellite), `scripts/aletsch/essais_masse.py`, `tirages_masse.py`, `flux_branches.py`, `ou_ca_diverge.py`, `alpdet.flow.aletsch_carte2`, `alpdet.flow.gorner_masse controle`, `scripts/gorner/masse_beta.py`.
