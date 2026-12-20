# Suivi de la glace du Gorner : méthode et résultats

Objectif : mesurer la vitesse de surface du glacier. C'est la donnée qui sert à régler un modèle d'écoulement, comme l'ont fait Jouvet et Funk sur l'Aletsch.

## Données

| | 2017 | 2020 | 2023 |
|---|---|---|---|
| Date de vol retenue | 5 septembre | 15 août | 7 septembre |

- Dates lues dans la couche « bandes d'images » de swisstopo. Ce sont les longs vols à 25 cm, qui correspondent à l'orthophoto nationale.
- Doute restant : en 2020, une courte bande date du 4 septembre. Si c'était elle, les vitesses changeraient d'environ 2 %.
- Langue (N 1091) : nos carreaux complets, réduits à 50 cm.
- Reste du tronc : mêmes images servies à 50 cm par le service de cartes (`alpdet/wms.py`), 1,4 Mo par km² au lieu de 47 environ. Écart de position mesuré avec nos carreaux : 1 cm au plus.

## Méthode (`alpdet/icetrack.py`)

1. Tous les 20 m, on découpe un motif de 80 m dans l'image ancienne, après avoir retiré l'éclairage.
2. On le cherche dans l'image récente, jusqu'à 35 m/an (langue) ou 50 m/an (tronc) de distance.
3. Un vecteur n'est gardé que s'il passe tous les filtres :
   - pic de corrélation net ;
   - aller-retour à moins de 2 m ;
   - accord avec les voisins ;
   - pas un petit groupe isolé.
4. Une deuxième passe reprend les points rejetés, en cherchant près du déplacement des voisins.
5. On retire le décalage médian du rocher fixe.

## Contrôles (sur la langue)

| Contrôle | Résultat |
|---|---|
| Rocher fixe, mouvement résiduel médian | 0,13 m en 3 ans |
| Déplacement artificiel de 43 m | retrouvé à 0,07 m près (médiane) |
| 2017→2020→2023 contre 2017→2023 direct | écart médian 0,72 m sur 70 m, 442 points |
| Image brouillée : faux vecteurs gardés | 0 sur 824 |
| Gros bloc blanc suivi à l'œil sur le talus | 12 m puis 25 m vers le sud, comme le suivi |

## Résultats sur la langue (3,5 derniers km)

- **Vitesse médiane : 12,9 m/an (2017–2020), puis 12,4 m/an (2020–2023).** Points différents selon la période.
- Elle passe d'environ 5 m/an près du front à 16–17 m/an, 2,5 à 3 km plus haut.
- **La glace ralentit** : aux mêmes 1 107 endroits, −0,8 m/an (−6 %), et 95 % des points sont en baisse. Avec le doute sur la date de 2020, la baisse serait plutôt de 3 %.
- **Le front recule** : le bord continu de la glace nue recule d'environ 60 m, puis 270 m. Une partie du deuxième saut est un morceau qui s'est détaché. La glace couverte de débris n'est pas vue.
- **Un versant glisse** : au nord du front, un talus avance vers le glacier d'environ 5 m/an, puis 9 m/an. Ce n'est pas du rocher fixe. Des objets pourraient y être enfouis ou déplacés.

## Limites

- La glace fond et s'abaisse. Si l'orthophoto a été redressée avec un modèle de terrain pas à jour, cela crée un faux déplacement. **Non mesuré.**
- 40 à 50 % des points de glace n'ont pas de vecteur fiable : bords, lacs, zones trop lisses.
- Seule la surface est mesurée. La vitesse en profondeur vient d'un modèle.
