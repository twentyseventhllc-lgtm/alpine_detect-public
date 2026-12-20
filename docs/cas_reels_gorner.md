# Vraies découvertes sur le Gorner : recherche et passage dans le modèle (20 décembre 2026)

## En bref

- **Aucune découverte publiée sur le Gorner ne donne à la fois le lieu de perte et le lieu de découverte.** Le modèle n'est donc toujours pas testé sur un cas réel.
- Une découverte de juillet 2009 est bien sur le Gorner. Il lui manque de quoi faire un test.
- **Défaut trouvé dans notre première fouille des photos, corrigé depuis.** Elle visait l'endroit où les objets sortent et ne couvrait que 43 à 73 % (selon le scénario) des objets déjà sortis en septembre 2023 : les autres ont continué à descendre, posés sur la glace. Avec 40 blocs de plus sur la langue, on passe à 85 à 95 %. Rien trouvé : `docs/recherche_zone_gorner.md`.

## La découverte de juillet 2009

- Trouvé : une moufle, un appareil photo « de 40 ans », un os.
- Lieu : « 2500 m », sans autre précision. Date et lieu de perte inconnus.
- Réserve : l'os est « assez ancien » et n'appartient peut-être pas à la même personne (police).
- Source : swissinfo, 4 août 2009, lu en entier. Le même article dit que des squelettes entiers ont déjà été trouvés « près du Cervin ou sur le Gorner », sans date ni lieu.

## Écartés

- Théodule (1986 → 2023), Stockji (1990 → 2022), Cervin (1970 → 2014), Obergabelhorn (1994 → 2025), Trift de Saas (1992 → 2026), Chessjen (1971 → 2022), Lys (1973 → 1999) : dates connues aux deux bouts, mais hors de notre modèle, et coordonnées non publiées dans les articles lus.

## Ce que dit le modèle : juillet 2009, vers 2500 m

Retour en arrière depuis toute la glace entre 2450 et 2550 m (`cas_2009_retour.csv`). Avant 1982, le glacier est figé à son état de 1982 : extrapolation.

- Sur 76 % de cette surface, la glace qui affleurait en 2009 était à plus de 30 m de profondeur en 1969, dans les quatre scénarios. Un objet qui vient d'y fondre a donc été perdu bien avant 1969, ou est tombé tout près quelques années plus tôt.
- Sur 8 % (trois scénarios au moins), une perte vers 1969 est possible. Elle aurait eu lieu surtout entre 2900 et 3600 m, au sud.
- Ce n'est **pas** un test : l'âge de l'appareil ne donne pas la date de perte, et les objets ont pu sortir plus haut puis descendre.

## Conséquence pour la fouille des photos

`python -m alpdet.flow.cases_cover` : pertes de 1983 à 2021 au-dessus de 2900 m, crevasse de 20 m, déjà sorties au 7 septembre 2023.

| Sorties depuis | Dans les 154 blocs fouillés (scénarios 0, 1, 2, 3) |
|---|---|
| moins de 5 ans | 99 / 88 / 71 / 88 % |
| 5 à 15 ans | 85 / 60 / 48 / 60 % |
| plus de 15 ans | 44 / 28 / 18 / 29 % |
| **toutes** | **73 / 55 / 43 / 56 %** |

- Les objets hors zone sont surtout entre 2440 et 2800 m, sur la langue.
- 40 blocs de plus (2,5 km²) font passer la couverture moyenne de 57 à 91 % (par scénario : 95 / 92 / 85 / 92 %). Liste : `outputs/cas_reels/blocs_langue.csv`. **Fouillés le 20 décembre 2026, aucun équipement trouvé.**
- Le modèle suppose que l'objet reste posé sur la glace. En vrai, il peut retomber dans une crevasse ou être emporté par l'eau.

## Ce qu'il faut pour un vrai test

Une découverte sur le Gorner avec le point de découverte, sa date, et le dernier lieu connu de la personne.

À défaut : l'Aletsch (1926 → 2012), refait dans `docs/aletsch_1926.md`. Correction : j'avais écrit que « les deux bouts sont publiés ». C'est faux. Le lieu de la découverte et les deux dates sont connus ; le lieu de la mort ne l'est pas. Le point de 1926 publié est une **estimation du modèle** de Jouvet et Funk.

## Sources

- https://www.swissinfo.ch/eng/life-aging/valais-ice-monsters-surrender-human-remains/33410
- https://www.montagna.tv/4772/m-rosa-identificato-corpo-di-34-anni-fa/ (Lys)
