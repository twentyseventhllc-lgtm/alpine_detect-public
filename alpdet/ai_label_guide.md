# Protocole d'étiquetage des vignettes (agents IA)

Images : orthophotos SWISSIMAGE (swisstopo) des alpages au-dessus de Zermatt (Riffelberg, Gornergrat, Riffelalp, moraines du glacier du Gorner), campagnes 2017, 2020 et 2023. Résolution réelle d'environ 25 cm par pixel.

## Ce que montre une vignette

Chaque vignette est un bandeau horizontal, numéroté `#1` à `#8` sur la planche.

1. **Premier panneau :** le contexte de 25,6 m × 25,6 m, pour l'année du candidat (écrite en magenta en haut à gauche). Quatre traits magenta encadrent le centre : **l'objet à juger est exactement au centre**.
2. **Panneaux suivants :** un zoom de 9,6 m × 9,6 m, centré au même endroit, pour chaque année disponible. L'année du candidat est écrite en magenta, les autres en blanc.
   - Dans un zoom, 1 m ≈ 27 pixels de vignette. Un mouton de 1,3 m mesure environ 35 pixels de long ; une personne vue d'en haut, environ 12 à 15 pixels, plus son ombre.
   - Les images des différentes années sont recalées à quelques centimètres près sur un sol fixe (pâturage, rochers). En forêt, sur glace ou sur des pentes très raides, le recalage peut être décalé d'un mètre ou deux.
   - Le soleil vient du sud-sud-est (azimut 140–175°) : les ombres partent vers le haut de l'image, légèrement à gauche.
   - Une zone grise uniforme est hors de l'image (bord du levé). Ce n'est pas un objet.
   - Les trois années n'ont pas été photographiées à la même saison :
     - 2017 est plus tardive, avec des ombres plus longues et sombres, et des **mélèzes jaunis ou orange** en forêt ;
     - en 2023, il y a par endroits de la neige fraîche.
     Une couleur ou une tache qui ne change qu'à cause de la saison (arbre jauni, plaque de neige) est `pas_animal`.

## Une seule étiquette par vignette

| étiquette | quand |
|---|---|
| `animal` | mouton, chèvre, vache, bouquetin, chamois, chien… visible au centre |
| `personne` | une ou plusieurs personnes au centre |
| `objet` | objet fait par l'homme au centre : matériel, sac, tente, bâche, caisse, véhicule, parasol, banc, panneau, poteau, clôture, toit… qu'il soit fixe ou non |
| `pas_animal` | tout le reste : rocher, bloc, caillou, ombre, buisson, arbre, herbe, neige, glace, eau, fleur, lichen, trace de sentier, défaut d'image |
| `incertain` | impossible de trancher honnêtement |

## Indices

- **Mouton :** tache blanche à crème, allongée, de 1 à 1,5 m, à bords doux, avec une petite ombre. Souvent en groupe de plusieurs bêtes proches, sur l'herbe ou au pied des rochers. Le Nez noir du Valais est blanc avec la tête et les pattes noires.
- **Vache :** 2 à 2,5 m, brune, noire ou tachetée, avec une ombre nette, sur une prairie. Souvent plusieurs, souvent près d'une étable ou d'une clôture.
- **Chèvre, bouquetin, chamois :** 1 à 1,5 m, brun-gris, sur les rochers et les pentes. Très difficiles à voir : ne dire `animal` qu'avec une forme de corps et une ombre crédibles.
- **Personne :** petite silhouette sombre ou colorée, d'environ 0,5 m vue d'en haut, avec une **ombre longue et fine** caractéristique. Souvent sur un sentier ou une route, souvent par deux ou en groupe.
- **Objet humain :** forme géométrique (rectangle, ligne droite, cercle régulier), couleur saturée qui n'existe pas dans la nature (rouge vif, orange, bleu vif, jaune vif), reflets.
- **Comparer les années, c'est l'indice le plus fort.**
  - Une tache présente **au même endroit, avec la même forme, toutes les années**, est fixe : rocher, buisson, objet fixe. Ce n'est presque jamais un animal ni une personne.
  - Un animal ou une personne n'est en général visible qu'**une seule année** à un endroit donné.
  - Attention : une ombre de rocher change de forme d'une année à l'autre, parce que le soleil n'est pas au même endroit. Ce n'est pas un objet qui bouge.
- **Ne pas deviner.** S'il n'y a qu'un point flou sans forme, sans ombre de corps et sans contexte, c'est `pas_animal` (si c'est clairement minéral ou végétal) ou `incertain`. Mieux vaut `incertain` qu'un faux `animal`.

## Ce qu'il faut rendre, pour chaque vignette

```json
{"sheet": "sheet_012", "k": 3, "label": "pas_animal", "years_visible": [2017, 2020, 2023], "confidence": "haute", "note": "bloc rocheux identique les 3 années"}
```

- `years_visible` : les années où l'objet du centre est visible au même endroit (liste vide si rien de net).
- `confidence` : `haute`, `moyenne` ou `basse`.
- `note` : 12 mots au plus.
