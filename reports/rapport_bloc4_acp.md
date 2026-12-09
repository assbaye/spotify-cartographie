# Analyse en composantes principales (bloc 4)

*Rédaction : Alimatou. Code : `src/spotify_eda/pca.py`. Résultats complets : `notebooks/03_acp.ipynb`.*

## Objectif

Chaque titre est décrit par une dizaine de caractéristiques sonores, impossibles à représenter ensemble. L'analyse en composantes principales (ACP) construit de nouveaux axes, combinaisons linéaires des variables, qui résument au mieux la dispersion des titres. Elle permet de voir quelles variables vont ensemble, de nommer les grandes dimensions du « son » d'un titre et de situer les genres les uns par rapport aux autres. L'ACP est non supervisée : elle ne connaît pas le genre des titres.

L'étude porte sur les 7 507 titres des 8 genres retenus au prétraitement (classical, country, heavy-metal, hip-hop, jazz, reggae, sleep, techno).

## Choix méthodologiques

**ACP normée.** Les variables ont des unités très différentes : le tempo est en BPM (écart-type ≈ 31), le volume sonore en dB (≈ 8), les autres sont des scores entre 0 et 1 (écart-type ≈ 0,2 à 0,4). Sans normalisation, le tempo et le volume domineraient l'analyse à cause de la seule taille de leurs nombres. L'ACP est donc faite sur les variables centrées-réduites, ce qui revient à diagonaliser la matrice des corrélations. La somme des valeurs propres vaut alors le nombre de variables, et une valeur propre supérieure à 1 indique un axe qui résume plus d'une variable d'origine (critère de Kaiser).

**Retrait de la tonalité (`key`).** La tonalité est codée de 0 (do) à 11 (si). C'est une variable nominale et circulaire : si et do sont voisins musicalement mais à l'opposé numériquement, donc ni sa moyenne ni ses corrélations n'ont de sens. Les données le confirment :
- sa corrélation avec chacune des autres variables reste inférieure à 0,11 en valeur absolue ;
- dans une ACP à 10 variables, elle forme à elle seule le troisième axe (corrélation de 0,94 avec cet axe), soit 10 % d'inertie qui ne résument rien de commun à plusieurs variables ;
- les corrélations des autres variables avec les deux premiers axes sont identiques, à 0,01 près, avec ou sans elle.

L'ACP est donc menée sur les **9 autres variables** (`config.FEATURES_ACP`).

## Nombre d'axes retenus

| Axe | Valeur propre | Part d'inertie | Cumul |
| --- | --- | --- | --- |
| PC1 | 3,61 | 40,1 % | 40,1 % |
| PC2 | 1,42 | 15,8 % | 55,9 % |
| PC3 | 0,94 | 10,5 % | 66,3 % |
| PC4 | 0,90 | 10,0 % | 76,3 % |
| PC5 | 0,83 | 9,3 % | 85,6 % |

![Éboulis des valeurs propres](figures/acp_eboulis.png)

Les critères usuels ne concordent pas tout à fait :
- seuls PC1 et PC2 dépassent 1 (Kaiser) ;
- le coude se situe après PC2, puis les valeurs propres de PC3 à PC5 restent proches (0,8 à 0,95) ;
- 80 % de l'inertie n'est atteint qu'avec cinq axes.

Le premier plan concentre 56 % de l'information. C'est suffisant pour une carte lisible des titres (utilisée par le dashboard), mais il faut garder en tête qu'un peu moins de la moitié de la variabilité n'y apparaît pas. Les axes 3 et 4 sont chacun portés par une seule variable : ils ajoutent une information propre, pas une synthèse.

## Interprétation des axes

![Cercles des corrélations](figures/acp_cercles_correlations.png)

| Variable | r avec PC1 | r avec PC2 | r avec PC3 | r avec PC4 |
| --- | --- | --- | --- | --- |
| loudness | **0,91** | −0,01 | −0,17 | −0,04 |
| energy | **0,79** | 0,47 | −0,21 | 0,04 |
| danceability | **0,71** | −0,39 | −0,05 | −0,06 |
| valence | **0,60** | −0,49 | 0,18 | −0,16 |
| acousticness | **−0,78** | −0,35 | 0,26 | −0,13 |
| instrumentalness | **−0,65** | 0,28 | −0,05 | 0,27 |
| liveness | 0,03 | **0,75** | 0,13 | −0,38 |
| speechiness | 0,34 | 0,18 | **0,78** | −0,20 |
| tempo | 0,39 | 0,10 | 0,36 | **0,77** |

**PC1 (40 %) : du calme acoustique à l'énergique dansant.** Le volume sonore, l'énergie, la dansabilité et la positivité s'opposent au caractère acoustique et instrumental. Les deux axes que le sujet anticipait, « énergie/dansabilité » et « acoustique/instrumental », n'en font en réalité qu'un : un titre fort et énergique est rarement acoustique. L'énergie et le volume sonore pointent dans la même direction (r = 0,72 entre elles) : ces deux variables sont en partie redondantes, et l'ACP les fond dans le même axe. C'est aussi le cas, en sens opposé, de l'énergie et du caractère acoustique (r = −0,80).

**PC2 (16 %) : groove joyeux contre ambiance brute ou sombre.** Il oppose la présence de public (`liveness`), l'énergie et le caractère instrumental à la positivité, la dansabilité et le caractère acoustique. À intensité égale, il distingue les titres peu dansants et peu joyeux des titres positifs et entraînants. Cet axe est moins net que le premier : il repose surtout sur `liveness` (40 % de sa construction), dont la mesure est discutable (voir plus bas).

**PC3 (10,5 %) et PC4 (10 %)** reproduisent presque à elles seules la voix parlée (`speechiness`, typique du rap) et le tempo. Ces deux variables ne sont corrélées à aucune autre, c'est pourquoi aucun axe de synthèse ne les absorbe.

## Position des genres

![Titres projetés sur le premier plan](figures/acp_individus_genres.png)

| Genre | PC1 | PC2 |
| --- | --- | --- |
| sleep | −2,98 | 1,24 |
| classical | −2,42 | −0,58 |
| jazz | −0,56 | −0,90 |
| country | 0,67 | −0,42 |
| techno | 0,68 | 0,40 |
| heavy-metal | 1,13 | 1,04 |
| hip-hop | 1,46 | −0,30 |
| reggae | 1,74 | −0,45 |

*Coordonnées moyennes (barycentres) de chaque genre.*

![Répartition des genres sur PC1 et PC2](figures/acp_boxplots_genres.png)

- Sur PC1, les genres calmes et acoustiques (sleep, classical, puis jazz) sont nettement séparés des genres énergiques (reggae, hip-hop, heavy-metal, techno, country).
- Au sein de chaque famille, les nuages se recouvrent largement. Hip-hop et reggae ont des barycentres presque confondus ; country et techno sont au même niveau sur PC1.
- PC2 détache heavy-metal (et, moins nettement, techno) vers le pôle « brut », alors que reggae, hip-hop, country et jazz restent du côté « groove positif ».

**Une limite de mesure révélée par PC2.** Le genre sleep se place en haut de PC2 parce que ses titres ont une `liveness` élevée : 0,34 en moyenne contre 0,16 à 0,19 pour la plupart des autres genres, et plus de 0,53 pour un quart d'entre eux. Des titres faits de pluie ou de bruit blanc ne sont évidemment pas enregistrés en public. L'algorithme de Spotify confond les sons d'ambiance avec la présence d'une salle. Les caractéristiques sont calculées automatiquement et ne mesurent pas toujours ce que leur nom annonce, ce qui devra être pris en compte pour la génération de playlists (question 4).

## Premier élément de réponse à la question 1

*Les caractéristiques sonores suffisent-elles à séparer les genres musicaux choisis ?*

L'ACP montre que les caractéristiques sonores séparent nettement les **grandes ambiances** : calme et acoustique d'un côté, énergique et dansant de l'autre. Elles ne séparent pas tous les genres : à l'intérieur d'une même ambiance, plusieurs genres se recouvrent largement sur le premier plan (hip-hop et reggae, country et techno, classical et sleep en partie).

L'ACP ne suffit pourtant pas à conclure : elle maximise la dispersion totale des titres, pas l'écart entre les genres. Un genre peut donc se distinguer sur un axe secondaire que l'ACP a jugé peu important. L'analyse discriminante linéaire (bloc 5) cherche au contraire les axes qui séparent le mieux les genres, et mesure la proportion de titres correctement reconnus. Elle complète cette réponse.
