# Analyse discriminante linéaire (bloc 5)

*Rédaction : Alimatou. Code : `src/spotify_eda/lda.py`. Résultats complets : `notebooks/04_adl.ipynb`.*

## Objectif et principe

L'ACP décrit la dispersion des titres sans connaître leur genre. L'analyse discriminante linéaire (ADL) est supervisée : elle utilise le genre déclaré et cherche les axes qui séparent le mieux les genres, c'est-à-dire qui maximisent le rapport entre la variance des centres des genres et la variance des titres autour du centre de leur genre. Avec 8 genres, on obtient au plus 7 axes discriminants.

L'ADL sert aussi de règle de classement : chaque titre est attribué au genre dont le centre est le plus proche au sens de la distance de Mahalanobis. La proportion de titres bien classés mesure directement si les caractéristiques sonores permettent de retrouver le genre.

L'analyse porte sur les mêmes 7 507 titres et les mêmes 9 variables centrées-réduites que l'ACP. La tonalité (`key`) en est exclue pour les raisons données au bloc 4. Ce retrait ne coûte rien à la discrimination : 66,0 % de bonnes réponses avec elle, 65,8 % sans.

## Axes discriminants

| Axe | Part de la séparation | Cumul |
| --- | --- | --- |
| LD1 | 63,4 % | 63,4 % |
| LD2 | 19,6 % | 83,0 % |
| LD3 | 11,4 % | 94,4 % |
| LD4 | 4,5 % | 98,9 % |
| LD5 à LD7 | 1,1 % | 100 % |

Trois axes portent 94 % de la séparation entre genres. Pour les interpréter, on utilise les corrélations entre variables et axes (corrélations de structure). Elles sont plus stables que les coefficients de la fonction discriminante lorsque les variables sont corrélées entre elles, ce qui est le cas de l'énergie, du volume sonore et du caractère acoustique.

![Corrélations variables / axes discriminants](figures/adl_correlations_axes.png)

- **LD1 (63 %) : calme acoustique contre fort et dansant.** Le volume sonore (−0,90), la dansabilité (−0,82) et l'énergie (−0,65) s'opposent au caractère acoustique (0,76) et instrumental (0,63). C'est le même axe que le premier axe de l'ACP : la dimension qui disperse le plus les titres est aussi celle qui distingue le mieux les genres. Elle place sleep et classical d'un côté, reggae et hip-hop de l'autre.
- **LD2 (20 %) : électrique et froid contre acoustique et chaleureux.** L'énergie (0,56) et le caractère instrumental (0,37) s'opposent au caractère acoustique (−0,60) et à la positivité (−0,48). Cet axe sépare sleep de classical, que LD1 ne distingue pas, et isole le jazz.
- **LD3 (11 %) : instrumental dansant contre chanté.** Porté par le caractère instrumental (−0,60) et la dansabilité (−0,45), il oppose techno à heavy-metal et à country, que les deux premiers axes confondaient.

La voix parlée n'intervient que sur LD4, et la présence de public (`liveness`) presque nulle part. L'anomalie de `liveness` observée sur sleep au bloc 4 n'est donc pas ce qui permet de reconnaître ce genre.

![Plans discriminants](figures/adl_plans_discriminants.png)

## Genres proches et genres distincts

La distance entre les centres des genres, dans l'espace des axes discriminants, est la distance de Mahalanobis entre les moyennes des genres. Elle tient compte de la dispersion des titres à l'intérieur de chaque genre.

![Distances entre les centres des genres](figures/adl_distances_genres.png)

- **La paire la plus proche, et de loin, est hip-hop / reggae** (0,6). Toutes les autres paires sont à plus de 1,9.
- Viennent ensuite les paires formées par **country** avec le jazz, le reggae, le heavy-metal et le hip-hop (2,0 à 2,2). La country n'a pas de signature sonore propre : elle se situe au carrefour de plusieurs genres.
- Les paires les plus éloignées opposent **sleep** aux genres dansants : reggae (6,3), hip-hop (6,2) et techno (5,6).

## Qualité du classement

Le taux de bonnes réponses est mesuré en validation croisée à 5 blocs stratifiés : chaque titre est prédit par un modèle ajusté sans lui. Un taux calculé sur les titres d'apprentissage serait optimiste.

| | Bonnes réponses |
| --- | --- |
| ADL, validation croisée | **65,8 %** |
| ADL, données d'apprentissage | 66,1 % |
| Classement au hasard | 12,5 % |

![Matrice de confusion en validation croisée](figures/adl_matrice_confusion.png)

| Genre | Titres bien reconnus | Principales confusions |
| --- | --- | --- |
| heavy-metal | 89 % | country 6 %, techno 4 % |
| sleep | 78 % | classical 13 %, jazz 6 % |
| jazz | 74 % | country 12 %, classical 5 % |
| techno | 69 % | heavy-metal 9 %, reggae 9 % |
| classical | 64 % | jazz 21 %, sleep 12 % |
| hip-hop | 52 % | reggae 26 %, country 11 % |
| reggae | 50 % | hip-hop 33 %, country 12 % |
| country | 50 % | jazz 24 %, heavy-metal 16 % |

On distingue trois groupes :
- **Genres nettement distincts** : heavy-metal, sleep et jazz, reconnus dans 74 à 89 % des cas.
- **Genres intermédiaires** : techno et classical. Le classical est confondu avec les autres musiques calmes et acoustiques : les morceaux de piano lents relèvent aussi bien du classical que du sleep ou du jazz.
- **Genres confondus** : hip-hop, reggae et country, reconnus une fois sur deux seulement. Hip-hop et reggae sont pris l'un pour l'autre dans environ 30 % des cas, dans les deux sens.

## Robustesse

- **Pas de sur-apprentissage** : l'écart entre le taux d'apprentissage (66,1 %) et le taux de validation croisée (65,8 %) est négligeable. Avec 9 variables et 7 500 titres, le modèle généralise bien.
- **Hypothèse de covariance commune** : l'ADL suppose que tous les genres ont la même matrice de covariance, ce qui est visiblement faux (le nuage sleep est bien plus étalé que les autres). L'analyse discriminante quadratique (QDA) lève cette hypothèse et trace des frontières courbes. Elle obtient 63,4 %, soit un peu moins que l'ADL. Les confusions ne viennent donc pas de frontières trop rigides : **les genres se recouvrent réellement** dans l'espace des caractéristiques sonores.

## Réponse à la question 1

*Les caractéristiques sonores suffisent-elles à séparer les genres musicaux choisis, ou plusieurs genres se recouvrent-ils largement dans cet espace ?*

**Elles en séparent une partie, mais pas tous.** L'ADL retrouve le bon genre pour 66 % des titres, contre 12,5 % au hasard. Les caractéristiques sonores contiennent donc beaucoup d'information sur le genre, mais un titre sur trois reste mal classé.

- **Ce qui se sépare** : l'opposition entre musique calme et acoustique et musique forte et dansante. Elle constitue à la fois le premier axe de l'ACP (40 % de la dispersion) et le premier axe discriminant (63 % de la séparation). Les genres à signature sonore marquée sont bien reconnus : heavy-metal, sleep et jazz.
- **Ce qui se recouvre** : hip-hop et reggae sont presque indiscernables. La country se disperse vers le jazz, le heavy-metal et le reggae. Classical, jazz et sleep se recouvrent en partie. Ces recouvrements apparaissent dans l'ACP, qui ignore le genre, comme dans l'ADL, qui l'utilise : ils ne sont pas un effet de la méthode.
- **Pourquoi** : ce qui distingue ces genres tient surtout à des éléments que ces variables ne mesurent pas : le motif rythmique (le contretemps du reggae, le beat du hip-hop), les instruments, la langue et les paroles, le contexte culturel. Les caractéristiques Spotify résument le son en quelques scores globaux (énergie, dansabilité, positivité…), qui décrivent davantage une **ambiance** qu'un genre.

Ce constat est cohérent avec l'objectif du projet. Si des genres différents partagent la même ambiance sonore, les caractéristiques peuvent servir à regrouper les titres par ambiance indépendamment du genre déclaré. C'est ce qu'examine le clustering (bloc 6, questions 2 et 3).
