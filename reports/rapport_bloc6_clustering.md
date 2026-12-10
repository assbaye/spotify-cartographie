# Clustering : profils d'ambiance (bloc 6)

*Code : `src/spotify_eda/clustering.py`. Résultats complets : `notebooks/05_clustering.ipynb`.*

## Objectif

L'ADL (bloc 5) a montré que les caractéristiques sonores décrivent davantage une ambiance qu'un genre. Le clustering oublie le genre : il regroupe les titres qui se ressemblent dans l'espace des caractéristiques sonores, sans aucune étiquette. On cherche à savoir si ces groupes forment des **profils d'ambiance** interprétables (question 2) et s'ils correspondent aux genres (question 3).

L'étude porte sur les mêmes 7 507 titres et les mêmes 9 variables centrées-réduites que l'ACP et l'ADL (`config.FEATURES_ACP`, sans la tonalité `key`). La normalisation est indispensable : le K-means repose sur la distance euclidienne, que le tempo (en BPM) et le volume (en dB) domineraient sinon.

## Choix du nombre de clusters

Trois critères ont été calculés pour k = 2 à 12 : l'inertie intra-classe (coude), la silhouette moyenne sur tous les titres, et la stabilité de la partition lorsque l'on change la graine aléatoire (indice de Rand ajusté, ARI, entre 5 lancements).

| k | Silhouette | Stabilité (ARI) |
| --- | --- | --- |
| 2 | 0,324 | 1,00 |
| 3 | **0,326** | 0,99 |
| 4 | 0,277 | 0,77 |
| **5** | **0,240** | **0,89** |
| 6 | 0,245 | 0,57 |
| 7 | 0,227 | 0,95 |
| 8 | 0,217 | 0,95 |

![Choix de k](figures/clustering_choix_k.png)

- **Le coude n'est pas net** : l'inertie décroît régulièrement.
- **La silhouette est maximale pour k = 2 ou 3.** Mais avec k = 3, un cluster contient deux tiers des titres : on retrouve seulement l'opposition calme / énergique du premier axe de l'ACP, trop grossière pour former des ambiances.
- **k = 4 et k = 6 sont instables** : selon l'initialisation, le K-means produit des partitions différentes (ARI de 0,77 et 0,57). Ce ne sont pas des structures des données.
- **k = 5 est retenu** : partition stable (ARI de 0,89), silhouette du même niveau que les autres valeurs stables au-delà de 3, et assez de groupes pour distinguer des ambiances.

Au-delà de k = 3, les silhouettes restent faibles (0,22 à 0,25) : les titres forment un nuage continu plutôt que des groupes nettement séparés, ce qui rejoint les recouvrements observés en ADL.

## Profils d'ambiance (question 2)

![Profils des clusters](figures/clustering_profils.png)

| Cluster | Titres | Profil sonore (écart à la moyenne en z) | Ambiance |
| --- | --- | --- | --- |
| 0 | 622 | voix parlée +2,6, dansant +0,8, positif +0,6 | **Parlé et dansant** |
| 1 | 1 551 | acoustique +1,0, énergie −0,8, chanté | **Acoustique et doux** |
| 2 | 3 678 | énergie +0,6, volume +0,6, acoustique −0,7 | **Énergique et dansant** |
| 3 | 458 | `liveness` +3,0, peu dansant −1,1, triste −0,9 | **Ambiance « live »** |
| 4 | 1 198 | volume −1,8, énergie −1,5, instrumental +1,4, acoustique +1,3 | **Calme et instrumental** |

Les clusters se décrivent en langage courant : musique de fond calme et instrumentale, ballades acoustiques, son énergique « grand public », rap. Le groupe énergique est le plus gros (49 % des titres) et le moins typé : il réunit les titres sans trait extrême.

Les frontières restent floues : la silhouette moyenne par cluster va de 0,18 (parlé) à 0,29 (calme et instrumental). Beaucoup de titres se situent entre deux ambiances.

![Clusters sur le premier plan de l'ACP](figures/clustering_plan_acp.png)

Sur le premier plan de l'ACP, les clusters s'échelonnent le long de PC1 (calme → énergique). Le cluster « live » se détache vers le haut de PC2, l'axe porté par `liveness`. Le cluster « parlé » recouvre le cluster énergique, car la voix parlée est portée par PC3 et non par les deux premiers axes.

## Clusters et genres (question 3)

![Composition et répartition](figures/clustering_genres.png)

| Cluster | Genres principaux (part du cluster) |
| --- | --- |
| Calme et instrumental | classical 50 %, sleep 45 % |
| Parlé et dansant | hip-hop 45 %, reggae 35 % |
| Acoustique et doux | jazz 50 %, country 21 %, classical 17 % |
| Énergique et dansant | techno 25 %, heavy-metal 22 %, country 18 %, reggae 17 %, hip-hop 14 % |
| Ambiance « live » | sleep 55 %, heavy-metal 29 % |

- **Aucun cluster ne correspond à un genre** : le genre majoritaire ne dépasse jamais la moitié d'un cluster. L'ARI entre clusters et genres vaut 0,20 (1 = correspondance parfaite, 0 = hasard).
- **Les clusters réunissent des genres qui partagent une ambiance** : classical et sleep (calme), hip-hop et reggae (parlé et dansant, la paire que l'ADL confondait déjà).
- **Un même genre se répartit sur plusieurs ambiances** : 32 % des titres hip-hop sont « parlés » et 60 % « énergiques » ; le classical se partage entre « calme instrumental » (66 %) et « acoustique doux » (29 %) ; la country entre « énergique » (66 %) et « acoustique » (32 %).
- Techno (90 %) et heavy-metal (82 %) tombent presque entièrement dans le cluster énergique, mais elles le partagent avec trois autres genres.

## Robustesse

**Comparaison avec la CAH (Ward).** La classification hiérarchique, calculée sur les 7 507 titres, s'accorde moyennement avec le K-means (ARI de 0,52). Trois ambiances se retrouvent dans les deux méthodes : calme et instrumental, acoustique et doux, « live ». En revanche, la CAH ne sépare pas le groupe parlé du groupe énergique, et découpe ce dernier autrement. Le dendrogramme désigne surtout 2 classes (calme / énergique), puis 4 ; il ne marque pas de coupure nette à 5.

![Dendrogramme](figures/clustering_dendrogramme.png)

**k = 7.** Également stable (ARI de 0,95), cette partition coupe le groupe énergique en trois : un groupe techno (instrumental et dansant, 87 % de techno, le seul cluster qui ressemble à un genre), un groupe énergique et rapide (heavy-metal en tête, 43 %) et un groupe dansant et joyeux (reggae, hip-hop, country). C'est une option pour des playlists plus fines.

**Un cluster artefact : l'ambiance « live ».** Ce cluster est défini presque uniquement par `liveness`. Il mélange des concerts de heavy-metal réellement enregistrés en public (« En Vivo ») et des sons d'ambiance du genre sleep (orage, vagues, sèche-cheveux) que l'algorithme de Spotify prend pour un public, comme l'avait signalé le bloc 4. Sans `liveness`, k = 5 devient un maximum local de la silhouette (0,26) ; quatre clusters sont inchangés et le groupe « live » est remplacé par un groupe électronique instrumental (61 % des titres techno, 23 % des titres sleep). L'ARI avec les genres passe à 0,23 et les conclusions ne changent pas.

## Réponses

**Question 2 : les caractéristiques sonores permettent-elles de former des profils d'ambiance ?** Oui. Le K-means à 5 clusters produit des groupes stables, décrits simplement : calme et instrumental, acoustique et doux, énergique et dansant, parlé et dansant. Mais les frontières sont floues (silhouette de 0,24) : les titres forment un continuum, et seules les ambiances les plus marquées sont retrouvées par une seconde méthode.

**Question 3 : les clusters correspondent-ils aux genres ?** Non. Les clusters recombinent les genres par ambiance : chacun mélange plusieurs genres, et la plupart des genres se répartissent sur plusieurs clusters. On retrouve, sans utiliser le genre, la conclusion de l'ADL : les caractéristiques sonores décrivent une ambiance plutôt qu'un genre. C'est précisément ce qui les rend utiles pour composer des playlists d'ambiance.

**Limite pour la question 4** : `liveness` crée un cluster sans sens musical. Avant de générer des playlists (bloc 7), il faut décider de la garder ou de la retirer.
