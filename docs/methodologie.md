# Méthodologie : comment on est passés de 0,011 à 0,1945

## 1. Le problème

Il faut compléter une playlist avec 50 morceaux, à partir de son titre et/ou de quelques morceaux
visibles (les *seeds*). Le catalogue compte plus de 3 millions de morceaux, et chaque playlist a en
moyenne 62 morceaux cachés. Le score est la moyenne harmonique du NDCG@50 (l'ordre compte) et du
Recall@50 (la couverture compte).

On a choisi une architecture **en deux étages**, celle des meilleures équipes du RecSys Challenge 2018,
qui portait sur la même tâche avec le Million Playlist Dataset de Spotify :
1. **la génération de candidats** : des méthodes simples et rapides proposent environ 1 000 morceaux
   plausibles par playlist ;
2. **le reranking** : un modèle de *learning to rank* trie ces candidats à l'aide de features riches.

## 2. Les garde-fous contre la fuite et le surapprentissage

| Risque | Garde-fou |
|---|---|
| Les statistiques « voient » les réponses | toutes les statistiques (popularité, co-occurrences, embeddings appris, titres) sont calculées sur une **référence = train − valid − rank** (985 000 playlists) ; le code vérifie l'exclusion et la signature de la référence avant chaque calcul |
| Le reranker apprend sur les playlists qu'il évalue | trois splits disjoints : **rank** (10 000, apprentissage du reranker), **valid** (5 000, mesure), **test** (7 000). Les deux premiers reproduisent les proportions de scénarios du test |
| Une feature contient la réponse | liste blanche des features ; label joint en dernier ; aucune colonne `nb_*` des playlists évaluées |
| Une feature fuit sans qu'on le voie | contrôle systématique : l'AUC de chaque feature doit être la même sur rank et sur valid (écart < 0,02) |
| Surapprentissage de la validation à force d'essais | valid est découpé en **dev (4 001)**, qui sert aux décisions, et **lock (999)**, lu une seule fois, à la fin |
| Garder un gain dû au hasard | **bootstrap apparié** par playlist : on ne garde un changement que si l'IC95 du gain est entièrement positif |
| Régler les hyperparamètres sur la validation | réglage sur un holdout de 10 % de rank, jamais sur dev |

Résultats de ces contrôles :
- dev 0,1945 et lock 0,1939 sur la version finale ;
- sur la première version du reranker, validation 0,1801 et leaderboard 0,179.

## 3. Étage 1 : la génération de candidats

Six sources, chacune avec 1 000 candidats par playlist. Le recall@1000 de chaque source seule est :

| Source | Principe | Recall seule |
|---|---|---|
| cooc | co-occurrence morceau-morceau avec les seeds | 0,380 |
| playlist_knn | playlists de référence les plus proches des seeds | 0,365 |
| title | playlists de référence de titre proche (TF-IDF mots et caractères) | 0,160 (seule source utile pour `title_only`) |
| embeddings | plus proches voisins de l'embedding collaboratif Deezer (FAISS) | 0,155 |
| artist | morceaux populaires des artistes des seeds | 0,148 |
| popularity | morceaux les plus fréquents (filet de sécurité) | 0,074 |

- L'**union** des 6 sources atteint un recall de 0,52 (~4 100 candidats). Un *leave-one-out* montre
  que chaque source apporte des bonnes réponses que les autres ne trouvent pas.
- La fusion **RRF** (somme des 1/(60 + rang)) donne 0,1675 à elle seule, et sert à choisir les
  1 000 candidats du pool (recall 0,40).

## 4. Étage 2 : le reranker

- **Le modèle :** LightGBM *lambdarank*, qui optimise directement le NDCG au sein de chaque playlist.
  Il est entraîné sur rank, avec 300 négatifs tirés par playlist et un arrêt anticipé sur un holdout de rank.
- **Les 51 features finales :**
  - ce que disent les sources : rang et score relatif dans chaque source, nombre de sources, meilleur rang, score RRF, position dans le pool ;
  - la playlist : scénario, nombre de seeds, cohésion des seeds, diversité d'artistes, popularité moyenne ;
  - le morceau : popularité dans la référence et dans le catalogue, taille de l'artiste et de l'album ;
  - la ressemblance morceau ↔ playlist : similarité d'embedding avec les seeds, même artiste, même album, écart de popularité ;
  - **la co-occurrence avec chaque seed** : P(candidat | seed) moyenne et max, cosinus, valeur pour le dernier seed, moyenne pondérée par la position, lift ;
  - **le titre** : fréquence du candidat parmi les playlists de référence de même titre, exact ou par mot.
- **L'ensemble final :** trois LightGBM (lambdarank ; xendcg ; lambdarank avec 50 % des colonnes et une
  autre graine), combinés par moyenne de leurs rangs dans chaque playlist.

## 5. Les expériences (toutes dans `experiments.csv`)

**Gardées**

| Idée | Gain dev | IC95 |
|---|---|---|
| Co-occurrence candidat × chaque seed (10 features) | +0,0092 | [+0,0076 ; +0,0108] |
| Fréquence chez les playlists de même titre (5 features ; `title_only` 0,075 → 0,091) | +0,0029 | [+0,0016 ; +0,0040] |
| `lambdarank_truncation_level` 60 → 100 (choisi sur le holdout de rank, parmi 14 configurations) | +0,0012 | [+0,0004 ; +0,0019] |
| Ensemble de 3 modèles | +0,0013 | [+0,0007 ; +0,0020] |

**Rejetées** (code dans `experiments/`)

| Idée | Gain dev | Pourquoi |
|---|---|---|
| Rangs relatifs dans la playlist | +0,0001 | lambdarank compare déjà les candidats d'une même playlist |
| Co-occurrence d'artiste | +0,0002 | déjà captée par la co-occurrence par morceau et `same_artist_frac` |
| Vote kNN pour tous les candidats | +0,0009 (IC touche 0) | redondant avec la co-occurrence |
| Mots du titre dans artiste / morceau / album | +0,0004 | signal quasi nul (AUC 0,51) |
| Variantes de co-occurrence (P(seed\|cand), 1/longueur, 3 derniers seeds) | −0,0005 | signal saturé |
| ALS (128 facteurs) en feature | +0,0001 | l'embedding collaboratif Deezer capte déjà ce signal |
| EASE (Steck 2019), λ choisi sur rank | +0,0004 | redondant, et ne couvre que 29 % des candidats |
| XGBoost en 4ᵉ membre, ensemble de 5 | ≈ 0 | les modèles se trompent déjà de la même façon |
| Pool de 1 500 candidats (recall 0,40 → 0,435) | 0,0000 | les bonnes réponses ajoutées sont trop difficiles à classer |
| 7ᵉ source « cooc conditionnelle » (meilleure source seule, recall 0,41) | −0,0003 | idem : ses nouvelles bonnes réponses sont classées bas |
| Premier étage appris pour choisir le pool (recall 0,40 → 0,457, validation croisée sur rank) | −0,0001 | idem |

**Mesures**
- Courbe d'apprentissage : 2 250 → 4 500 → 9 000 playlists d'entraînement donnent 0,188 → 0,191 → 0,193.
  Chaque doublement rapporte deux fois moins.
- Oracle : un tri parfait du pool actuel donnerait 0,466.

## 6. Les leçons

1. **Le plus gros levier est de comparer le candidat à chaque seed.** La co-occurrence et le titre
   existaient déjà comme sources, mais elles ne notaient que leurs propres candidats. Calculées
   pour **tous** les candidats du pool, ce sont les deux features qui ont le plus apporté.
2. **Un signal redondant n'apporte rien.** ALS, EASE, kNN et les variantes de co-occurrence sont de
   bons signaux pris seuls, mais le modèle savait déjà ce qu'ils disent.
3. **Plus de recall dans le pool ne suffit pas.** Trois façons d'ajouter des bonnes réponses
   (+3,6 à +5,8 points de recall) n'ont rien changé au score : les morceaux ajoutés sont les plus
   difficiles à reconnaître. L'étage limitant est le classement (0,1945 sur 0,466 possibles).
4. **Une partie de la tâche est imprévisible.** 7 % des morceaux cachés n'apparaissent dans aucune
   playlist de référence, et 10 % dans moins de 5. Aucune méthode collaborative ne peut les retrouver.
5. **La rigueur du protocole a payé.** Grâce au découpage dev/lock et au bootstrap apparié, la
   validation et le leaderboard ont concordé, et aucune « fausse amélioration » n'a été gardée.

## 7. Limites et pistes

- **`title_only`** (0,093) reste le scénario le plus faible. Piste : rapprocher les titres par le sens
  (« sport » ≈ « workout »), via l'embedding moyen des morceaux de chaque titre.
- **L'ordre des seeds** n'est presque pas exploité. Un modèle séquentiel (SASRec, GRU4Rec) serait le
  seul signal vraiment nouveau, mais il demande un GPU ou plusieurs heures de CPU.
- **Réentraînement final sur rank ∪ valid** : gain attendu d'environ +0,0005 d'après la courbe
  d'apprentissage, mais impossible à vérifier sans validation.
