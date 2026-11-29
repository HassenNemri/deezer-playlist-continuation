# Data Challenge Deezer — complétion de playlists

## Objectif

Pour chacune des 7000 playlists de test (titre + morceaux fournis), proposer 50 morceaux classés.
Score = moyenne harmonique de **NDCG@50** et **Recall@50**. Les playlists de test suivent 6 scénarios de masquage (proportions dans `src/config.py`).

## Structure

```
dataset/        données brutes (non versionnées)
artifacts/      matrices, candidats, modèles intermédiaires, valid_ids.txt (non versionnés)
submissions/    CSV de soumission (non versionnés)
notebooks/      un notebook par personne, préfixé par ses initiales
src/
  config.py       chemins, SEED, K, N_CANDIDATES, proportions des scénarios
  data_io.py      lecture Parquet (DuckDB/PyArrow), ids en str, déquantification des embeddings
  evaluate.py     copie officielle — NE JAMAIS MODIFIER
  make_valid.py   création du jeu de validation
  score.py        scoreur rapide, score par scénario, recall@N des candidats
  candidates/     sources : popularity, cooc, embeddings, title, item2vec, rp3beta
  fuse.py         union des sources
  ranker.py       LightGBM LambdaRank
  postprocess.py  règles par scénario, complétion à 50
  submit.py       écriture du CSV + check_submission + fill_to_50
experiments.csv journal des expériences
CLAUDE.md       règles de l'équipe
```

## Installation

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name deezer --display-name "Deezer (.venv)"
```

Placer les fichiers du challenge dans `dataset/` et remplacer `src/evaluate.py` par la copie officielle.

## Étapes (à lancer depuis la racine du repo)

1. **Validation** : `python -m src.make_valid` → `artifacts/valid_ids.txt` + inputs/vérité de validation.
2. **Candidats** : chaque `src/candidates/<source>.py` expose `generate(inputs, k)` ; d'abord sur un échantillon de 5 à 20 %, puis complet. Sorties dans `artifacts/`.
3. **Évaluation d'une source** : `src.score` (recall@500 et score@50 par scénario) → ligne dans `experiments.csv`.
4. **Fusion** : `src.fuse` assemble les candidats (≤ 500 par playlist).
5. **Ranking** : `src.ranker` entraîne LightGBM LambdaRank et produit le top 50.
6. **Post-traitement** : `src.postprocess` (règles par scénario, `fill_to_50`).
7. **Soumission** : `src.submit.write_submission(...)` écrit le CSV dans `submissions/` et lance `check_submission`.

## Journal des expériences

Une ligne par essai dans `experiments.csv` :
`id,date_heure,auteur,source_ou_changement,score_valid,ndcg_valid,recall_valid,score_leaderboard,decision`.
Une modification à la fois, toujours comparée à la meilleure version précédente.

## Reproduire la soumission finale (`cycle1_ens3`, valid 0,1944)

Pipeline : 6 sources de candidats → union + RRF → pool de 1000 candidats/playlist → 51 features
→ ensemble de 3 LightGBM (moyenne de rangs) → top 50 → CSV. Sans fuite : toutes les statistiques
viennent du train privé des playlists de validation (5 000) et d'entraînement du ranker (`rank`, 10 000).

Depuis la racine du repo, avec l'environnement Python 3.12 (`pip install -r requirements.txt`) :

```bash
# 0. Données (dans dataset/)
python download-datasets.py

# 1. Prétraitement : splits sans fuite
python -m src.make_valid            # validation : 5 000 playlists (artifacts/valid_*)
python -m src.make_valid rank       # split d'entraînement du ranker : 10 000 playlists (artifacts/rank_*)

# 2. Génération des candidats : 6 sources × 1000 (valid, test, rank), union + RRF
python -m src.run_rrf all          # generate + union valid (evaluate) + union test (submit) + union rank (pool)

# 3. Pool de 1000 candidats et features de base (36)
python -m src.reranker_bis pool
python -m src.reranker_bis tracks
python -m src.reranker_bis features

# 4. Features supplémentaires (co-occurrence par seed, titre)
python -m src.lab split             # valid -> dev (4 001) / lock (999)
python -m src.lab_features matrix
for s in rank valid test; do python -m src.lab_features cooc $s; python -m src.lab_features title $s; done

# 5. Entraînement (ensemble de 3 LightGBM, configuration figée) et mesure sur dev
python -m src.lab run configs/final_ens3.json
python -m src.lab lock              # contrôle sur lock

# 6. CSV de soumission (check_submission inclus)
python -m src.lab submit cycle1_ens3   # -> submissions/<date>_cycle1_ens3.csv
```

Durée totale : environ 2 h sur 8 cœurs / 16 Go (la génération des candidats est l'étape la plus longue).

### Fichiers clés
- `src/run_rrf.py` : génération des 6 sources, union, fusion RRF.
- `src/reranker_bis.py` : pool, table des morceaux, features de base (familles A–D).
- `src/lab_features.py` : features supplémentaires (co-occurrence par seed, titre, et variantes testées).
- `src/lab.py` : banc d'expériences (dev/lock, IC95 bootstrap), entraînement, soumission.
- `src/stage1.py`, `src/diag_cond_source.py`, `src/build_cond_union.py` : pistes testées et rejetées
  (premier étage appris, 7ᵉ source) — voir `experiments.csv`.
- `experiments.csv` : journal de toutes les expériences (gardées / rejetées, avec IC95).
