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
