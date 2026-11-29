# Data Challenge Deezer — règles de l'équipe

Tâche : compléter chaque playlist avec 50 morceaux. Score = moyenne harmonique de NDCG@50 et Recall@50.
Pipeline : `src/candidates/generate.py` (6 sources + union + RRF) → `src/ranking/pool_features.py` (pool de 1000, features de base) → `src/ranking/extra_features.py` (co-occurrence par seed, titre) → `src/ranking/train.py` (ensemble LightGBM, dev/lock, soumission). Méthode détaillée : `docs/methodologie.md`.

## Règles

1. **Pas de fuite.** Les playlists de validation (`artifacts/valid_ids.txt`) ET du split d'entraînement du reranker (`artifacts/rank_ids.txt`) ne servent JAMAIS à construire popularité, co-occurrence, titres, embeddings ou modèles de candidats : toujours passer par `ReferencePlaylists()` (train − valid − rank). Les décisions se prennent sur dev ; lock n'est lu qu'à la fin ; un changement n'est gardé que si l'IC95 bootstrap du gain est > 0.
2. **Échantillon d'abord.** Toute nouvelle source est d'abord testée sur un échantillon (5 à 20 % des playlists), en surveillant temps et mémoire, avant un run complet.
3. **Évaluer chaque source seule.** Recall@500 par scénario et score@50 par scénario ; le résultat est ajouté à `experiments.csv`.
4. **Avant toute soumission :** `check_submission` (dans `src/submit.py`) doit passer.
5. **Une modification à la fois**, comparée à la meilleure version précédente sur la même validation.
6. **Ids toujours en chaîne de caractères** (`str`), jamais convertis en entiers (lire les CSV avec `dtype=str`).
7. **Expliquer en français**, garder les termes techniques en anglais (recall, ranker, embeddings, etc.).

## Conventions

- `src/evaluate.py` est la copie officielle : NE JAMAIS MODIFIER.
- Contrat des sources : `generate(inputs: DataFrame[playlist_id, title, tracks], k) -> DataFrame[playlist_id, track_id, score]`, jamais un morceau fourni, au plus k lignes par playlist.
- Constantes (SEED = 2026, K = 50, N_CANDIDATES, N_RANK, proportions des scénarios) dans `src/config.py`, pas en dur.
- Pistes rejetées : `experiments/` ; code des premières itérations : `legacy/` (non utilisés par la pipeline finale).
- Lire les Parquet via `src/data_io.py` (DuckDB/PyArrow, colonnes et lignes ciblées), sans tout charger.
- Notebooks : `notebooks/<initiales>_<sujet>.ipynb`, un par personne ; le code réutilisable va dans `src/`.
- `dataset/`, `artifacts/`, `submissions/` ne sont pas versionnés.
- Environnement : `.venv` (Python 3.12).
