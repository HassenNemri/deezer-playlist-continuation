# Data Challenge Deezer — règles de l'équipe

Tâche : compléter chaque playlist avec 50 morceaux. Score = moyenne harmonique de NDCG@50 et Recall@50.
Pipeline : `candidates/*` → `fuse` → `ranker` → `postprocess` → `submit`.

## Règles

1. **Pas de fuite de validation.** Les playlists de validation (liste dans `artifacts/valid_ids.txt`) ne servent JAMAIS à construire popularité, co-occurrence, titres, item2vec ou ranker. Filtrer ces ids avant tout fit/comptage.
2. **Échantillon d'abord.** Toute nouvelle source est d'abord testée sur un échantillon (5 à 20 % des playlists), en surveillant temps et mémoire, avant un run complet.
3. **Évaluer chaque source seule.** Recall@500 par scénario et score@50 par scénario ; le résultat est ajouté à `experiments.csv`.
4. **Avant toute soumission :** `check_submission` (dans `src/submit.py`) doit passer.
5. **Une modification à la fois**, comparée à la meilleure version précédente sur la même validation.
6. **Ids toujours en chaîne de caractères** (`str`), jamais convertis en entiers (lire les CSV avec `dtype=str`).
7. **Expliquer en français**, garder les termes techniques en anglais (recall, ranker, embeddings, etc.).

## Conventions

- `src/evaluate.py` est la copie officielle : NE JAMAIS MODIFIER.
- Contrat des sources : `generate(inputs: DataFrame[playlist_id, title, tracks], k) -> DataFrame[playlist_id, track_id, score]`, jamais un morceau fourni, au plus k lignes par playlist.
- Constantes (SEED = 2026, K = 50, N_CANDIDATES = 500, proportions des scénarios) dans `src/config.py`, pas en dur.
- Lire les Parquet via `src/data_io.py` (DuckDB/PyArrow, colonnes et lignes ciblées), sans tout charger.
- Notebooks : `notebooks/<initiales>_<sujet>.ipynb`, un par personne ; le code réutilisable va dans `src/`.
- `dataset/`, `artifacts/`, `submissions/` ne sont pas versionnés.
- Environnement : `.venv` (Python 3.12).
