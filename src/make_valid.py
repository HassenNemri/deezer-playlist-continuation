"""Création du jeu de validation.

À implémenter :
- Tirer des playlists du train (seed = config.SEED) et leur appliquer les 6 scénarios
  de masquage selon config.SCENARIO_PROPORTIONS, pour imiter le test.
- Écrire artifacts/valid_ids.txt (un playlist_id par ligne, en str), les inputs de
  validation (playlist_id, title, tracks, scenario) et la vérité terrain.
- Ces playlists ne doivent JAMAIS servir à construire popularité, co-occurrence,
  titres, item2vec ou ranker (CLAUDE.md, règle 1).
"""
