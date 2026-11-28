"""Ranker LightGBM LambdaRank.

À implémenter : entraînement sur des playlists d'entraînement (jamais celles de
artifacts/valid_ids.txt), group = playlist_id, label = 1 si le candidat est un morceau
masqué, features = scores/rangs des sources + features playlist/morceau.
Prédiction -> top 50 par playlist.
"""
