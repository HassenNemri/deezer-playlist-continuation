"""Fusion des sources de candidats.

À implémenter : union des sorties de candidates/*.generate sur (playlist_id, track_id),
une colonne score + une colonne rang par source (NaN si absent), tronquée à
config.N_CANDIDATES par playlist. La sortie sert de features d'entrée au ranker.
"""
