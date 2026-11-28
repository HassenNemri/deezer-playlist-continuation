"""Sources de candidats. Chaque module expose :

    generate(inputs: DataFrame[playlist_id, title, tracks], k: int)
        -> DataFrame[playlist_id, track_id, score]

Contraintes communes : track_id jamais présent dans les tracks fournis de la playlist,
au plus k lignes par playlist, ids en str.
"""
