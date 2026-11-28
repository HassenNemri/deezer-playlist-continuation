"""Source de candidats : similarité entre embeddings (déquantifiés) des morceaux fournis et du catalogue.

Contrat commun :
    generate(inputs, k) -> DataFrame[playlist_id, track_id, score]
- inputs : DataFrame[playlist_id (str), title (str), tracks (list[str])].
- Le track_id renvoyé ne doit JAMAIS être un morceau déjà fourni dans la playlist.
- Au plus k lignes par playlist ; score plus élevé = plus pertinent.
- Ids en str. Ne jamais utiliser les playlists de validation pour construire la source.
"""
import pandas as pd


def generate(inputs: pd.DataFrame, k: int) -> pd.DataFrame:
    raise NotImplementedError
