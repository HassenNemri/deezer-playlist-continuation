"""Source de candidats : les morceaux les plus fréquents du train (hors validation).

Usage (depuis la racine du repo) :
    python -m src.candidates.popularity
-> artifacts/candidates/popularity_valid.parquet et popularity_test.parquet

Popularité = nombre de playlists de train contenant le morceau, en excluant les playlists
de artifacts/valid_ids.txt (règle 1). Ordre : fréquence décroissante, puis track_id croissant
(départage déterministe). La même liste sert pour valid et test.

Contrat commun :
    generate(inputs, k) -> DataFrame[playlist_id, track_id, score]
- inputs : DataFrame[playlist_id (str), title (str), tracks (list[str])].
- Le track_id renvoyé n'est JAMAIS un morceau déjà fourni dans la playlist.
- Exactement k lignes par playlist (au plus k en général) ; score = fréquence dans le train.
- Ids en str.
"""
from __future__ import annotations

import time

import duckdb
import numpy as np
import pandas as pd

from src.config import CANDIDATES_DIR, N_CANDIDATES, POPULAR_TRACKS_PATH, TRAIN_GLOB, VALID_IDS_PATH

MAX_SEEDS = 25  # nombre maximal de morceaux fournis par playlist dans le test


def top_tracks(n: int = N_CANDIDATES + MAX_SEEDS, refresh: bool = False) -> pd.DataFrame:
    """Les n morceaux les plus fréquents du train hors validation : DataFrame[track_id, count].

    Mis en cache dans artifacts/popular_tracks.parquet (recalculé si refresh ou si trop court).
    """
    if not refresh and POPULAR_TRACKS_PATH.exists():
        cached = pd.read_parquet(POPULAR_TRACKS_PATH)
        if len(cached) >= n:
            return cached.head(n).reset_index(drop=True)
    con = duckdb.connect()
    pop = con.execute(f"""
        SELECT t AS track_id, count(*) AS count
        FROM (SELECT playlist_id, unnest(tracks) AS t FROM read_parquet('{TRAIN_GLOB.as_posix()}'))
        WHERE playlist_id NOT IN (
            SELECT column0 FROM read_csv('{VALID_IDS_PATH.as_posix()}', header = false,
                                         columns = {{'column0': 'VARCHAR'}}))
        GROUP BY t
        ORDER BY count DESC, track_id
        LIMIT {max(n, 1000)}""").df()
    pop["track_id"] = pop["track_id"].astype(str)
    POPULAR_TRACKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pop.to_parquet(POPULAR_TRACKS_PATH, index=False)
    return pop.head(n).reset_index(drop=True)


def generate(inputs: pd.DataFrame, k: int = N_CANDIDATES) -> pd.DataFrame:
    """Pour chaque playlist : les k morceaux les plus populaires qui ne sont pas fournis."""
    pop = top_tracks(k + MAX_SEEDS)
    pids = inputs["playlist_id"].astype(str).to_numpy()
    # Produit cartésien playlists x (k + 25) morceaux populaires, dans l'ordre de popularité.
    cand = pd.DataFrame({
        "playlist_id": np.repeat(pids, len(pop)),
        "track_id": np.tile(pop["track_id"].to_numpy(), len(pids)),
        "score": np.tile(pop["count"].to_numpy(dtype=np.float64), len(pids)),
    })
    # Retire les morceaux fournis (anti-jointure sur (playlist_id, track_id)).
    seeds = inputs[["playlist_id", "tracks"]].explode("tracks").dropna()
    seeds = seeds.rename(columns={"tracks": "track_id"}).astype(str).assign(_seed=True)
    cand = cand.merge(seeds, on=["playlist_id", "track_id"], how="left")
    cand = cand[cand["_seed"].isna()].drop(columns="_seed")
    # Garde les k premiers par playlist (l'ordre de popularité est conservé).
    return cand.groupby("playlist_id", sort=False).head(k).reset_index(drop=True)


def main(k: int = N_CANDIDATES) -> None:
    from src.data_io import load_inputs

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    top_tracks(refresh=True)  # recalcule le cache à partir de valid_ids.txt actuel
    for split in ("valid", "test"):
        t0 = time.time()
        inputs = load_inputs(split)
        cand = generate(inputs, k)
        n_per = cand.groupby("playlist_id").size()
        assert n_per.max() <= k and cand["playlist_id"].nunique() == len(inputs)
        path = CANDIDATES_DIR / f"popularity_{split}.parquet"
        cand.to_parquet(path, index=False)
        print(f"{path.name} : {len(inputs):,} playlists, {len(cand):,} lignes ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
