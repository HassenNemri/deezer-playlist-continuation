"""Source de candidats : les morceaux les plus fréquents du train (hors validation).

Usage (depuis la racine du repo) :
    python -m src.candidates.popularity
-> artifacts/candidates/popularity_valid.parquet et popularity_test.parquet

Popularité = nombre de playlists de train contenant le morceau, en excluant les playlists
de artifacts/valid_ids.txt (règle 1). Ordre : fréquence décroissante, puis track_id croissant
(départage déterministe). La même liste sert pour valid et test.

Contrat commun :
    generate(inputs, k) -> DataFrame[playlist_id, track_id, score, rank]
- inputs : DataFrame[playlist_id (str), title (str), tracks (list[str])].
- Le track_id renvoyé n'est JAMAIS un morceau déjà fourni dans la playlist.
- Au plus k lignes par playlist ; score = fréquence dans le corpus de référence.
- Ids en str.
"""
from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.candidates.playlist_knn import ranked_candidates
from src.data_io import ReferencePlaylists, write_candidate_export
from src.config import CANDIDATES_DIR, N_CANDIDATES, POPULAR_TRACKS_PATH

MAX_SEEDS = 25  # nombre maximal de morceaux fournis par playlist dans le test


def top_tracks(n: int = N_CANDIDATES + MAX_SEEDS, refresh: bool = False, *,
               reference: ReferencePlaylists | None = None,
               cache_path: Path = POPULAR_TRACKS_PATH) -> pd.DataFrame:
    """Les n morceaux les plus fréquents du train hors validation : DataFrame[track_id, count].

    Le cache identifie les fichiers de référence et l'ensemble des exclusions.
    """
    reference = reference or ReferencePlaylists()
    key = reference.signature
    limit = max(n, 1000)
    # Lire la signature et les données depuis le même fichier ouvert.
    if not refresh and cache_path.is_file():
        with pq.ParquetFile(cache_path) as cached:
            metadata = cached.metadata.metadata or {}
            if metadata.get(b"reference") == key and n <= int(metadata.get(b"limit", b"0")):
                return cached.read().slice(0, n).to_pandas()
    with duckdb.connect() as con:
        reference.register(con)
        # f(t) = nombre de playlists de référence contenant t, une voix par playlist.
        pop = con.execute("""
            SELECT t AS track_id, count(*) AS count
            FROM (SELECT unnest(list_distinct(tracks)) AS t FROM reference_playlists)
            WHERE nullif(trim(t), '') IS NOT NULL
            GROUP BY t
            ORDER BY count DESC, track_id
            LIMIT ?
        """, [limit]).df()
    pop["track_id"] = pop["track_id"].astype(str)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(pop, preserve_index=False).replace_schema_metadata(
        {b"reference": key, b"limit": str(limit).encode()}
    )
    with NamedTemporaryFile(dir=cache_path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        pq.write_table(table, temporary)
        temporary.replace(cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    return pop.head(n).reset_index(drop=True)


def generate(inputs: pd.DataFrame, k: int = N_CANDIDATES, *, reference: ReferencePlaylists | None = None) -> pd.DataFrame:
    """Pour chaque playlist : les k morceaux les plus populaires qui ne sont pas fournis."""
    if k <= 0 or inputs.empty:
        return ranked_candidates([])
    pop = top_tracks(k + max(map(len, inputs["tracks"])), reference=reference)
    return _generate_from_pool(inputs, k, pop)


def _generate_from_pool(inputs, k, pop):
    ordered = list(pop.itertuples(index=False, name=None))
    rows = []
    for pid, tracks in inputs[["playlist_id", "tracks"]].itertuples(index=False, name=None):
        seen = set(map(str, tracks))
        start = len(rows)
        for track, count in ordered:
            if track not in seen:
                rows.append((str(pid), track, float(count)))
                if len(rows) - start == k:
                    break
    return ranked_candidates(rows)


def main(k: int = N_CANDIDATES) -> None:
    from src.data_io import load_inputs

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    reference = ReferencePlaylists()
    pop = top_tracks(k + MAX_SEEDS, refresh=True, reference=reference)
    for split in ("valid", "test"):
        t0 = time.time()
        inputs = load_inputs(split)
        cand = _generate_from_pool(inputs, k, pop)
        n_per = cand.groupby("playlist_id").size()
        assert n_per.max() <= k and cand["playlist_id"].nunique() == len(inputs)
        path = CANDIDATES_DIR / f"popularity_{split}.parquet"
        write_candidate_export(cand, path, split, reference)
        print(f"{path.name} : {len(inputs):,} playlists, {len(cand):,} lignes ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
