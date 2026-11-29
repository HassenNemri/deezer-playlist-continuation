"""Candidats du catalogue des artistes représentés parmi les morceaux visibles."""
from collections import Counter, defaultdict

import duckdb
import pandas as pd
import pyarrow as pa

from src.candidates.playlist_knn import best_tracks, ranked_candidates
from src.config import N_CANDIDATES, TRACKS_GLOB
from src.data_io import ReferencePlaylists, parquet_parts


def _artist_statistics(seed_ids, reference, limit):
    with duckdb.connect() as connection:
        connection.read_parquet([str(p) for p in parquet_parts(TRACKS_GLOB)]).project(
            "song_id, artist_id"
        ).create_view("catalog")
        connection.register("seed_ids", pa.table({"song_id": sorted(seed_ids)}))
        seeds = dict(connection.execute("""
            SELECT song_id, min(artist_id) FROM catalog SEMI JOIN seed_ids USING (song_id)
            WHERE nullif(trim(artist_id), '') IS NOT NULL GROUP BY song_id
        """).fetchall())
        if not seeds:
            return seeds, {}

        connection.register("query_artists", pa.table({"artist_id": sorted(set(seeds.values()))}))
        reference.register(connection)
        # Fréquence = une présence par playlist. On limite la jointure aux artistes demandés.
        # Les occurrences (66 M lignes) sont d'abord filtrées sur les morceaux de ces artistes
        # puis comptées par morceau, AVANT la jointure : même résultat, mémoire bornée.
        connection.execute("""
            CREATE TEMP TABLE artist_catalog AS
            SELECT DISTINCT song_id, artist_id
            FROM catalog SEMI JOIN query_artists USING (artist_id)
            WHERE nullif(trim(song_id), '') IS NOT NULL
        """)
        rows = connection.execute("""
            WITH occurrences AS (
                SELECT unnest(list_distinct(tracks)) AS song_id FROM reference_playlists
            ), song_counts AS (
                SELECT song_id, count(*) AS frequency
                FROM occurrences SEMI JOIN artist_catalog USING (song_id)
                GROUP BY song_id
            ), frequencies AS (
                SELECT artist_id, song_id, frequency
                FROM song_counts JOIN artist_catalog USING (song_id)
            )
            SELECT artist_id, song_id,
                   frequency / sum(frequency) OVER (PARTITION BY artist_id) AS popularity
            FROM frequencies
            QUALIFY row_number() OVER (
                PARTITION BY artist_id ORDER BY frequency DESC, song_id
            ) <= ?
            ORDER BY artist_id, popularity DESC, song_id
        """, [limit]).fetchall()
    by_artist = defaultdict(list)
    for artist, track, popularity in rows:
        by_artist[artist].append((track, popularity))
    return seeds, by_artist


def generate(inputs: pd.DataFrame, k: int = N_CANDIDATES, *, reference: ReferencePlaylists | None = None) -> pd.DataFrame:
    """Score = somme sur les artistes visibles de leur poids × popularité intra-artiste."""
    if k <= 0 or inputs.empty:
        return ranked_candidates([])
    seeds = [set(map(str, tracks)) for tracks in inputs["tracks"]]
    seed_ids = set().union(*seeds)
    if not seed_ids:
        return ranked_candidates([])
    reference = reference or ReferencePlaylists()
    # La marge compense les morceaux visibles retirés. Une shortlist par artiste borne la RAM.
    artists, candidates = _artist_statistics(seed_ids, reference, k + max(map(len, seeds)))
    rows = []
    for pid, seen in zip(inputs["playlist_id"], seeds):
        counts = Counter(artists[t] for t in seen if t in artists)
        known = sum(counts.values())
        scores = Counter()
        for artist, count in sorted(counts.items()):
            # Poids artiste = nb de morceaux visibles de cet artiste / nb de visibles renseignés.
            for track, popularity in candidates.get(artist, ()):
                scores[track] += count / known * popularity
        rows.extend((str(pid), t, s) for t, s in best_tracks(scores, seen, k))
    return ranked_candidates(rows)
