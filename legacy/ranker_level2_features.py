"""Matrice de features pour le ranker de niveau 2."""
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from src import config
from src.data_io import parquet_parts
from legacy.reranker_features import _dequantize, _emb_block, norm_title

MINIMAL = ("rrf", "rank_rrf", "rank_cooc", "score_cooc", "rank_popularity",
           "score_popularity", "scenario")
EXTRA = "collab_profile"
THREE = (EXTRA, "title_rate", "same_artist_frac")


def candidate_rows(db, directory, inputs):
    """Conserver les rangs et scores des sources avant de couper la RRF à 500."""
    for name in ("cooc", "popularity"):
        db.read_parquet(str(directory / f"{name}.parquet")).create_view(name)
    db.register("inputs", pa.Table.from_pandas(inputs, preserve_index=False))
    weights = pd.DataFrame([
        (s, config.fusion_weight(s, "cooc"), config.fusion_weight(s, "popularity"))
        for s in config.SCENARIOS
    ], columns=["scenario", "w_cooc", "w_popularity"])
    db.register("weights", pa.Table.from_pandas(weights, preserve_index=False))
    db.execute("""
        CREATE TABLE candidats AS
        WITH c AS (
            SELECT playlist_id, track_id, score AS score_cooc,
                   row_number() OVER (PARTITION BY playlist_id ORDER BY score DESC, track_id) AS rank_cooc
            FROM cooc
        ), p AS (
            SELECT playlist_id, track_id, score AS score_popularity,
                   row_number() OVER (PARTITION BY playlist_id ORDER BY score DESC, track_id) AS rank_popularity
            FROM popularity
        ), f AS (
            SELECT playlist_id, track_id, rank_cooc, score_cooc, rank_popularity, score_popularity,
                   coalesce(w_cooc / (? + rank_cooc), 0) + coalesce(w_popularity / (? + rank_popularity), 0) AS rrf
            FROM c FULL JOIN p USING (playlist_id, track_id)
            JOIN inputs USING (playlist_id) JOIN weights USING (scenario)
        )
        SELECT *, row_number() OVER (
            PARTITION BY playlist_id ORDER BY rrf DESC,
            CASE WHEN rrf=0 THEN rank_popularity ELSE 0 END NULLS LAST, track_id
        ) AS rank_rrf
        FROM f WHERE rrf>0 OR rank_popularity IS NOT NULL
        QUALIFY rank_rrf<=?
    """, [config.RRF_K, config.RRF_K, config.N_CANDIDATES])
    db.execute("""
        CREATE TABLE catalogue AS
        SELECT track_id, row_number() OVER (ORDER BY track_id)-1 AS idx
        FROM (SELECT track_id FROM candidats UNION SELECT unnest(tracks) FROM inputs)
    """)


def embedding_subset(db, size):
    """Charger les embeddings des morceaux visibles et candidats, par lots."""
    fields = ["song_id", "artist_id", "collaborative_embedding", "collaborative_embedding_scale"]
    paths = [str(p) for p in parquet_parts(config.TRACKS_GLOB)]
    db.read_parquet(paths).project(",".join(fields)).create_view("metadata")
    batches = db.sql("""
        SELECT idx, collaborative_embedding, collaborative_embedding_scale
        FROM catalogue JOIN metadata ON song_id=track_id
        WHERE len(collaborative_embedding)>0 AND collaborative_embedding_scale IS NOT NULL
    """).to_arrow_reader(16384)
    vectors = None
    available = np.zeros(size, dtype=bool)
    for batch in batches:
        data = pl.from_arrow(batch)
        block, present = _dequantize(
            data["collaborative_embedding"], data["collaborative_embedding_scale"], data.height
        )
        if vectors is None:
            vectors = np.zeros((size, block.shape[1]), dtype=np.float32)
        if vectors.shape[1] != block.shape[1]:
            raise ValueError("Dimensions incompatibles dans les embeddings collaboratifs.")
        indices = data["idx"].to_numpy()
        vectors[indices] = block
        available[indices] = present
    if vectors is None:
        raise ValueError("Aucun embedding collaboratif disponible pour le niveau 2.")
    return vectors, available


def title_rates(db, reference):
    """Nombre de playlists de même titre contenant le morceau / support du titre."""
    reference.register(db)
    db.create_function("normalize_playlist_title", norm_title, ["VARCHAR"], "VARCHAR")
    db.execute("""
        CREATE TEMP TABLE titres AS
        SELECT playlist_id, normalize_playlist_title(title) AS titre FROM inputs
    """)
    db.execute("""
        CREATE TEMP TABLE titre_taux AS
        WITH requested AS (SELECT DISTINCT titre FROM titres WHERE titre <> ''),
        matching AS MATERIALIZED (
            SELECT titre, tracks FROM (
                SELECT normalize_playlist_title(title) AS titre, tracks FROM reference_playlists
            ) JOIN requested USING (titre)
        ), support AS (
            SELECT titre, count(*) AS n FROM matching GROUP BY titre HAVING count(*) >= 3
        ), requested_pairs AS (
            SELECT DISTINCT titre, track_id FROM titres JOIN candidats USING (playlist_id)
            JOIN support USING (titre)
        ), counts AS (
            SELECT titre, track_id, count(*) AS freq FROM (
                SELECT titre, unnest(list_distinct(tracks)) AS track_id FROM matching
                SEMI JOIN support USING (titre)
            ) SEMI JOIN requested_pairs USING (titre, track_id) GROUP BY ALL
        )
        SELECT titre, track_id, coalesce(freq, 0) / n AS taux
        FROM requested_pairs JOIN support USING (titre) LEFT JOIN counts USING (titre, track_id)
    """)


def artist_codes(db, size):
    artists = np.zeros(size, dtype=np.int32)
    found = db.sql("""
        SELECT idx, dense_rank() OVER (ORDER BY artist_id) AS artist
        FROM catalogue JOIN metadata ON song_id=track_id
        WHERE artist_id IS NOT NULL AND artist_id <> ''
    """).fetchnumpy()
    artists[found["idx"]] = found["artist"]
    return artists


def build_matrix(directory, inputs, training_targets, *, reference=None):
    playlist_ids = sorted(inputs.playlist_id)
    scenarios = inputs.set_index("playlist_id").scenario.to_dict()
    numbers = {s: i for i, s in enumerate(config.SCENARIOS)}
    visible = inputs.set_index("playlist_id").tracks.to_dict()
    k = config.N_CANDIDATES
    extra = THREE if reference is not None else (EXTRA,)
    features = np.empty((len(playlist_ids), k, len(MINIMAL)+len(extra)), dtype=np.float32)
    tracks = np.empty((len(playlist_ids), k), dtype=np.int32)
    labels = np.zeros((len(playlist_ids), k), dtype=np.int8)
    with TemporaryDirectory(dir=directory) as temp, duckdb.connect(
        str(Path(temp) / "ranking.duckdb"),
        config={"threads": 3, "memory_limit": "1600MB"}
    ) as db:
        candidate_rows(db, directory, inputs)
        ids = np.array([m for (m,) in db.sql("SELECT track_id FROM catalogue ORDER BY idx").fetchall()])
        index = {m: i for i, m in enumerate(ids)}
        print(f"Lecture des embeddings pour {len(ids):,} morceaux.", flush=True)
        embeddings, available = embedding_subset(db, len(ids))
        if reference is not None:
            print("Calcul de l’affinité au titre et des codes artiste.", flush=True)
            title_rates(db, reference)
            artists = artist_codes(db, len(ids))
            from_sql = """candidats JOIN catalogue USING(track_id) JOIN titres USING(playlist_id)
                          LEFT JOIN titre_taux USING(titre,track_id)"""
        else:
            from_sql = "candidats JOIN catalogue USING(track_id)"
        numeric = MINIMAL[:-1]
        fields = (*numeric, "idx", "taux") if reference is not None else (*numeric, "idx")
        lists = ", ".join(f"list({c} ORDER BY rank_rrf)" for c in fields)
        reader = db.sql(f"""SELECT playlist_id, {lists} FROM {from_sql}
                            GROUP BY playlist_id ORDER BY playlist_id""").to_arrow_reader(128)
        row = 0
        for batch in reader:
            for pid, *values in zip(*(c.to_pylist() for c in batch.columns)):
                cols, cand = values[:len(numeric)], values[len(numeric)]
                if pid != playlist_ids[row] or len(cand) != k or len(set(cand)) != k:
                    raise ValueError(f"Pool incomplet ou invalide pour {pid}.")
                seeds = np.array([index[m] for m in visible[pid]], dtype=int)
                if np.isin(cand, seeds).any():
                    raise ValueError(f"Un morceau visible figure parmi les candidats de {pid}.")
                tracks[row] = cand
                features[row, :, :len(numeric)] = np.array(cols, dtype=np.float32).T
                features[row, :, len(numeric)] = numbers[scenarios[pid]]
                weight = 0.9 ** np.arange(len(seeds)-1, -1, -1)
                block, _ = _emb_block(embeddings, available, seeds, cand, weight, "collab")
                features[row, :, len(MINIMAL)] = block[EXTRA]
                if reference is not None:
                    features[row, :, -2] = values[-1]
                    cand_artist = artists[cand]
                    affinity = np.full(k, np.nan, dtype=np.float32)
                    if np.any(artists[seeds]):
                        known = cand_artist != 0
                        affinity[known] = (cand_artist[known, None] == artists[seeds]).mean(axis=1)
                    features[row, :, -1] = affinity
                if pid in training_targets:
                    truth = training_targets[pid]
                    labels[row] = [ids[c] in truth for c in cand]
                row += 1
        if row != len(playlist_ids):
            raise ValueError("Il manque des playlists dans la matrice du ranker.")
    return playlist_ids, ids, tracks, features, labels
