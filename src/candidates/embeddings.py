"""Source collaborative pour la fusion, sans repli par titre ou popularité.

Génération : python -m src.candidates.embeddings --split both
"""
from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from src.candidates.playlist_knn import ranked_candidates
from src.config import CANDIDATES_DIR, K, N_CANDIDATES, TRACKS_GLOB
from src.data_io import ReferencePlaylists, dequantize, load_inputs, parquet_parts, write_candidate_export

DECAY = 0.9


def _normalize_batch(batch: pa.RecordBatch) -> tuple[pa.Array, np.ndarray]:
    ids, codes, scales = batch.columns
    lengths = pc.list_value_length(codes).to_numpy()
    dimension = int(lengths[0])
    if not np.all(lengths == dimension):
        raise ValueError("Le catalogue contient des embeddings collaboratifs de dimensions différentes.")
    raw = pc.list_flatten(codes).to_numpy(zero_copy_only=False).reshape(-1, dimension)
    scale = scales.to_numpy(zero_copy_only=False)
    vectors = dequantize(raw, scale[:, None])
    norms = np.linalg.norm(vectors, axis=1)
    usable = np.isfinite(norms) & (norms > 0) & np.isfinite(scale) & (scale > 0)
    vectors = vectors[usable] / norms[usable, None]
    return ids.filter(pa.array(usable)), np.ascontiguousarray(vectors, dtype=np.float32)


def _build_index(reference: ReferencePlaylists, wanted: set[str]):
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("La source embeddings requiert faiss-cpu (voir requirements.txt).") from exc

    index = None
    catalog_ids = []
    seed_vectors = {}
    with duckdb.connect() as connection:
        reference.register(connection)
        connection.read_parquet([str(path) for path in parquet_parts(TRACKS_GLOB)]).create_view(
            "track_catalog"
        )
        # Seuls les morceaux rencontrés dans la référence peuvent entrer dans l'index.
        # DuckDB effectue la jointure avant l'envoi des vecteurs en lots à Python.
        vectors = connection.sql("""
            SELECT song_id, collaborative_embedding, collaborative_embedding_scale
            FROM track_catalog
            SEMI JOIN (
                SELECT unnest(list_distinct(tracks)) AS song_id FROM reference_playlists
            ) USING (song_id)
            WHERE song_id <> ''
              AND len(collaborative_embedding) > 0
              AND collaborative_embedding_scale IS NOT NULL
        """)
        for batch in vectors.fetch_record_batch(16_384):
            if not batch.num_rows:
                continue
            ids, normalized = _normalize_batch(batch)
            if index is not None and index.d != normalized.shape[1]:
                raise ValueError("Le catalogue contient des embeddings collaboratifs de dimensions différentes.")
            if not len(normalized):
                continue
            if index is None:
                index = faiss.IndexFlatIP(normalized.shape[1])
            index.add(normalized)
            catalog_ids.append(ids)
            for pos, song_id in enumerate(ids.to_pylist()):
                if song_id in wanted and song_id not in seed_vectors:
                    seed_vectors[song_id] = normalized[pos].copy()
    return index, pa.chunked_array(catalog_ids, type=pa.string()), seed_vectors


def _profile(tracks: list[str], vectors: dict[str, np.ndarray], decay: float) -> np.ndarray | None:
    # On retient la dernière position d'un morceau répété. Les morceaux sans vecteur
    # conservent leur position dans le calcul de la distance à la fin de la liste.
    positions = {track: pos for pos, track in enumerate(tracks)}
    known = [(pos, vectors[track]) for track, pos in positions.items() if track in vectors]
    if not known:
        return None
    weights = np.array([decay ** (len(tracks) - 1 - pos) for pos, _ in known], dtype=np.float32)
    profile = weights @ np.stack([vector for _, vector in known])
    norm = np.linalg.norm(profile)
    return profile / norm if norm > 0 else None


def _filter_matches(ids, similarities, seen, k):
    scores = {}
    for track, similarity in zip(ids, similarities):
        if track not in seen:
            scores[track] = max(scores.get(track, -np.inf), float(similarity))
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def _search(index, catalog_ids, queries, k):
    rows = []
    for start in range(0, len(queries), 64):
        batch = queries[start:start + 64]
        profiles = np.stack([profile for _, _, profile in batch])
        width = min(index.ntotal, k + max(len(seen) for _, seen, _ in batch))
        # Le produit scalaire de deux vecteurs normalisés vaut leur cosinus.
        similarities, positions = index.search(profiles, width)
        ids = catalog_ids.take(positions.ravel()).to_pylist()
        for row, (pid, seen, _) in enumerate(batch):
            best = _filter_matches(ids[row * width:(row + 1) * width], similarities[row], seen, k)
            # Si des song_id répétés dans le catalogue épuisent la marge, élargir la recherche.
            expanded = width
            while len(best) < k and expanded < index.ntotal:
                expanded = min(index.ntotal, expanded * 2)
                scores, matches = index.search(profiles[row:row + 1], expanded)
                best = _filter_matches(catalog_ids.take(matches[0]).to_pylist(), scores[0], seen, k)
            rows.extend((pid, track, score) for track, score in best)
    return ranked_candidates(rows)


def _queries(inputs):
    return [(str(pid), [str(track) for track in tracks])
            for pid, tracks in inputs[["playlist_id", "tracks"]].itertuples(index=False, name=None)]


def _generate(queries, k, decay, index_data):
    index, catalog_ids, vectors = index_data
    if index is None:
        return ranked_candidates([])
    profiles = []
    for pid, tracks in queries:
        if (profile := _profile(tracks, vectors, decay)) is not None:
            profiles.append((pid, set(tracks), profile))
    return _search(index, catalog_ids, profiles, k)


def generate(inputs: pd.DataFrame, k: int = N_CANDIDATES, *,
             reference: ReferencePlaylists | None = None, decay: float = DECAY) -> pd.DataFrame:
    """Retourne au plus k candidats distincts par playlist, avec cosinus et rang."""
    if not 0 < decay <= 1:
        raise ValueError("decay doit appartenir à ]0, 1].")
    if k <= 0 or inputs.empty:
        return ranked_candidates([])
    queries = _queries(inputs)
    wanted = {track for _, tracks in queries for track in tracks}
    if not wanted:
        return ranked_candidates([])
    return _generate(queries, k, decay, _build_index(reference or ReferencePlaylists(), wanted))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("valid", "test", "both"), default="valid")
    parser.add_argument("--k", type=int, default=N_CANDIDATES)
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k doit être strictement positif.")
    reference = ReferencePlaylists()
    splits = ("valid", "test") if args.split == "both" else (args.split,)
    queries = {split: _queries(load_inputs(split)) for split in splits}
    wanted = {track for rows in queries.values() for _, tracks in rows for track in tracks}
    index_data = _build_index(reference, wanted) if wanted else (None, None, {})
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    for split in splits:
        candidates = _generate(queries[split], args.k, DECAY, index_data)
        path = CANDIDATES_DIR / f"embeddings_{split}.parquet"
        write_candidate_export(candidates, path, split, reference)
        print(f"{path.name} : {len(candidates):,} candidats")
        if split == "valid":
            from src.score import candidates_recall, load_valid, score_by_scenario

            valid = load_valid()
            print(candidates_recall(candidates, valid, n=args.k).to_string())
            print(score_by_scenario(candidates.loc[candidates["rank"] <= K], valid, strict=False).to_string())


if __name__ == "__main__":
    main()
