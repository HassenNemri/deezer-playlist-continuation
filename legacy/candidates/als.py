"""Candidats par factorisation ALS à feedback implicite.

Usage : python -m src.candidates.als --split both
Dépendance : implicit (backend CPU).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from src.candidates.playlist_knn import _interactions, ranked_candidates
from src.config import CANDIDATES_DIR, N_CANDIDATES, SEED
from src.data_io import ReferencePlaylists, load_inputs, write_candidate_export

FACTORS = 64
ITERATIONS = 15
REGULARIZATION = 0.01
QUERY_BATCH_SIZE = 64


def _fit(reference: ReferencePlaylists):
    try:
        from implicit.cpu.als import AlternatingLeastSquares
    except ImportError as exc:
        raise RuntimeError("La source ALS requiert implicit. Installe-le avec python -m pip install implicit.") from exc

    # X[u,i] = 1 si le morceau i figure dans la playlist u, 0 sinon.
    # _interactions déduplique les morceaux et ne voit que la référence filtrée.
    matrix, vocabulary = _interactions(reference)
    if not vocabulary:
        return None, vocabulary
    matrix = matrix.astype(np.float32)

    # ALS alterne entre U et V pour minimiser :
    # sum_ui c_ui * (p_ui - U[u] @ V[i])² + lambda * (||U||_F² + ||V||_F²).
    # p_ui est binaire. implicit utilise une confiance de 1 pour les entrées
    # absentes et les valeurs stockées pour les entrées présentes (alpha=1 ici).
    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(
            factors=FACTORS, iterations=ITERATIONS, regularization=REGULARIZATION,
            alpha=1.0, dtype=np.float32, random_state=SEED,
        )
        model.fit(matrix, show_progress=False)
    return model, vocabulary


def _recommend(model, vocabulary, inputs, k):
    if model is None:
        return ranked_candidates([])
    track_ids = list(vocabulary)
    queries = []
    for pid, tracks in inputs[["playlist_id", "tracks"]].itertuples(index=False, name=None):
        known = sorted({vocabulary[str(t)] for t in tracks if str(t) in vocabulary})
        if 0 < len(known) < len(track_ids):
            queries.append((str(pid), known))

    rows = []
    for start in range(0, len(queries), QUERY_BATCH_SIZE):
        batch = queries[start:start + QUERY_BATCH_SIZE]
        offsets = np.cumsum([0, *(len(known) for _, known in batch)], dtype=np.int32)
        columns = np.array([i for _, known in batch for i in known], dtype=np.int32)
        observed = csr_matrix(
            (np.ones(len(columns), dtype=np.float32), columns, offsets),
            shape=(len(batch), len(track_ids)),
        )
        # Pour une nouvelle playlist, V reste fixe. implicit résout le système
        # (V^T C V + lambda I) u = V^T C p à partir de sa seule ligne observée.
        # recommend sélectionne ensuite les meilleurs produits scalaires u @ V[i].
        with threadpool_limits(limits=1, user_api="blas"):
            item_ids, scores = model.recommend(
                np.arange(len(batch), dtype=np.int32), observed,
                N=min(k, len(track_ids)), filter_already_liked_items=True, recalculate_user=True,
            )
        padding_score = -np.finfo(scores.dtype).max
        for (pid, known), items, values in zip(batch, item_ids, scores):
            blocked = set(known)
            ranked = []
            for item, score in zip(items, values):
                # Le top-k peut contenir des entrées de remplissage si le catalogue
                # restant est trop petit. Filtrer aussi les doublons par sécurité.
                if not 0 <= item < len(track_ids) or item in blocked:
                    continue
                if np.isfinite(score) and score > padding_score:
                    blocked.add(item)
                    ranked.append((track_ids[item], float(score)))
            ranked.sort(key=lambda entry: (-entry[1], entry[0]))
            rows.extend((pid, track, score) for track, score in ranked)
    return ranked_candidates(rows)


def generate(inputs: pd.DataFrame, k: int = N_CANDIDATES, *,
             reference: ReferencePlaylists | None = None) -> pd.DataFrame:
    """Retourne au plus k candidats ALS distincts, avec score et rang."""
    if k <= 0 or inputs.empty or not any(len(tracks) for tracks in inputs["tracks"]):
        return ranked_candidates([])
    model, vocabulary = _fit(reference or ReferencePlaylists())
    return _recommend(model, vocabulary, inputs, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("valid", "test", "both"), default="valid")
    parser.add_argument("--k", type=int, default=N_CANDIDATES)
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k doit être strictement positif.")
    splits = ("valid", "test") if args.split == "both" else (args.split,)
    inputs = {split: load_inputs(split) for split in splits}
    reference = ReferencePlaylists()
    model, vocabulary = _fit(reference)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    for split in splits:
        candidates = _recommend(model, vocabulary, inputs[split], args.k)
        path = CANDIDATES_DIR / f"als_{split}.parquet"
        write_candidate_export(candidates, path, split, reference)
        print(f"{path.name} : {len(candidates):,} candidats")


if __name__ == "__main__":
    main()
