"""Voisins de playlists par cosinus sur les interactions binaires."""
from array import array
from collections import Counter
from heapq import nsmallest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.config import N_CANDIDATES
from src.data_io import ReferencePlaylists


def ranked_candidates(rows):
    result = pd.DataFrame.from_records(rows, columns=["playlist_id", "track_id", "score"])
    if result.empty:
        return result.astype({"playlist_id": "string", "track_id": "string", "score": "float64"}).assign(
            rank=pd.Series(dtype="int64")
        )
    result["rank"] = result.groupby("playlist_id", sort=False).cumcount() + 1
    return result


def best_tracks(scores, seen, k):
    return nsmallest(k, ((t, s) for t, s in scores.items() if t not in seen),
                     key=lambda item: (-item[1], item[0]))


def _interactions(reference):
    vocabulary = {}
    columns, offsets = array("i"), array("i", [0])
    for batch in reference.batches(["tracks"]):
        for tracks in batch["tracks"]:
            unique = dict.fromkeys(t for t in tracks if t)
            if unique:
                columns.extend(vocabulary.setdefault(t, len(vocabulary)) for t in unique)
                offsets.append(len(columns))
    matrix = csr_matrix(
        (np.ones(len(columns), dtype=bool), np.asarray(columns), np.asarray(offsets)),
        shape=(len(offsets) - 1, len(vocabulary)),
    )
    return matrix, vocabulary


def generate(inputs: pd.DataFrame, k: int = N_CANDIDATES, *, n_neighbors: int = 100,
             reference: ReferencePlaylists | None = None) -> pd.DataFrame:
    """Retourne au plus k candidats par playlist, avec score et rang."""
    if k <= 0 or n_neighbors <= 0 or inputs.empty or not any(len(t) for t in inputs["tracks"]):
        return ranked_candidates([])
    matrix, vocabulary = _interactions(reference or ReferencePlaylists())
    track_ids = list(vocabulary)
    postings = matrix.tocsc()
    inverse_norms = 1 / np.sqrt(np.diff(matrix.indptr))
    rows = []
    for pid, tracks in inputs[["playlist_id", "tracks"]].itertuples(index=False, name=None):
        seen = set(map(str, tracks))
        columns = sorted(vocabulary[t] for t in seen if t in vocabulary)
        if not columns:
            continue
        # Cosinus binaire : |Q ∩ P| / sqrt(|Q| * |P|).
        # Les morceaux de Q absents de l'index contribuent à |Q| seulement.
        shared = np.concatenate([
            postings.indices[postings.indptr[c]:postings.indptr[c + 1]] for c in columns
        ])
        neighbors, counts = np.unique(shared, return_counts=True)
        similarities = counts * inverse_norms[neighbors] / np.sqrt(len(seen))
        order = np.lexsort((neighbors, -similarities))[:n_neighbors]
        scores = Counter()
        # Score d'un morceau = somme des cosinus des voisins le contenant.
        for i in order:
            neighbor = neighbors[i]
            start, end = matrix.indptr[neighbor:neighbor + 2]
            for column in matrix.indices[start:end]:
                scores[track_ids[column]] += similarities[i]
        rows.extend((str(pid), t, s) for t, s in best_tracks(scores, seen, k))
    return ranked_candidates(rows)
