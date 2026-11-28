"""Candidats issus des titres exacts et des titres voisins en TF-IDF."""
from collections import Counter
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.candidates.playlist_knn import best_tracks, ranked_candidates
from src.config import N_CANDIDATES
from src.data_io import ReferencePlaylists


def normalize_title(title):
    if not isinstance(title, str):
        return ""
    title = unicodedata.normalize("NFKD", title.casefold())
    title = "".join(c for c in title if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", title))


def _neighbors(titles, queries, n_neighbors):
    indices = {title: i for i, title in enumerate(titles)}
    spaces = []
    for options in (
        {"analyzer": "word", "ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+\b"},
        {"analyzer": "char_wb", "ngram_range": (2, 5)},
    ):
        vectorizer = TfidfVectorizer(dtype=np.float32, max_features=150_000, **options)
        indexed = vectorizer.fit_transform(titles)
        spaces.append((vectorizer.transform(queries), indexed.T.tocsr()))

    for row, query in enumerate(queries):
        # TF-IDF normalisé L2 : produit scalaire = cosinus.
        # Poids = moyenne des cosinus mot/caractère + 1 si le titre est exact.
        similarity = (spaces[0][0][row] @ spaces[0][1] + spaces[1][0][row] @ spaces[1][1]) * 0.5
        scores = dict(zip(similarity.indices, similarity.data))
        if query in indices:
            exact = indices[query]
            scores[exact] = scores.get(exact, 0) + 1
        yield query, [(titles[i], weight) for i, weight in best_tracks(scores, (), n_neighbors)]


def _reference_titles(reference, columns):
    for batch in reference.batches(["title", *columns]):
        for title, *extra in batch.itertuples(index=False, name=None):
            if normalized := normalize_title(title):
                yield normalized, extra


def generate(inputs: pd.DataFrame, k: int = N_CANDIDATES, *, n_neighbors: int = 32,
             reference: ReferencePlaylists | None = None) -> pd.DataFrame:
    """Classe les candidats par affinité au titre, même sans morceau fourni."""
    if k <= 0 or n_neighbors <= 0 or inputs.empty:
        return ranked_candidates([])
    titles = inputs["title"].map(normalize_title)
    queries = sorted(set(titles) - {""})
    if not queries:
        return ranked_candidates([])

    reference = reference or ReferencePlaylists()
    corpus = sorted({title for title, _ in _reference_titles(reference, [])})
    if not corpus:
        return ranked_candidates([])
    neighbors = dict(_neighbors(corpus, queries, n_neighbors))
    groups = {title: Counter() for matches in neighbors.values() for title, _ in matches}
    support = Counter()
    for title, (tracks,) in _reference_titles(reference, ["tracks"]):
        if title in groups and tracks:
            groups[title].update(set(t for t in tracks if t))
            support[title] += 1

    by_query = {}
    seed_margin = max(map(len, inputs["tracks"]))
    for query, matches in neighbors.items():
        scores = Counter()
        for title, similarity in matches:
            # Contribution = similarité × fréquence du morceau parmi les playlists de ce titre.
            if support[title]:
                weight = float(similarity) / support[title]
                for track, count in groups[title].items():
                    scores[track] += count * weight
        by_query[query] = best_tracks(scores, (), k + seed_margin)

    rows = []
    for pid, tracks, title in zip(inputs["playlist_id"], inputs["tracks"], titles):
        seen = set(map(str, tracks))
        eligible = [(t, s) for t, s in by_query.get(title, ()) if t not in seen]
        rows.extend((str(pid), t, s) for t, s in eligible[:k])
    return ranked_candidates(rows)
