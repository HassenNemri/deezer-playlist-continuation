"""Candidats issus des titres exacts et des titres voisins en TF-IDF.

Score d'un morceau t pour un titre de requête q :
    score(q, t) = somme sur les titres voisins v de q de  sim(q, v) × f(v, t) / n(v)
où f(v, t) = nombre de playlists de référence de titre v contenant t, et n(v) = nombre de
playlists de référence de titre v (non vides). Voisins : 32 meilleurs cosinus TF-IDF
(mots + caractères), +1 si le titre est exact.

Implémentation vectorisée (même résultat que la version en boucles Python) :
- les titres bruts distincts sont normalisés une seule fois ;
- DuckDB compte f(v, t) pour les seuls titres voisins utiles, avec des codes entiers ;
- scipy calcule S @ F par blocs de requêtes (S = sim / n, F = matrice titres × morceaux) ;
- le top se fait en numpy, départage (score décroissant, track_id croissant).
"""
import re
import unicodedata

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.candidates.playlist_knn import best_tracks, ranked_candidates
from src.config import ARTIFACTS_DIR, N_CANDIDATES
from src.data_io import ReferencePlaylists

# Borne sur le nombre d'entrées non nulles d'un bloc S @ F (mémoire ~ 12 octets / entrée).
BLOCK_NNZ = 20_000_000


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


def _connect():
    spill = ARTIFACTS_DIR / "duckdb_spill_title"
    spill.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(config={"memory_limit": "2GB", "temp_directory": str(spill),
                                  "preserve_insertion_order": False})


def _title_mapping(connection):
    """Titres bruts distincts de la référence -> titre normalisé (non vide)."""
    raw = [r[0] for r in connection.execute(
        "SELECT DISTINCT title FROM reference_playlists WHERE title IS NOT NULL").fetchall()]
    return [(r, n) for r, n in ((r, normalize_title(r)) for r in raw) if n]


def _title_tracks(connection, mapping, needed):
    """Matrice F (titres utiles × morceaux) des fréquences, support n(v), dictionnaire des morceaux.

    needed : {titre normalisé: ligne de F}. Les codes de morceaux suivent l'ordre des track_id.
    """
    pairs = [(raw, needed[norm]) for raw, norm in mapping if norm in needed]
    connection.register("title_map", pa.table({
        "raw": pa.array([p[0] for p in pairs], pa.string()),
        "code": pa.array([p[1] for p in pairs], pa.int32()),
    }))
    connection.execute("""
        CREATE TEMP TABLE matched AS
        SELECT m.code, p.tracks FROM reference_playlists p JOIN title_map m ON p.title = m.raw
    """)
    support = np.zeros(len(needed), dtype=np.float64)
    rows = connection.execute(
        "SELECT code, count(*) AS n FROM matched WHERE len(tracks) > 0 GROUP BY code").fetchnumpy()
    support[rows["code"]] = rows["n"]
    # Une voix par playlist : morceaux dédoublonnés, chaînes vides retirées.
    connection.execute("""
        CREATE TEMP TABLE freq AS
        SELECT code, track, count(*)::INTEGER AS n
        FROM (SELECT code, unnest(list_distinct(list_filter(tracks, lambda x: x <> ''))) AS track FROM matched)
        GROUP BY code, track
    """)
    connection.execute("DROP TABLE matched")
    connection.execute("""
        CREATE TEMP TABLE track_dict AS
        SELECT track, (row_number() OVER (ORDER BY track) - 1)::INTEGER AS tcode
        FROM (SELECT DISTINCT track FROM freq)
    """)
    # On ne dépend pas de l'ordre des lignes renvoyées : chaque track_id est replacé à son code.
    dictionary = connection.sql("SELECT tcode, track FROM track_dict").to_arrow_table()
    positions = np.argsort(dictionary["tcode"].to_numpy(), kind="stable")
    tracks = dictionary["track"].take(pa.array(positions)).combine_chunks()
    if not np.array_equal(dictionary["tcode"].to_numpy()[positions], np.arange(len(positions))):
        raise RuntimeError("Dictionnaire des morceaux incohérent (codes non contigus).")
    triples = connection.sql(
        "SELECT f.code, d.tcode, f.n FROM freq f JOIN track_dict d USING (track)").fetchnumpy()
    connection.execute("DROP TABLE freq")
    # Construction (ligne, colonne) -> CSR : indépendante de l'ordre des lignes renvoyées.
    F = csr_matrix((triples["n"].astype(np.float64), (triples["code"], triples["tcode"])),
                   shape=(len(needed), len(tracks)))
    del triples
    return F, support, tracks


def _top(row_tracks, row_scores, m):
    """Les m meilleurs (score décroissant, code de morceau croissant = track_id croissant)."""
    if len(row_scores) > m:
        threshold = np.partition(row_scores, len(row_scores) - m)[len(row_scores) - m]
        keep = row_scores >= threshold  # garde toutes les égalités à la frontière
        row_tracks, row_scores = row_tracks[keep], row_scores[keep]
    order = np.lexsort((row_tracks, -row_scores))[:m]
    return row_tracks[order], row_scores[order]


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
    with _connect() as connection:
        reference.register(connection)
        mapping = _title_mapping(connection)
        corpus = sorted({norm for _, norm in mapping})
        if not corpus:
            return ranked_candidates([])
        neighbors = dict(_neighbors(corpus, queries, n_neighbors))
        needed = {}
        for matches in neighbors.values():
            for title, _ in matches:
                needed.setdefault(title, len(needed))
        F, support, track_ids = _title_tracks(connection, mapping, needed)

    # S[q, v] = sim(q, v) / n(v), seulement pour les voisins ayant au moins une playlist.
    query_index = {q: i for i, q in enumerate(queries)}
    s_rows, s_cols, s_vals = [], [], []
    for query, matches in neighbors.items():
        for title, similarity in matches:
            code = needed[title]
            if support[code]:
                s_rows.append(query_index[query])
                s_cols.append(code)
                s_vals.append(float(similarity) / support[code])
    S = csr_matrix((s_vals, (s_rows, s_cols)), shape=(len(queries), len(needed)), dtype=np.float64)
    del neighbors, mapping

    m = k + max(map(len, inputs["tracks"]))
    row_cost = np.diff(F.indptr)
    bound = np.asarray([row_cost[S.indices[S.indptr[q]:S.indptr[q + 1]]].sum() for q in range(len(queries))])
    by_query = {}
    start = 0
    while start < len(queries):
        stop, cost = start + 1, bound[start]
        while stop < len(queries) and cost + bound[stop] <= BLOCK_NNZ:
            cost += bound[stop]
            stop += 1
        block = (S[start:stop] @ F).tocsr()
        for row in range(stop - start):
            left, right = block.indptr[row], block.indptr[row + 1]
            by_query[queries[start + row]] = _top(block.indices[left:right], block.data[left:right], m)
        del block
        start = stop

    # Filtre des morceaux fournis (codes), puis k premiers par playlist.
    seed_values = sorted({str(t) for tracks in inputs["tracks"] for t in tracks})
    positions = pc.index_in(pa.array(seed_values, pa.string()), value_set=track_ids)
    seed_code = {s: c for s, c in zip(seed_values, positions.to_pylist()) if c is not None}
    empty = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64))
    pids, codes, scores, lengths = [], [], [], []
    for pid, tracks, title in zip(inputs["playlist_id"], inputs["tracks"], titles):
        row_tracks, row_scores = by_query.get(title, empty)
        blocked = [seed_code[s] for s in map(str, tracks) if s in seed_code]
        if blocked:
            keep = ~np.isin(row_tracks, blocked)
            row_tracks, row_scores = row_tracks[keep], row_scores[keep]
        row_tracks, row_scores = row_tracks[:k], row_scores[:k]
        if len(row_tracks):
            pids.append(str(pid))
            lengths.append(len(row_tracks))
            codes.append(row_tracks)
            scores.append(row_scores)
    if not pids:
        return ranked_candidates([])
    lengths = np.asarray(lengths)
    result = pd.DataFrame({
        "playlist_id": np.repeat(np.asarray(pids, dtype=object), lengths),
        "track_id": track_ids.take(pa.array(np.concatenate(codes), pa.int64())).to_pandas(),
        "score": np.concatenate(scores).astype(np.float64),
    })
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    result["rank"] = np.arange(len(result)) - starts + 1
    return result
