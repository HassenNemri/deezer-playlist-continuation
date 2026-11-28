"""Source de candidats : co-occurrence morceau-morceau avec les tracks fournis.

Échantillon : python -m src.candidates.cooc --train-fraction 0.1
Validation complète : python -m src.candidates.cooc

Contrat commun :
    generate(inputs, k) -> DataFrame[playlist_id, track_id, score]
- inputs : DataFrame[playlist_id (str), title (str), tracks (list[str])].
- Le track_id renvoyé ne doit JAMAIS être un morceau déjà fourni dans la playlist.
- Au plus k lignes par playlist ; score plus élevé = plus pertinent.
- Ids en str. Ne jamais utiliser les playlists de validation pour construire la source.
"""
import argparse
from array import array
from collections import Counter
import heapq

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.config import CANDIDATES_DIR, K, N_CANDIDATES, SEED, TRAIN_GLOB
from src.data_io import iter_batches, load_valid_ids


def _incidence(train_fraction):
    excluded = load_valid_ids()
    rng = np.random.default_rng(SEED)
    paths = sorted(TRAIN_GLOB.parent.glob(TRAIN_GLOB.name))
    if not paths:
        raise FileNotFoundError(TRAIN_GLOB)

    track_indices = {}
    indices = array("i")
    offsets = array("i", [0])
    for path in paths:
        for batch in iter_batches(path, ["playlist_id", "tracks"], batch_size=8192):
            for pid, tracks in batch.itertuples(index=False, name=None):
                if pid in excluded or (train_fraction < 1 and rng.random() >= train_fraction):
                    continue
                unique = dict.fromkeys(tracks)
                if not unique:
                    continue
                indices.extend(track_indices.setdefault(track, len(track_indices)) for track in unique)
                offsets.append(len(indices))

    indptr = np.asarray(offsets)
    # Le produit de deux poids vaut 1 / longueur de la playlist.
    weights = np.repeat(1 / np.sqrt(np.diff(indptr).astype(np.float32)), np.diff(indptr))
    matrix = csr_matrix(
        (weights, np.asarray(indices), indptr),
        shape=(len(offsets) - 1, len(track_indices)),
    )
    return matrix, track_indices


def _neighbors(matrix, seeds, limit):
    by_track = matrix.T.tocsr()
    # Fréquence par playlist, lissée pour atténuer les paires trop rares.
    popularity = np.sqrt(np.diff(by_track.indptr).astype(np.float32) + 5)
    neighbors = {}
    for start in range(0, len(seeds), 32):
        block = seeds[start:start + 32]
        pairs = by_track[block] @ matrix
        for row, seed in enumerate(block):
            left, right = pairs.indptr[row:row + 2]
            tracks = pairs.indices[left:right]
            weights = pairs.data[left:right] / (popularity[seed] * popularity[tracks])
            weights[tracks == seed] = -np.inf
            # L'indice départage les égalités, y compris à la frontière du top-k.
            order = np.lexsort((tracks, -weights))[:limit]
            order = order[tracks[order] != seed]
            neighbors[seed] = (tracks[order], weights[order])
    return neighbors


def generate(
    inputs: pd.DataFrame, k: int = N_CANDIDATES, *, train_fraction: float = 1.0
) -> pd.DataFrame:
    """Somme les scores des voisins de chaque morceau fourni, hors morceaux fournis."""
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction doit appartenir à ]0, 1].")
    columns = ["playlist_id", "track_id", "score"]
    playlists = [
        (str(pid), {str(track) for track in tracks})
        for pid, tracks in inputs[["playlist_id", "tracks"]].itertuples(index=False, name=None)
    ]
    if k <= 0 or not any(tracks for _, tracks in playlists):
        return pd.DataFrame(columns=columns)

    matrix, track_indices = _incidence(train_fraction)
    track_ids = list(track_indices)
    playlists = [
        (pid, {track_indices[t] for t in tracks if t in track_indices})
        for pid, tracks in playlists
    ]
    seeds = sorted({seed for _, tracks in playlists for seed in tracks})
    if not seeds:
        return pd.DataFrame(columns=columns)
    # La marge permet de filtrer les autres seeds après sélection des voisins.
    neighbors = _neighbors(matrix, seeds, k + max(len(t) for _, t in playlists) - 1)
    del matrix
    rows = []
    for pid, provided in playlists:
        scores = Counter()
        for seed in sorted(provided):
            for track, weight in zip(*neighbors[seed]):
                if track not in provided:
                    scores[int(track)] += float(weight)
        best = heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], track_ids[item[0]]))
        rows.extend((pid, track_ids[track], weight) for track, weight in best)
    return pd.DataFrame(rows, columns=columns)


def main():
    from src.data_io import load_inputs

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--train-fraction", type=float, default=1.0)
    args = parser.parse_args()
    candidates = generate(load_inputs(args.split), train_fraction=args.train_fraction)
    suffix = "" if args.train_fraction == 1 else f"_sample_{args.train_fraction:g}"
    path = CANDIDATES_DIR / f"cooc_{args.split}{suffix}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(path, index=False)
    print(f"{path.name} : {len(candidates):,} candidats")

    if args.split == "valid":
        from src.score import candidates_recall, load_valid, score_by_scenario

        valid = load_valid()
        ranks = candidates.groupby("playlist_id", sort=False).cumcount() + 1
        predictions = candidates.assign(rank=ranks).loc[ranks <= K]
        print(candidates_recall(candidates, valid, n=N_CANDIDATES).to_string())
        print(score_by_scenario(predictions, valid, strict=False).to_string())


if __name__ == "__main__":
    main()
