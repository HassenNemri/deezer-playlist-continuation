"""Score playlist predictions on a labeled validation split, using only Python's standard library."""
import argparse
import csv
import json
from math import log2
from pathlib import Path

K = 50
RANKS = {str(rank) for rank in range(1, K + 1)}
METRIC_VERSION = "binary-macro-harmonic-at-50-v2"
WEIGHTS = [1 / log2(rank + 1) for rank in range(1, K + 1)]


class InvalidData(ValueError):
    pass


def identifier(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 128 or any(c.isspace() or ord(c) < 32 for c in value):
        raise InvalidData("Identifiant vide ou invalide.")
    return value


def track_set(row, names):
    for name in names:
        if name in row and row[name] is not None:
            tracks = row[name]
            if isinstance(tracks, str):
                try:
                    tracks = json.loads(tracks)
                except ValueError as error:
                    raise InvalidData("La colonne tracks doit contenir un tableau JSON.") from error
            if not isinstance(tracks, list) or len(tracks) > 5000:
                raise InvalidData("La colonne tracks doit contenir un tableau de titres.")
            return {identifier(track) for track in tracks}
    raise InvalidData("Colonne tracks manquante.")


def evaluation_data(input_rows, truth_rows):
    playlists = {}
    scenarios = {}
    for row in input_rows:
        if not isinstance(row, dict):
            raise InvalidData("Le test doit contenir des objets playlist.")
        key = identifier(row.get("playlist_id"))
        if key in playlists or len(playlists) >= 100_000:
            raise InvalidData("Identifiant playlist en double ou trop de playlists.")
        seeds = track_set(row, ("seed_tracks", "tracks"))
        playlists[key] = seeds
        scenarios[key] = (bool(str(row.get("title") or "").strip()), len(seeds))

    targets = {}
    for row in truth_rows:
        if not isinstance(row, dict):
            raise InvalidData("La vérité terrain doit contenir des objets playlist.")
        key = identifier(row.get("playlist_id"))
        if key in targets or key not in playlists:
            raise InvalidData("Vérité terrain et test désalignés ou identifiant en double.")
        targets[key] = track_set(row, ("groundtruth", "target_tracks", "tracks")) - playlists[key]
        if not targets[key]:
            raise InvalidData("Une playlist de la vérité terrain ne contient aucun titre caché.")

    if not playlists or playlists.keys() != targets.keys():
        raise InvalidData("Les deux jeux doivent couvrir exactement les mêmes playlists.")
    return playlists, targets, scenarios


def predictions(path, playlists, *, optional=None):
    expected = ("playlist_id", "rank", "track_id")
    rows = {}
    optional = optional or {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            if tuple(next(reader, [])) != expected:
                raise InvalidData("En-tête attendu : playlist_id,rank,track_id.")
            for values in reader:
                if not values:
                    continue
                if len(values) != 3:
                    raise InvalidData(f"Ligne {reader.line_num} : trois colonnes attendues.")
                key, rank, track = values
                if key not in playlists and key not in optional:
                    raise InvalidData(f"Ligne {reader.line_num} : playlist inconnue.")
                if rank not in RANKS:
                    raise InvalidData(f"Ligne {reader.line_num} : rank doit être compris entre 1 et 50.")
                rank = int(rank)
                track = identifier(track)
                seed = playlists[key][0] if key in playlists else optional[key]
                if track in seed:
                    raise InvalidData(f"Ligne {reader.line_num} : un morceau de départ est proposé.")
                ranks = rows.setdefault(key, {})
                if rank in ranks:
                    raise InvalidData(f"Ligne {reader.line_num} : rang dupliqué.")
                ranks[rank] = track
    except (UnicodeError, csv.Error) as error:
        raise InvalidData("CSV invalide. Utilisez un fichier UTF-8 séparé par des virgules.") from error
    if not playlists.keys() <= rows.keys():
        raise InvalidData("Le CSV doit contenir toutes les playlists du test.")
    for ranks in rows.values():
        if len(ranks) != K or len(set(ranks.values())) != K:
            raise InvalidData("Chaque playlist doit avoir 50 morceaux distincts et 50 rangs.")
    return rows


def score_predictions(submission, playlists, *, private_only=False, optional=None, observations=None):
    rows = predictions(submission, playlists, optional=optional)
    public_ndcg = public_recall = scored_ndcg = scored_recall = 0.0
    public_count = scored_count = 0
    for key, ranks in rows.items():
        if key not in playlists:
            if observations is not None: observations[key]=ranks
            continue
        _, target, public = playlists[key]
        hits = [rank for rank, track in ranks.items() if track in target]
        ndcg = sum(WEIGHTS[rank - 1] for rank in hits) / sum(WEIGHTS[:min(len(target), K)])
        recall = len(hits) / len(target)
        if not private_only or not public:
            scored_ndcg += ndcg
            scored_recall += recall
            scored_count += 1
        if public:
            public_ndcg += ndcg
            public_recall += recall
            public_count += 1
    public_scores = (public_ndcg / public_count, public_recall / public_count) if public_count else (None, None)
    return (*public_scores, scored_ndcg / scored_count, scored_recall / scored_count)


def harmonic_mean(ndcg, recall):
    return 2 * ndcg * recall / (ndcg + recall) if ndcg and recall else 0.0


def local_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        first = next((line for line in stream if line.strip()), "")
        if first.lstrip().startswith("["):
            stream.seek(0)
            yield from json.load(stream)
        else:
            if first.strip():
                yield json.loads(first)
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description="Validate and score a 50-track playlist submission on your validation set.")
    parser.add_argument("inputs", type=Path, help="Validation playlists with seed tracks, as JSON or JSONL.")
    parser.add_argument("targets", type=Path, help="Same playlists with hidden tracks, as JSON or JSONL.")
    parser.add_argument("predictions", type=Path, help="CSV with playlist_id,rank,track_id.")
    args = parser.parse_args()
    try:
        seeds, targets, _ = evaluation_data(local_rows(args.inputs), local_rows(args.targets))
        _, _, ndcg, recall = score_predictions(
            args.predictions, {key: (seeds[key], targets[key], False) for key in seeds}
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"metric": METRIC_VERSION, "playlists": len(seeds),
                      "score": round(harmonic_mean(ndcg, recall), 8),
                      "ndcg@50": round(ndcg, 8), "recall@50": round(recall, 8)}, indent=2))


if __name__ == "__main__":
    main()
