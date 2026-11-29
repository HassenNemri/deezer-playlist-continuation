"""Niveau 2 : comparer des variantes LambdaRank sur le même pool de candidats."""
from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config
from src.candidates import cooc, popularity
from src.data_io import ReferencePlaylists, load_inputs, write_candidate_export
from src.make_valid import scenario_quotas, split

OUTPUT = config.ARTIFACTS_DIR / "ranker_level2"


def rank_inputs(reference, size):
    """Tirer un lot du train, puis masquer ses morceaux selon les six scénarios."""
    rng = np.random.default_rng(config.SEED)
    quotas = scenario_quotas(size)
    slots = [scenario for scenario, n in quotas.items() for _ in range(n)]
    rng.shuffle(slots)
    with duckdb.connect(config={"threads": 3, "memory_limit": "1200MB"}) as db:
        reference.register(db)
        sample = db.execute("""
            SELECT playlist_id, title, tracks
            FROM reference_playlists
            WHERE md5_number_lower(playlist_id || ?) % 1000 < 30
            ORDER BY md5_number_lower(playlist_id || ?), playlist_id
        """, [f":rank-fit:{config.SEED}"]*2).fetchall()
    ordered = iter(sample)
    rows, targets = [], {}
    for scenario in slots:
        has_title, n_visible, _ = config.SCENARIOS[scenario]
        for pid, title, tracks in ordered:
            if len({t for t in tracks if t}) > n_visible and (not has_title or (title or "").strip()):
                break
        else:
            raise ValueError("Le tirage du train ne fournit pas assez de playlists éligibles.")
        shown, hidden = split(tracks, scenario, rng)
        rows.append((pid, title if has_title else "", shown, scenario))
        targets[pid] = set(hidden)
    return pd.DataFrame(rows, columns=["playlist_id", "title", "tracks", "scenario"]), targets


def prepare(size):
    official = load_inputs("valid")
    if len(official) != config.N_VALID:
        raise ValueError("La validation officielle doit contenir les 5 000 playlists prévues.")
    training, targets = rank_inputs(ReferencePlaylists(), size)
    reference = ReferencePlaylists(exclude_ids=training.playlist_id)
    combined = pd.concat([training, official], ignore_index=True)
    if not combined.playlist_id.is_unique or not set(combined.playlist_id) <= reference.excluded:
        raise ValueError("Découpage incompatible avec les exclusions du corpus de référence.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "rank_ids.txt").write_text("\n".join(sorted(training.playlist_id))+"\n", encoding="utf8")
    pool = popularity.top_tracks(config.N_CANDIDATES + popularity.MAX_SEEDS, reference=reference,
                                 cache_path=OUTPUT / "popular_tracks.parquet")
    print(f"{len(training)} playlists d’entraînement et {len(official)} de validation exclues des sources.", flush=True)
    for name, module in (("popularity", popularity), ("cooc", cooc)):
        path = OUTPUT / f"{name}.parquet"
        if path.is_file():
            metadata = pq.read_metadata(path).metadata or {}
            if metadata.get(b"reference") == reference.signature and metadata.get(b"candidate_split") == b"level2":
                print(f"Réutilisation de {path.name}.", flush=True)
                continue
        print(f"Construction des candidats {name} sur le train filtré.", flush=True)
        candidates = (popularity._generate_from_pool(combined, config.N_CANDIDATES, pool)
                      if name == "popularity" else module.generate(combined, reference=reference))
        temporary = path.with_suffix(".tmp")
        write_candidate_export(candidates, temporary, "level2", reference)
        temporary.replace(path)
        print(f"{name} : {len(candidates):,} lignes.", flush=True)
        del candidates
    return training, targets, official


def run(size, *, three_features=False):
    from lightgbm import LGBMRanker
    from threadpoolctl import threadpool_limits

    from src.evaluate import harmonic_mean
    from legacy.ranker_level2_features import EXTRA, MINIMAL, THREE, build_matrix
    from src.score import load_valid, per_playlist, score_by_scenario

    training, targets, official = prepare(size)
    valid = load_valid()
    if set(official.playlist_id) != valid.targets.keys():
        raise ValueError("Les cibles et la liste des playlists de validation diffèrent.")
    inputs = pd.concat([training, official], ignore_index=True)
    reference = ReferencePlaylists(exclude_ids=training.playlist_id) if three_features else None
    playlist_ids, track_ids, tracks, matrix, labels = build_matrix(OUTPUT, inputs, targets, reference=reference)
    fit = np.array([pid in targets for pid in playlist_ids])
    test_ids = np.asarray(playlist_ids)[~fit]
    k = config.N_CANDIDATES
    fit_x = matrix[fit].reshape(-1, matrix.shape[-1])
    test_x = matrix[~fit].reshape(-1, matrix.shape[-1])
    fit_y = labels[fit].ravel()
    n_positive = int(fit_y.sum())
    if not n_positive:
        raise ValueError("Aucun candidat positif dans le train du ranker.")
    print(f"{n_positive:,} candidats positifs pour entraîner le ranker.", flush=True)
    del matrix

    def prediction(order):
        return pd.DataFrame({
            "playlist_id": np.repeat(test_ids, config.K),
            "rank": np.tile(np.arange(1, config.K+1), len(test_ids)),
            "track_id": track_ids[np.take_along_axis(tracks[~fit], order, axis=1).ravel()],
        })

    order_rrf = np.tile(np.arange(config.K), (len(test_ids), 1))
    predictions = {"rrf": prediction(order_rrf)}
    all_columns = (*MINIMAL, *(THREE if three_features else (EXTRA,)))
    for feature in all_columns[len(MINIMAL):]:
        coverage = np.isfinite(test_x[:, all_columns.index(feature)]).mean()
        print(f"Couverture de {feature} en validation : {coverage:.2%} des candidats.", flush=True)
    if three_features:
        variants = (
            ("minimal_collab", (*MINIMAL, EXTRA)),
            ("collab_titre", (*MINIMAL, *THREE[:2])),
            ("collab_artiste", (*MINIMAL, EXTRA, THREE[2])),
            ("trois_features", all_columns),
        )
    else:
        variants = (("minimal", MINIMAL), ("minimal_collab", all_columns))
    prefix = "three_" if three_features else ""
    for name, columns in variants:
        indices = [all_columns.index(c) for c in columns]
        train_x = pd.DataFrame(fit_x[:, indices], columns=columns)
        valid_x = pd.DataFrame(test_x[:, indices], columns=columns)
        model = LGBMRanker(objective="lambdarank", n_estimators=120, learning_rate=.05,
                           num_leaves=31, min_child_samples=100, n_jobs=4,
                           lambdarank_truncation_level=config.K+3, deterministic=True,
                           force_col_wise=True, random_state=config.SEED, verbosity=-1)
        print(f"Entraînement LightGBM : {name}.", flush=True)
        with threadpool_limits(limits=4):
            model.fit(train_x, fit_y, group=np.full(fit.sum(), k), categorical_feature=["scenario"])
            scores = model.predict(valid_x).reshape(-1, k)
        order = np.argsort(-scores, axis=1, kind="stable")[:, :config.K]
        predictions[name] = prediction(order)
        model.booster_.save_model(str(OUTPUT / f"{prefix}{name}.txt"))

    tables = {}
    for name, pred in predictions.items():
        pred.to_parquet(OUTPUT / f"{prefix}pred_{name}.parquet", index=False)
        tables[name] = score_by_scenario(pred, valid)
    metrics = pd.concat(tables, names=["variante", "scenario"])
    metrics.to_csv(OUTPUT / f"{prefix}metrics.csv")
    print(metrics.to_string(float_format=lambda x: f"{x:.8f}"))

    rng = np.random.default_rng(config.SEED)
    baseline, variant = ("minimal_collab", "trois_features") if three_features else ("minimal", "minimal_collab")
    base = per_playlist(predictions[baseline], valid)[["ndcg", "recall"]].to_numpy()
    extra = per_playlist(predictions[variant], valid)[["ndcg", "recall"]].to_numpy()
    deltas = []
    for _ in range(50):
        draws = rng.integers(len(base), size=(100, len(base)))
        ref_means, extra_means = base[draws].mean(axis=1), extra[draws].mean(axis=1)
        deltas.extend(harmonic_mean(*x) - harmonic_mean(*y) for x, y in zip(extra_means, ref_means))
    bounds = np.quantile(deltas, [.025, .975])
    pd.DataFrame([bounds], columns=["borne_basse", "borne_haute"]).to_csv(OUTPUT / f"{prefix}ic_collab.csv", index=False)
    print(f"IC 95 % apparié du gain {variant} contre {baseline}, score harmonique", bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=config.N_VALID)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--three-features", action="store_true",
                        help="Comparer collab_profile, son ajout du titre ou de l’artiste, et les trois ensemble.")
    args = parser.parse_args()
    if args.train_size <= 0:
        parser.error("--train-size doit être positif.")
    if args.prepare_only:
        prepare(args.train_size)
    else:
        run(args.train_size, three_features=args.three_features)
