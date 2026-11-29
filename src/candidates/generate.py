"""Évaluation et soumission RRF à partir des sept sources du projet."""
from __future__ import annotations

import argparse
import gc
from collections import defaultdict
from hashlib import sha256
from importlib import import_module
import json
from itertools import chain
from pathlib import Path
from math import fsum
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config
from src.data_io import ReferencePlaylists, load_inputs, parquet_parts
from src.candidates.fuse import add_ranks
from src.evaluate import K, harmonic_mean, identifier, predictions
from src.score import IDCG, WEIGHTS, load_valid, score_by_scenario
from src.submit import fill_to_50, write_submission, check_submission


# Version rapide : ALS retiré (coûteux et réglage peu adapté) ; on pourra le rajouter plus tard.
SOURCES = ("popularity", "artist", "title", "playlist_knn", "embeddings", "cooc")
# "rank" : playlists d'entraînement du ranker (exclues de la référence comme la validation).
SPLITS = ("valid", "test", "rank")
BUDGET = 1000
WORK = config.ARTIFACTS_DIR / "rrf"


def _request_key(inputs: pd.DataFrame) -> bytes:
    digest = sha256()
    for pid, title, tracks in inputs[["playlist_id", "title", "tracks"]].itertuples(index=False, name=None):
        digest.update(json.dumps([pid, title, list(tracks)], ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest().encode()


def _source_key(name: str) -> bytes:
    digest = sha256(f"rrf-source-v1:{name}:{BUDGET}".encode())
    implementation = config.ROOT / "src" / "candidates"
    dependencies = ["playlist_knn"] if name != "playlist_knn" else []
    for source_name in [name, *dependencies]:
        digest.update((implementation / f"{source_name}.py").read_bytes())
    if name in ("artist", "embeddings"):
        for path in parquet_parts(config.TRACKS_GLOB):
            stat = path.stat()
            digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest().encode()


def _keys(name, split, request_key, source_key, reference):
    return {b"reference": reference.signature, b"candidate_split": split.encode(),
            b"source": name.encode(), b"source_key": source_key, b"queries": request_key,
            b"k": str(BUDGET).encode()}


def _matches(path, expected):
    if not path.is_file():
        return False
    schema = pq.read_schema(path)
    metadata = schema.metadata or {}
    return set(("playlist_id", "track_id", "score", "rank")) <= set(schema.names) and all(
        metadata.get(key) == value for key, value in expected.items()
    )


def _write(frame, path, metadata):
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.sort_by([("playlist_id", "ascending"), ("rank", "ascending")])
    temp = path.with_suffix(".partial")
    pq.write_table(table.replace_schema_metadata({**metadata, b"ordered": b"playlist_id,rank"}), temp)
    temp.replace(path)


def _recommend(module, name, requests, reference):
    if name not in {"artist", "embeddings", "popularity"}:
        return module.generate(requests, k=BUDGET, reference=reference)

    # Les jointures sur le catalogue peuvent saturer la mémoire de cette machine.
    # Les réglages sont locaux à cette campagne et ne changent pas les statistiques.
    connect = duckdb.connect
    settings = {"threads": "2", "memory_limit": "1536MB",
                "temp_directory": str(WORK / "duckdb_spill"),
                "max_temp_directory_size": "20GB"}
    WORK.mkdir(parents=True, exist_ok=True)

    def bounded_connect(*args, **kwargs):
        kwargs["config"] = {**settings, **kwargs.get("config", {})}
        return connect(*args, **kwargs)

    with patch.object(duckdb, "connect", bounded_connect):
        return module.generate(requests, k=BUDGET, reference=reference)


def _generate_candidates(sources, inputs, reference):
    config.CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    request_keys = {split: _request_key(frame) for split, frame in inputs.items()}
    for name in sources:
        source_key = _source_key(name)
        paths = {split: config.CANDIDATES_DIR / f"{name}_{split}_{BUDGET}.parquet" for split in SPLITS}
        keys = {split: _keys(name, split, request_keys[split], source_key, reference) for split in SPLITS}
        missing = [split for split in SPLITS if not _matches(paths[split], keys[split])]
        if not missing:
            print(f"{name}: caches valid/test réutilisés", flush=True)
            continue
        print(f"{name}: génération de {', '.join(missing)}", flush=True)
        module = import_module(f"src.candidates.{name}")
        # Ne mélanger les lignes requêtes que pour partager le fit ou l'index. La
        # référence est indépendante et les deux sorties sont écrites séparément.
        requests = pd.concat([inputs[split] for split in missing], ignore_index=True)
        if not requests["playlist_id"].is_unique:
            raise ValueError("Les identifiants des requêtes doivent être uniques entre les splits.")
        candidates = _recommend(module, name, requests, reference)
        if "rank" not in candidates:
            candidates = add_ranks(candidates)
        for split in missing:
            candidates_split = candidates.loc[candidates["playlist_id"].isin(inputs[split]["playlist_id"])]
            _write(candidates_split, paths[split], keys[split])
            print(f"{paths[split].name}: {len(candidates_split):,} candidats", flush=True)
        del candidates, candidates_split, requests
        gc.collect()


UNION_SCHEMA = pa.schema([
    ("playlist_id", pa.string()), ("track_id", pa.string()),
    ("contributions", pa.list_(pa.struct([
        ("source", pa.string()), ("rank", pa.int32()), ("score", pa.float64()),
    ]))),
])


def _source_path(name, split, inputs, reference):
    path = config.CANDIDATES_DIR / f"{name}_{split}_{BUDGET}.parquet"
    expected = _keys(name, split, _request_key(inputs), _source_key(name), reference)
    if not _matches(path, expected):
        raise ValueError(f"Cache absent ou incompatible : {path}")
    schema = pq.read_schema(path)
    if (schema.metadata or {}).get(b"ordered") != b"playlist_id,rank":
        # Migration de l'ordre physique uniquement : le générateur n'est pas relancé.
        _write(pq.read_table(path).to_pandas(), path, expected)
    return path


def _parquet_groups(path, columns):
    from itertools import groupby

    batches = pq.ParquetFile(path).iter_batches(columns=columns, batch_size=16_384)
    rows = chain.from_iterable(zip(*(column.to_pylist() for column in batch.columns)) for batch in batches)
    for pid, group in groupby(rows, key=lambda row: row[0]):
        yield pid, [row[1:] for row in group]


def _record(acc, label, scenario, values):
    for group in (scenario, "ALL"):
        entry = acc[label, group]
        entry[0] += 1
        entry[1:] += values


def _metric_rows(acc, names):
    rows = []
    for (label, scenario), values in acc.items():
        rows.append({"method": label, "scenario": scenario, "playlists": int(values[0]),
                     **dict(zip(names, values[1:] / values[0]))})
    return rows


def _union(inputs, split, reference, valid=None):
    files = {name: _source_path(name, split, inputs, reference) for name in SOURCES}
    iterators = {name: _parquet_groups(path, ["playlist_id", "track_id", "rank", "score"])
                 for name, path in files.items()}
    heads = {name: next(iterator, None) for name, iterator in iterators.items()}
    individual = defaultdict(lambda: np.zeros(5, dtype=np.float64))
    oracle = defaultdict(lambda: np.zeros(5, dtype=np.float64))
    path = WORK / f"union_{split}.parquet"
    temp = path.with_suffix(".partial")
    schema = UNION_SCHEMA.with_metadata({
        b"reference": reference.signature, b"candidate_split": split.encode(),
        b"k_per_source": str(BUDGET).encode(), b"queries": _request_key(inputs),
    })
    buffered = []
    try:
        with pq.ParquetWriter(temp, schema) as writer:
            for pid, tracks, scenario in inputs.sort_values("playlist_id")[[
                "playlist_id", "tracks", "scenario"
            ]].itertuples(index=False, name=None):
                seen = set(tracks)
                target = valid.targets[pid] if valid is not None else set()
                provenance = defaultdict(list)
                for name in SOURCES:
                    source_rows = []
                    head = heads[name]
                    if head is not None and head[0] < pid:
                        raise ValueError(f"{name}: identifiant inconnu {head[0]}")
                    if head is not None and head[0] == pid:
                        picked = set(seen)
                        for track, rank, value in head[1]:
                            if track not in picked:
                                picked.add(track)
                                source_rows.append(track)
                                provenance[track].append((name, rank, value))
                        heads[name] = next(iterators[name], None)
                    if valid is not None:
                        flags = np.fromiter((t in target for t in source_rows), dtype=bool, count=len(source_rows))
                        h50 = flags[:K]
                        _record(individual, name, scenario, (
                            h50.sum() / len(target),
                            flags[:500].sum() / len(target),
                            flags.sum() / len(target),
                            float(h50 @ WEIGHTS[:len(h50)]) / IDCG[min(K, len(target))],
                        ))
                if valid is not None:
                    hits = sum(t in target for t in provenance)
                    best = min(hits, K)
                    _record(oracle, "union", scenario, (
                        len(provenance), hits / len(target), best / len(target),
                        IDCG[best] / IDCG[min(K, len(target))] if best else 0.0,
                    ))
                buffered.extend({"playlist_id": pid, "track_id": track, "contributions": [
                    {"source": source, "rank": rank, "score": value}
                    for source, rank, value in rows
                ]} for track, rows in provenance.items())
                if len(buffered) >= 65_536:
                    writer.write_table(pa.Table.from_pylist(buffered, schema=schema))
                    buffered.clear()
            if any(head is not None for head in heads.values()):
                raise ValueError(f"{split}: au moins une source contient une playlist inconnue.")
            if buffered:
                writer.write_table(pa.Table.from_pylist(buffered, schema=schema))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    single = _metric_rows(individual, ("recall@50", "recall@500", "recall@1000", "ndcg@50"))
    for row in single:
        row["score"] = harmonic_mean(row["ndcg@50"], row["recall@50"])
    upper = _metric_rows(oracle, ("mean_unique", "union_recall", "oracle_recall@50", "oracle_ndcg@50"))
    return path, single, upper


def _configurations(single):
    by_scenario = defaultdict(dict)
    for row in single:
        by_scenario[row["scenario"]][row["method"]] = row["score"]
    scenarios = list(config.SCENARIOS)
    equal = {s: dict.fromkeys(SOURCES, 1.0) for s in scenarios}
    reduced = {s: {**equal[s], "popularity": 0.1 if s == "title_only" else 0.05} for s in scenarios}
    learned = {}
    for s in scenarios:
        scores = by_scenario[s]
        strongest = max(scores.values(), default=0.0) or 1.0
        learned[s] = {name: max(0.05, scores.get(name, 0.0) / strongest) for name in SOURCES}
        learned[s]["popularity"] = min(learned[s]["popularity"], 0.15)
    dominant = {s: {name: weight ** 2 for name, weight in w.items()} for s, w in learned.items()}
    return {"equal": equal, "reduced_popularity": reduced,
            "scenario_strength": learned, "scenario_dominant": dominant}


def _rank_configurations(path, inputs, configurations, popular):
    from heapq import nsmallest

    output = {name: [] for name in configurations}
    scenarios = inputs.set_index("playlist_id")["scenario"].to_dict()
    for pid, candidates in _parquet_groups(path, ["playlist_id", "track_id", "contributions"]):
        for name, by_scenario in configurations.items():
            weights = by_scenario[scenarios[pid]]
            scored = ((track, fsum(weights[c["source"]] / (config.RRF_K + c["rank"])
                                   for c in contributions)) for track, contributions in candidates)
            top = nsmallest(K, scored, key=lambda row: (-row[1], row[0]))
            output[name].extend((pid, track, score) for track, score in top if score > 0)
    return {
        name: fill_to_50(pd.DataFrame(rows, columns=["playlist_id", "track_id", "score"]), inputs, popular)
        for name, rows in output.items()
    }


def _popular(reference):
    from src.candidates.popularity import top_tracks
    return top_tracks(reference=reference)["track_id"].tolist()


def _evaluate(inputs, reference):
    WORK.mkdir(parents=True, exist_ok=True)
    valid = load_valid()
    path, single, upper = _union(inputs, "valid", reference, valid)
    configurations = _configurations(single)
    hybrid = []
    for name, frame in _rank_configurations(path, inputs, configurations, _popular(reference)).items():
        table = score_by_scenario(frame, valid)
        for scenario, metrics in table.iterrows():
            hybrid.append({"method": name, "scenario": scenario, **metrics.to_dict()})
    winner = max((r for r in hybrid if r["scenario"] == "ALL"), key=lambda r: r["score"])["method"]
    report = {"reference": reference.signature.decode(), "queries": _request_key(inputs).decode(),
              "sources": {s: _source_key(s).decode() for s in SOURCES}, "budget": BUDGET, "c": config.RRF_K,
              "individual": single, "union": upper, "rrf": hybrid, "winner": winner,
              "weights": configurations}
    (WORK / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    for tag in ("individual", "union", "rrf"):
        table = pd.DataFrame(report[tag])
        print(tag, table.sort_values(["scenario", "method"]).to_string(index=False), sep="\n", flush=True)
    print(f"Configuration retenue : {winner}", flush=True)


def _submit(inputs, reference):
    report = json.loads((WORK / "validation.json").read_text(encoding="utf8"))
    if (report["reference"].encode() != reference.signature or report["c"] != config.RRF_K
            or report["budget"] != BUDGET or report["queries"].encode() != _request_key(load_inputs("valid"))
            or report["sources"] != {s: _source_key(s).decode() for s in SOURCES}):
        raise ValueError("Le rapport de sélection doit être régénéré pour cette référence.")
    from src.config import N_TEST_PLAYLISTS, TEST_GLOB

    evaluated = set(inputs["playlist_id"])
    test_parts = parquet_parts(TEST_GLOB)
    controls = [p for p in test_parts[0].parent.glob("*controls*.parquet") if p not in test_parts]
    control_ids = {pid for path in controls for pid in pq.read_table(
        path, columns=["playlist_id"]
    )["playlist_id"].to_pylist()}
    if len(inputs) != N_TEST_PLAYLISTS or len(evaluated) != N_TEST_PLAYLISTS or evaluated & control_ids:
        raise ValueError("Les IDs évalués du test ne sont pas disjoints des contrôles, ou leur nombre est incorrect.")
    union_path, _, _ = _union(inputs, "test", reference)
    winner = report["winner"]
    frame = _rank_configurations(union_path, inputs, {winner: report["weights"][winner]}, _popular(reference))[winner]
    path = config.SUBMISSIONS_DIR / "submission_rrf.csv"
    write_submission(frame, path, inputs, n_playlists=N_TEST_PLAYLISTS)
    check_submission(path, inputs)
    predictions(path, {pid: (set(tracks),) for pid, tracks in inputs[["playlist_id", "tracks"]].itertuples(
        index=False, name=None
    )})
    for pid in evaluated:
        identifier(pid)
    print(f"{path} : {len(frame):,} lignes, {len(evaluated):,} playlists, "
          f"{len(control_ids)} IDs de contrôle exclus, check_submission et evaluate.predictions OK.", flush=True)


def _rank_pool(inputs, reference):
    """Pool d'entraînement du ranker : union_rank.parquet + mesures par source sur rank.

    Les mesures servent de contrôle anti-fuite : les sources ne voient ni rank ni valid,
    donc leur recall sur rank doit être proche de celui mesuré sur valid.
    """
    from src.config import RANK_INPUTS_PATH, RANK_TARGETS_PATH

    WORK.mkdir(parents=True, exist_ok=True)
    rank_truth = load_valid(RANK_INPUTS_PATH, RANK_TARGETS_PATH)
    _, single, upper = _union(inputs, "rank", reference, rank_truth)
    report = {"reference": reference.signature.decode(), "budget": BUDGET,
              "individual": single, "union": upper}
    (WORK / "rank.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    for tag in ("individual", "union"):
        table = pd.DataFrame(report[tag])
        print(f"rank {tag}", table.sort_values(["scenario", "method"]).to_string(index=False), sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("generate", "evaluate", "submit", "pool", "all"),
                        default="all")
    parser.add_argument("--source", choices=SOURCES, action="append")
    args = parser.parse_args()
    reference = ReferencePlaylists()
    inputs = {split: load_inputs(split) for split in SPLITS}
    ids = [set(frame["playlist_id"]) for frame in inputs.values()]
    if any(a & b for i, a in enumerate(ids) for b in ids[i + 1:]):
        raise ValueError("Les splits valid, test et rank doivent être disjoints.")
    if not (ids[0] | ids[2]) <= reference.excluded:
        raise ValueError("Les playlists valid et rank doivent être exclues de la référence.")
    print(f"référence : {len(reference.excluded):,} playlists exclues ; "
          + ", ".join(f"{s} {len(f):,}" for s, f in inputs.items()), flush=True)
    if args.mode in ("generate", "all"):
        _generate_candidates(args.source or SOURCES, inputs, reference)
    if args.mode in ("evaluate", "all"):
        _evaluate(inputs["valid"], reference)
    if args.mode in ("submit", "all"):
        _submit(inputs["test"], reference)
    if args.mode in ("pool", "all"):
        _rank_pool(inputs["rank"], reference)


if __name__ == "__main__":
    main()
