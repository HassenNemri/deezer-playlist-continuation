"""Création du jeu de validation : 5 000 playlists d'entraînement qui imitent le test.

Usage (depuis la racine du repo) :
    python -m src.make_valid

Méthode (reproductible, seed = config.SEED) :
1. Les effectifs par scénario sont ceux du test (702/682/710/722/3500/684 sur 7000),
   ramenés à N_VALID par la méthode du plus grand reste (somme exacte = N_VALID).
2. On mélange les 1 M playlists de train (triées par playlist_id, puis permutation numpy)
   et la liste des « places » de scénarios. Pour chaque place, on prend la prochaine
   playlist du mélange. Une playlist est écartée si elle n'a pas strictement plus de
   morceaux distincts que de seeds, c'est-à-dire si elle n'aurait aucun morceau caché.
   Comme dans le test, chaque playlist a donc exactement le nombre de seeds du scénario.
3. Seeds : les n premiers morceaux distincts (ordre d'origine), ou 25 positions tirées au
   hasard sans remise (ordre d'origine conservé) pour title_random25. Sans titre -> title "".
4. Morceaux cachés = tous les autres morceaux distincts de la playlist.

Sorties :
- artifacts/valid_inputs.jsonl  : {playlist_id, title, tracks, scenario}  (tracks = seeds)
- artifacts/valid_targets.jsonl : {playlist_id, groundtruth}               (morceaux cachés)
- artifacts/valid_ids.txt       : un playlist_id par ligne

Ces playlists ne doivent JAMAIS servir à construire popularité, co-occurrence, titres,
item2vec ou ranker (CLAUDE.md, règle 1) : filtrer avec data_io.load_valid_ids().
"""
from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pyarrow as pa

from src.config import (
    ARTIFACTS_DIR, N_VALID, SCENARIO_TEST_COUNTS, SCENARIOS, SEED, TRAIN_GLOB,
    VALID_IDS_PATH, VALID_INPUTS_PATH, VALID_TARGETS_PATH, scenario_of,
)


def scenario_quotas(n: int = N_VALID) -> dict[str, int]:
    """Effectifs par scénario proportionnels au test, somme exacte = n (plus grand reste)."""
    total = sum(SCENARIO_TEST_COUNTS.values())
    raw = {s: c * n / total for s, c in SCENARIO_TEST_COUNTS.items()}
    quotas = {s: int(v) for s, v in raw.items()}
    for s in sorted(raw, key=lambda s: raw[s] - quotas[s], reverse=True)[: n - sum(quotas.values())]:
        quotas[s] += 1
    return quotas


def split(tracks: list[str], scenario: str, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Sépare les morceaux distincts d'une playlist en (seeds, cachés) selon le scénario."""
    unique = list(dict.fromkeys(str(t) for t in tracks if t))
    _, n, mode = SCENARIOS[scenario]
    if mode == "random":
        chosen = set(rng.choice(len(unique), size=n, replace=False).tolist())
        seeds = [t for i, t in enumerate(unique) if i in chosen]
        hidden = [t for i, t in enumerate(unique) if i not in chosen]
    else:
        seeds, hidden = unique[:n], unique[n:]
    return seeds, hidden


def build(n_valid: int = N_VALID, seed: int = SEED) -> None:
    t0 = time.time()
    con = duckdb.connect()
    src = f"read_parquet('{TRAIN_GLOB.as_posix()}')"
    meta = con.execute(
        f"SELECT playlist_id, len(list_distinct(tracks)) AS n_unique FROM {src} ORDER BY playlist_id"
    ).fetchnumpy()
    pids, n_unique = meta["playlist_id"].astype(str), meta["n_unique"]
    print(f"{len(pids):,} playlists de train lues ({time.time() - t0:.1f}s)")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pids))
    quotas = scenario_quotas(n_valid)
    slots = np.array([s for s, q in quotas.items() for _ in range(q)])
    rng.shuffle(slots)

    selected, skipped, pos = [], 0, 0
    for scenario in slots:
        need = SCENARIOS[scenario][1]
        while n_unique[order[pos]] <= need:  # aucun morceau caché possible -> écartée
            pos, skipped = pos + 1, skipped + 1
        selected.append((pids[order[pos]], scenario))
        pos += 1
    print(f"{len(selected):,} playlists retenues, {skipped:,} écartées (pas assez de morceaux)")

    con.register("sel", pa.table({"playlist_id": [p for p, _ in selected]}))
    rows = con.execute(
        f"SELECT p.playlist_id, p.title, p.tracks FROM {src} p JOIN sel USING (playlist_id)"
    ).fetchall()
    by_id = {str(pid): (title, tracks) for pid, title, tracks in rows}
    assert len(by_id) == len(selected)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(VALID_INPUTS_PATH, "w", encoding="utf-8", newline="\n") as fi, \
         open(VALID_TARGETS_PATH, "w", encoding="utf-8", newline="\n") as ft, \
         open(VALID_IDS_PATH, "w", encoding="utf-8", newline="\n") as fids:
        for pid, scenario in selected:
            title, tracks = by_id[pid]
            seeds, hidden = split(tracks, scenario, rng)
            title = (title or "") if SCENARIOS[scenario][0] else ""
            assert hidden and scenario_of(title, len(seeds)) == scenario
            fi.write(json.dumps({"playlist_id": pid, "title": title, "tracks": seeds,
                                 "scenario": scenario}, ensure_ascii=False) + "\n")
            ft.write(json.dumps({"playlist_id": pid, "groundtruth": hidden}, ensure_ascii=False) + "\n")
            fids.write(pid + "\n")

    counts = {s: int((slots == s).sum()) for s in quotas}
    print("Effectifs par scénario :", counts)
    print(f"Écrit {VALID_INPUTS_PATH.name}, {VALID_TARGETS_PATH.name}, {VALID_IDS_PATH.name} "
          f"({time.time() - t0:.1f}s)")


def make_rank_set(n_rank: int | None = None, seed: int | None = None) -> None:
    """Split "rank" pour entraîner le ranker : mêmes 6 scénarios, mêmes proportions
    (plus grand reste) et même règle d'exclusion des playlists trop courtes que la
    validation, mais tiré parmi les playlists de train HORS validation (seed 2027).

    Écrit artifacts/rank_inputs.jsonl, rank_targets.jsonl, rank_ids.txt, puis
    excluded_ids.txt = valid_ids ∪ rank_ids. La validation n'est pas modifiée.
    """
    from src.config import (EXCLUDED_IDS_PATH, N_RANK, RANK_IDS_PATH, RANK_INPUTS_PATH,
                            RANK_SEED, RANK_TARGETS_PATH)
    from src.data_io import load_valid_ids

    n_rank = N_RANK if n_rank is None else n_rank
    seed = RANK_SEED if seed is None else seed
    t0 = time.time()
    valid_ids = load_valid_ids()
    con = duckdb.connect()
    src = f"read_parquet('{TRAIN_GLOB.as_posix()}')"
    meta = con.execute(
        f"SELECT playlist_id, len(list_distinct(tracks)) AS n_unique FROM {src} ORDER BY playlist_id"
    ).fetchnumpy()
    pids, n_unique = meta["playlist_id"].astype(str), meta["n_unique"]
    allowed = np.array([pid not in valid_ids for pid in pids])
    pids, n_unique = pids[allowed], n_unique[allowed]
    print(f"{len(pids):,} playlists de train hors validation ({time.time() - t0:.1f}s)")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pids))
    quotas = scenario_quotas(n_rank)
    slots = np.array([s for s, q in quotas.items() for _ in range(q)])
    rng.shuffle(slots)

    selected, skipped, pos = [], 0, 0
    for scenario in slots:
        need = SCENARIOS[scenario][1]
        while n_unique[order[pos]] <= need:  # aucun morceau caché possible -> écartée
            pos, skipped = pos + 1, skipped + 1
        selected.append((pids[order[pos]], scenario))
        pos += 1
    print(f"{len(selected):,} playlists retenues, {skipped:,} écartées (pas assez de morceaux)")

    con.register("sel", pa.table({"playlist_id": [p for p, _ in selected]}))
    rows = con.execute(
        f"SELECT p.playlist_id, p.title, p.tracks FROM {src} p JOIN sel USING (playlist_id)"
    ).fetchall()
    by_id = {str(pid): (title, tracks) for pid, title, tracks in rows}
    assert len(by_id) == len(selected) and not (set(by_id) & valid_ids)

    with open(RANK_INPUTS_PATH, "w", encoding="utf-8", newline="\n") as fi, \
         open(RANK_TARGETS_PATH, "w", encoding="utf-8", newline="\n") as ft, \
         open(RANK_IDS_PATH, "w", encoding="utf-8", newline="\n") as fids:
        for pid, scenario in selected:
            title, tracks = by_id[pid]
            seeds, hidden = split(tracks, scenario, rng)
            title = (title or "") if SCENARIOS[scenario][0] else ""
            assert hidden and scenario_of(title, len(seeds)) == scenario
            fi.write(json.dumps({"playlist_id": pid, "title": title, "tracks": seeds,
                                 "scenario": scenario}, ensure_ascii=False) + "\n")
            ft.write(json.dumps({"playlist_id": pid, "groundtruth": hidden}, ensure_ascii=False) + "\n")
            fids.write(pid + "\n")
    excluded = sorted(valid_ids | set(by_id))
    with open(EXCLUDED_IDS_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(pid + "\n" for pid in excluded)

    counts = {s: int((slots == s).sum()) for s in quotas}
    print("Effectifs par scénario :", counts)
    print(f"Écrit {RANK_INPUTS_PATH.name}, {RANK_TARGETS_PATH.name}, {RANK_IDS_PATH.name}, "
          f"{EXCLUDED_IDS_PATH.name} ({len(excluded):,} ids) ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    import sys

    make_rank_set() if sys.argv[1:] == ["rank"] else build()
