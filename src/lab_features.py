"""Features supplémentaires du banc (artifacts/lab/extra_<famille>_<split>.parquet).

    python -m src.lab_features matrix               # matrice playlists × morceaux de la RÉFÉRENCE
    python -m src.lab_features cooc SPLIT [--frac F]  # co-occurrence candidat × chaque seed

Sans fuite : la matrice vient de ReferencePlaylists() (train − valid − rank) ; les features
n'utilisent que les seeds visibles de la playlist et les candidats du pool.
Les lignes sont dans l'ordre exact de artifacts/rerank_bis/features_<split>.parquet.
"""
from __future__ import annotations

import argparse
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp

from src.data_io import ReferencePlaylists, load_inputs
from src.lab import OUT
from src.reranker_bis import OUT as BASE, check_reference, log

MATRIX = OUT / "ref_matrix.npz"


def build_matrix():
    """X[p, t] = 1 si la playlist de référence p contient le morceau t (codes = tracks.parquet)."""
    t0 = time.time()
    reference = check_reference()
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    rows, cols, n_pl = [], [], 0
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        reference.register(db)
        rel = db.sql("SELECT list_distinct(tracks) AS t FROM reference_playlists")
        for batch in rel.fetch_record_batch(100_000):
            lists = batch.column(0)
            parent = pc.list_parent_indices(lists).to_numpy()
            codes = pc.index_in(pc.list_flatten(lists), value_set=universe).to_numpy(zero_copy_only=False)
            ok = ~np.isnan(codes) if codes.dtype.kind == "f" else np.ones(len(codes), bool)
            if codes.dtype.kind == "f":
                codes = np.nan_to_num(codes, nan=-1)
            ok &= codes >= 0
            rows.append((parent[ok] + n_pl).astype(np.int32))
            cols.append(codes[ok].astype(np.int32))
            n_pl += batch.num_rows
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_pl, len(universe)))
    X.sum_duplicates()
    sp.save_npz(MATRIX, X, compressed=False)
    log(f"matrice de référence : {n_pl:,} playlists × {len(universe):,} morceaux, {X.nnz:,} présences "
        f"({time.time() - t0:.0f}s)")


COOC = ["co_raw_sum", "co_raw_max", "co_cos_mean", "co_cos_max", "co_cos_last", "co_cos_posw",
        "co_frac", "co_cond_mean", "co_cond_max", "co_lift_max"]


def build_cooc(split, frac=1.0):
    t0 = time.time()
    X = sp.load_npz(MATRIX).tocsr()
    Xt = X.T.tocsr()
    n_ref = X.shape[0]
    pop = np.diff(Xt.indptr).astype(np.float64)
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    feats = pq.read_table(BASE / f"features_{split}.parquet", columns=["playlist_id", "track_id"])
    cand = pc.index_in(feats["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    pids = feats["playlist_id"].to_numpy(zero_copy_only=False)
    pl, pl_ids = pd.factorize(pids)
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]
    if len(starts) - 1 != len(pl_ids):
        raise RuntimeError("features non groupées par playlist")
    inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
    seed_lists = [[str(t) for t in s] for s in inputs["tracks"]]
    flat = pc.index_in(pa.array([t for s in seed_lists for t in s], pa.string()), value_set=universe)
    flat = flat.to_numpy(zero_copy_only=False)
    offs = np.cumsum([0] + [len(s) for s in seed_lists])
    out = {c: np.full(len(cand), np.nan, np.float32) for c in COOC}
    lookup = np.full(X.shape[1], -1, np.int64)
    n_play = len(pl_ids) if frac >= 1 else int(len(pl_ids) * frac)
    for i in range(n_play):
        a, b = starts[i], starts[i + 1]
        raw = flat[offs[i]:offs[i + 1]]
        s = raw[~np.isnan(raw)].astype(np.int64) if raw.dtype.kind == "f" else raw.astype(np.int64)
        s = s[pop[s] > 0] if len(s) else s
        if not len(s):
            continue
        c = cand[a:b]
        R = (Xt[s] @ X).tocsr()           # |S| × morceaux : nb de playlists communes
        lookup[c] = np.arange(len(c))
        r_rows = np.repeat(np.arange(len(s)), np.diff(R.indptr))
        pos = lookup[R.indices]
        m = pos >= 0
        M = np.zeros((len(s), len(c)), np.float64)
        M[r_rows[m], pos[m]] = R.data[m]
        lookup[c] = -1
        pc_ = np.maximum(pop[c], 1)[None, :]
        ps = pop[s][:, None]
        cos = M / np.sqrt(pc_ * ps)
        cond = M / ps
        w = 0.9 ** np.arange(len(s))[::-1]  # poids croissant vers le dernier seed
        out["co_raw_sum"][a:b] = np.log1p(M.sum(0))
        out["co_raw_max"][a:b] = np.log1p(M.max(0))
        out["co_cos_mean"][a:b] = cos.mean(0)
        out["co_cos_max"][a:b] = cos.max(0)
        out["co_cos_last"][a:b] = cos[-1]
        out["co_cos_posw"][a:b] = (w[:, None] * cos).sum(0) / w.sum()
        out["co_frac"][a:b] = (M > 0).mean(0)
        out["co_cond_mean"][a:b] = cond.mean(0)
        out["co_cond_max"][a:b] = cond.max(0)
        with np.errstate(divide="ignore"):
            lift = np.where(M > 0, np.log(M * n_ref / (pc_ * ps)), np.nan)
        out["co_lift_max"][a:b] = np.nanmax(np.where(np.isnan(lift), -np.inf, lift), axis=0)
        bad = ~np.isfinite(out["co_lift_max"][a:b])
        out["co_lift_max"][a:b][bad] = np.nan
        if i % 2000 == 0 and i:
            log(f"  cooc {split} : {i:,}/{n_play:,} playlists ({time.time() - t0:.0f}s)")
    elapsed = time.time() - t0
    if frac < 1:
        log(f"échantillon {split} {frac:.0%} : {n_play} playlists en {elapsed:.0f}s "
            f"-> complet estimé {elapsed / frac / 60:.1f} min")
        return
    pq.write_table(pa.table({k: pa.array(v) for k, v in out.items()}), OUT / f"extra_cooc_{split}.parquet")
    log(f"extra_cooc_{split} : {len(cand):,} lignes ({elapsed:.0f}s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("family")
    p.add_argument("split", nargs="?")
    p.add_argument("--frac", type=float, default=1.0)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.family == "matrix":
        build_matrix()
    elif a.family == "cooc":
        build_cooc(a.split, a.frac)


if __name__ == "__main__":
    main()
