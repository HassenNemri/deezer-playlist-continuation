"""Diagnostic de la 7ᵉ source « cooc conditionnelle » sur valid (lecture seule).

score(c) = moyenne sur les seeds s de n(c, s) / pop(s), sur TOUT le catalogue ; top 1000 hors seeds.
Mesure : recall@1000 seule, recall ajouté hors du pool actuel, rang des nouvelles bonnes réponses.
"""
from __future__ import annotations

import json
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
from joblib import Parallel, delayed

from src.ranking.train import OUT
from src.ranking.pool_features import OUT as BASE, log

_CACHE = {}


def _mats():
    if not _CACHE:
        X = sp.load_npz(OUT / "ref_matrix.npz").tocsr()
        _CACHE["X"] = X
        _CACHE["Xt"] = X.T.tocsr()
        _CACHE["pop"] = np.diff(_CACHE["Xt"].indptr).astype(np.float32)
    return _CACHE["X"], _CACHE["Xt"], _CACHE["pop"]


def score_block(seed_block, k=1000):
    """seed_block : liste de tableaux de codes de seeds -> liste de (codes top-k, scores)."""
    X, Xt, pop = _mats()
    rows, cols, vals = [], [], []
    for i, s in enumerate(seed_block):
        s = s[pop[s] > 0]
        if len(s):
            rows.append(np.full(len(s), i))
            cols.append(s)
            vals.append(1.0 / (len(s) * pop[s]))
    out = [(np.empty(0, np.int64), np.empty(0, np.float32))] * len(seed_block)
    if not rows:
        return out
    Q = sp.csr_matrix((np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(seed_block), X.shape[1]))
    S = ((Q @ Xt) @ X).tocsr()          # bloc × morceaux
    out = []
    for i, seeds in enumerate(seed_block):
        a, b = S.indptr[i], S.indptr[i + 1]
        idx, v = S.indices[a:b], S.data[a:b].copy()
        v[np.isin(idx, seeds)] = -np.inf
        if len(v) > k:
            top = np.argpartition(-v, k)[:k]
            idx, v = idx[top], v[top]
        o = np.argsort(-v, kind="stable")
        keep = np.isfinite(v[o])
        out.append((idx[o][keep].astype(np.int64), v[o][keep].astype(np.float32)))
    return out


def seed_codes(split, universe, pl_ids):
    from src.data_io import load_inputs
    inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
    lists = [[str(t) for t in s] for s in inputs["tracks"]]
    flat = pc.index_in(pa.array([t for s in lists for t in s], pa.string()), value_set=universe)
    flat = flat.to_numpy(zero_copy_only=False)
    offs = np.cumsum([0] + [len(s) for s in lists])
    res = []
    for i in range(len(lists)):
        r = flat[offs[i]:offs[i + 1]]
        res.append((r[~np.isnan(r)] if r.dtype.kind == "f" else r).astype(np.int64))
    return res


def generate(split, k=1000, block=32, n_jobs=6):
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    pool = pq.read_table(BASE / f"pool_{split}.parquet", columns=["playlist_id"])
    pl_ids = pd.unique(pool["playlist_id"].to_numpy(zero_copy_only=False))
    seeds = seed_codes(split, universe, pl_ids)
    blocks = [seeds[i:i + block] for i in range(0, len(seeds), block)]
    res = Parallel(n_jobs=n_jobs, backend="loky")(delayed(score_block)(b, k) for b in blocks)
    res = [r for blk in res for r in blk]
    return pl_ids, universe, res


def main():
    from src.score import load_valid

    t0 = time.time()
    pl_ids, universe, res = generate("valid")
    log(f"source conditionnelle valid : {len(pl_ids)} playlists ({time.time() - t0:.0f}s)")
    uni = universe.to_numpy(zero_copy_only=False)
    rows = [(pid, uni[c], r + 1) for pid, (c, _) in zip(pl_ids, res) for r, c in enumerate(c)]
    cand = pd.DataFrame({"playlist_id": np.repeat(pl_ids, [len(c) for c, _ in res]),
                         "track_id": np.concatenate([uni[c] for c, _ in res]),
                         "rank": np.concatenate([np.arange(1, len(c) + 1) for c, _ in res])})
    del rows
    v = load_valid()
    tp = v.target_pairs.assign(hit=1)
    cand = cand.merge(tp, on=["playlist_id", "track_id"], how="left").fillna({"hit": 0})
    pool = pq.read_table(BASE / "pool_valid.parquet", columns=["playlist_id", "track_id"]).to_pandas().assign(inpool=1)
    cand = cand.merge(pool, on=["playlist_id", "track_id"], how="left").fillna({"inpool": 0})
    n = v.n_target
    hits = cand[cand["hit"] == 1]
    rec = (hits.groupby("playlist_id").size().reindex(n.index, fill_value=0) / n)
    new = hits[hits["inpool"] == 0]
    rec_new = (new.groupby("playlist_id").size().reindex(n.index, fill_value=0) / n)
    scen = v.scenario
    out = {"recall1000_seule": float(rec.mean()), "recall_ajoute_hors_pool": float(rec_new.mean()),
           "part_nouvelles_top200": float((new["rank"] <= 200).mean()) if len(new) else 0.0,
           "part_candidats_deja_dans_pool": float(cand["inpool"].mean()),
           "par_scenario_recall": rec.groupby(scen).mean().round(4).to_dict(),
           "par_scenario_ajoute": rec_new.groupby(scen).mean().round(4).to_dict(),
           "secondes": round(time.time() - t0)}
    (OUT / "diag_cond_source.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
