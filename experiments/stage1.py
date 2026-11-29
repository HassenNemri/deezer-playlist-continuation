"""Premier étage appris : choisir les 1000 candidats du pool parmi l'union à 7 sources.

    RERANK_TAG=s1 python -m experiments.stage1 feats    # features légères sur TOUTE l'union (rank, valid, test)
    RERANK_TAG=s1 python -m experiments.stage1 train    # LightGBM binaire, validation croisée 3 plis sur rank
    RERANK_TAG=s1 python -m experiments.stage1 pool     # top 1000 par playlist -> artifacts/rerank_bis_s1/pool_*.parquet

Anti-fuite : les playlists rank sont notées HORS PLI (modèle qui ne les a pas vues) ; valid et test
sont notés par la moyenne des 3 modèles entraînés sur rank. Les statistiques (popularité) viennent de
ReferencePlaylists(). La décision de continuer se prend sur le recall@1000 de rank hors pli.
"""
from __future__ import annotations

import json
import sys
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.config import K, RRF_K, SCENARIOS, SEED
from src.data_io import ReferencePlaylists, load_inputs
from src.ranking.pool_features import OUT, POOL, SOURCES, UNION, log

S1 = OUT / "stage1"
FEATS = [f"{s}_{x}" for s in SOURCES for x in ("rank", "score_rel")] + [
    "n_sources", "best_rank", "rrf_equal", "ref_pop", "scenario", "n_seeds", "has_title"]
SCEN = {s: i for i, s in enumerate(SCENARIOS)}


def playlist_chunks(path, batch_size=600_000):
    """Itère un parquet trié par playlist en blocs de playlists COMPLÈTES."""
    leftover = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        table = pa.Table.from_batches([batch])
        if leftover is not None:
            table = pa.concat_tables([leftover, table])
        last = table["playlist_id"][len(table) - 1]
        is_last = pc.equal(table["playlist_id"], last)
        done, leftover = table.filter(pc.invert(is_last)), table.filter(is_last)
        if done.num_rows:
            yield done
    if leftover is not None and leftover.num_rows:
        yield leftover


def ref_counts():
    path = S1 / "ref_counts.parquet"
    if not path.exists():
        ref = ReferencePlaylists()
        with duckdb.connect(config={"threads": 8, "memory_limit": "6GB"}) as db:
            ref.register(db)
            t = db.sql("""SELECT t AS track_id, count(*)::INT AS n
                          FROM (SELECT unnest(list_distinct(tracks)) AS t FROM reference_playlists) GROUP BY t""").to_arrow_table()
        pq.write_table(t, path)
    t = pq.read_table(path)
    return t["track_id"].combine_chunks(), t["n"].to_numpy()


def chunk_features(table, ref_ids, ref_n, pl_info):
    pids = table["playlist_id"].to_numpy(zero_copy_only=False)
    contrib = table["contributions"].combine_chunks()
    parent = pc.list_parent_indices(contrib).to_numpy()
    flat = pc.list_flatten(contrib)
    src = flat.field("source").to_numpy(zero_copy_only=False)
    rnk = flat.field("rank").to_numpy().astype(np.float64)
    val = flat.field("score").to_numpy()
    n = len(pids)
    pl, uniq = pd.factorize(pids)
    out = {}
    for s in SOURCES:
        sel = src == s
        r = np.full(n, np.nan, np.float32)
        r[parent[sel]] = rnk[sel]
        sc = np.full(n, np.nan)
        sc[parent[sel]] = val[sel]
        tmp = np.full(len(uniq), -np.inf)
        if sel.any():
            np.maximum.at(tmp, pl[parent[sel]], val[sel])
        best = np.where(np.isfinite(tmp), tmp, np.nan)[pl]
        out[f"{s}_rank"] = r
        out[f"{s}_score_rel"] = np.where(best > 0, sc / best, sc).astype(np.float32)
    out["n_sources"] = np.bincount(parent, minlength=n).astype(np.float32)
    br = np.full(n, np.inf)
    np.minimum.at(br, parent, rnk)
    out["best_rank"] = br.astype(np.float32)
    out["rrf_equal"] = np.bincount(parent, 1.0 / (RRF_K + rnk), minlength=n).astype(np.float32)
    idx = pc.index_in(table["track_id"], value_set=ref_ids).to_numpy(zero_copy_only=False)
    cnt = np.where(np.isnan(idx), 0, ref_n[np.nan_to_num(idx, nan=0).astype(np.int64)]) if idx.dtype.kind == "f" \
        else ref_n[idx]
    out["ref_pop"] = np.log1p(cnt).astype(np.float32)
    info = pl_info.loc[uniq]
    out["scenario"] = info["scenario"].to_numpy()[pl].astype(np.float32)
    out["n_seeds"] = info["n_seeds"].to_numpy()[pl].astype(np.float32)
    out["has_title"] = info["has_title"].to_numpy()[pl].astype(np.float32)
    return out


def build_feats():
    S1.mkdir(parents=True, exist_ok=True)
    ref_ids, ref_n = ref_counts()
    from src.score import load_valid
    from src import config
    for split in ("rank", "valid", "test"):
        t0 = time.time()
        inp = load_inputs(split).set_index("playlist_id")
        pl_info = pd.DataFrame({"scenario": inp["scenario"].map(SCEN).fillna(-1),
                                "n_seeds": inp["tracks"].map(len),
                                "has_title": inp["title"].str.strip().ne("")})
        targets = None
        if split != "test":
            v = load_valid() if split == "valid" else load_valid(config.RANK_INPUTS_PATH, config.RANK_TARGETS_PATH)
            targets = pa.table({"playlist_id": v.target_pairs["playlist_id"].astype(str).to_numpy(),
                                "track_id": v.target_pairs["track_id"].astype(str).to_numpy(),
                                "label": np.ones(len(v.target_pairs), np.int8)})
        writer, rows = None, 0
        for chunk in playlist_chunks(UNION / f"union_{split}.parquet"):
            f = chunk_features(chunk, ref_ids, ref_n, pl_info)
            t = pa.table({"playlist_id": chunk["playlist_id"], "track_id": chunk["track_id"],
                          **{k: pa.array(v) for k, v in f.items()}})
            if targets is not None:
                t = t.join(targets, ["playlist_id", "track_id"], join_type="left outer")
                t = t.set_column(t.schema.get_field_index("label"), "label", pc.fill_null(t["label"], 0))
                t = t.sort_by([("playlist_id", "ascending")])
            writer = writer or pq.ParquetWriter(S1 / f"feats_{split}.parquet", t.schema)
            writer.write_table(t)
            rows += t.num_rows
        writer.close()
        log(f"stage1 feats_{split} : {rows:,} lignes ({time.time() - t0:.0f}s)")


def _fit_params():
    return dict(objective="binary", n_estimators=2000, learning_rate=0.08, num_leaves=127, min_child_samples=200,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                n_jobs=8, verbose=-1)


def train():
    import lightgbm as lgb

    t0 = time.time()
    df = pq.read_table(S1 / "feats_rank.parquet", columns=["playlist_id", *FEATS, "label"],
                       read_dictionary=["playlist_id"]).to_pandas()
    pl, uniq = pd.factorize(df["playlist_id"].astype(str) if False else df["playlist_id"])
    uniq = np.asarray(uniq.astype(str))
    rng = np.random.default_rng(SEED)
    fold_of_pl = rng.integers(0, 3, len(uniq))
    fold = fold_of_pl[pl]
    y = df["label"].to_numpy()
    noise = rng.random(len(df))
    neg_rank = pd.Series(noise).where(y == 0).groupby(pl).rank().to_numpy()
    sub = (y == 1) | (neg_rank <= 400)
    X = df[FEATS]
    oof = np.zeros(len(df), np.float32)
    S1.mkdir(parents=True, exist_ok=True)
    for k in range(3):
        tr = sub & (fold != k)
        va_pl = np.flatnonzero(fold_of_pl == k)
        es = sub & (fold == k) & np.isin(pl, va_pl[: len(va_pl) // 3])   # arrêt anticipé : 1/3 du pli
        m = lgb.LGBMClassifier(**_fit_params())
        m.fit(X[tr], y[tr], eval_set=[(X[es], y[es])], categorical_feature=["scenario"],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        m.booster_.save_model(str(S1 / f"model_{k}.txt"), num_iteration=m.best_iteration_)
        oof[fold == k] = m.booster_.predict(X[fold == k], num_iteration=m.best_iteration_)
        log(f"stage1 pli {k} : {m.best_iteration_} arbres ({time.time() - t0:.0f}s)")
    np.save(S1 / "oof_rank.npy", oof)
    # Contrôle : recall@POOL du pool appris (hors pli) vs pool RRF, sur rank.
    d = pd.DataFrame({"p": pl, "y": y, "s1": oof, "rrf": df["rrf_equal"].to_numpy()})
    from src import config
    from src.score import load_valid
    v = load_valid(config.RANK_INPUTS_PATH, config.RANK_TARGETS_PATH)
    n_t = v.n_target.reindex(uniq).to_numpy()
    scen = v.scenario.reindex(uniq).to_numpy()
    res = {}
    for col in ("rrf", "s1"):
        r = d.groupby("p")[col].rank(ascending=False, method="first").to_numpy()
        hits = np.bincount(pl[(r <= POOL) & (y == 1)], minlength=len(uniq))
        rec = pd.Series(hits / n_t)
        res[col] = {"ALL": float(rec.mean()), **rec.groupby(scen).mean().round(4).to_dict()}
    res["gain_recall"] = res["s1"]["ALL"] - res["rrf"]["ALL"]
    (S1 / "gate.json").write_text(json.dumps(res, indent=2), encoding="utf8")
    log(f"contrôle rank hors pli : recall@{POOL} RRF {res['rrf']['ALL']:.4f} -> appris {res['s1']['ALL']:.4f} "
        f"(gain {res['gain_recall']:+.4f}) ; par scénario {res['s1']}")


def build_pool():
    import lightgbm as lgb

    from src.ranking.pool_features import FEATURES_A
    models = [lgb.Booster(model_file=str(S1 / f"model_{k}.txt")) for k in range(3)]
    oof = np.load(S1 / "oof_rank.npy")
    for split in ("rank", "valid", "test"):
        t0 = time.time()
        writer, off, rows = None, 0, 0
        for chunk in playlist_chunks(S1 / f"feats_{split}.parquet"):
            X = chunk.select(FEATS).to_pandas()
            if split == "rank":
                s = oof[off:off + chunk.num_rows]
            else:
                s = np.mean([m.predict(X) for m in models], axis=0)
            off += chunk.num_rows
            p = chunk["playlist_id"].to_numpy(zero_copy_only=False)
            t = chunk["track_id"].to_numpy(zero_copy_only=False)
            pl, _ = pd.factorize(p)
            order = np.lexsort((t, -s, pl))
            starts = np.r_[0, np.flatnonzero(np.diff(pl[order])) + 1]
            pos = np.empty(len(p), np.int64)
            pos[order] = np.arange(len(p)) - np.repeat(starts, np.diff(np.r_[starts, len(p)]))
            keep = order[pos[order] < POOL]
            cols = {"playlist_id": pa.array(p[keep]), "track_id": pa.array(t[keep])}
            for c in FEATURES_A:
                if c == "pool_pos":
                    cols[c] = pa.array((pos[keep] + 1).astype(np.float32))
                else:
                    cols[c] = chunk[c].take(pa.array(keep))
            out = pa.table(cols)
            writer = writer or pq.ParquetWriter(OUT / f"pool_{split}.parquet", out.schema)
            writer.write_table(out)
            rows += out.num_rows
        writer.close()
        log(f"pool s1 {split} : {rows:,} candidats ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    {"feats": build_feats, "train": train, "pool": build_pool}[sys.argv[1]]()
