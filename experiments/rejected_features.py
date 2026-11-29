"""Familles de features testées sur le banc et REJETÉES (gain sur dev non significatif).

    python -m experiments.rejected_features FAMILLE [SPLIT]

Familles : rel (rangs relatifs), artist (co-occurrence d'artiste), knn (vote des playlists voisines),
textmat/text (mots du titre dans artiste/morceau/album), cooc2 (variantes de co-occurrence),
als_train/als (ALS 128 facteurs), ease (EASE, Steck 2019). Résultats : experiments.csv et
docs/methodologie.md. Même protocole anti-fuite que src/ranking/extra_features.py.
"""
from __future__ import annotations

import argparse
import os
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp

from src.data_io import load_inputs
from src.ranking.extra_features import MATRIX, TITLES, OUT, BASE, log  # noqa: F401

REL_BASE = ["co_cond_mean", "co_cos_mean", "co_cos_last", "collab_cos_mean", "ref_pop", "co_cond_max"]


def build_rel(split):
    """Rang centile du candidat dans SA playlist pour quelques signaux clés (1 = le plus fort)."""
    from src.ranking.train import load

    t0 = time.time()
    df = load(split, REL_BASE)
    g = df.groupby("playlist_id", sort=False)
    out = {f"rel_{f}": g[f].rank(pct=True, method="average").to_numpy(np.float32) for f in REL_BASE}
    pq.write_table(pa.table(out), OUT / f"extra_rel_{split}.parquet")
    log(f"extra_rel_{split} : {len(df):,} lignes ({time.time() - t0:.0f}s)")


ARTIST = ["art_cond_mean", "art_cond_max", "art_cos_mean", "art_cos_last", "art_frac"]


def build_artist(split):
    """Co-occurrence ARTISTE du candidat × artistes des seeds, sur les playlists de référence."""
    t0 = time.time()
    X = sp.load_npz(MATRIX).tocsr()
    tracks = pq.read_table(BASE / "tracks.parquet", columns=["track_id", "artist_code"])
    art = tracks["artist_code"].to_numpy().astype(np.int64)
    n_art = int(art.max()) + 1
    known = art >= 0
    T2A = sp.csr_matrix((np.ones(known.sum(), np.float32), (np.flatnonzero(known), art[known])),
                        shape=(X.shape[1], n_art))
    A = (X @ T2A).tocsr()
    A.data[:] = 1.0                       # playlist × artiste binaire
    At = A.T.tocsr()
    del X
    pop = np.diff(At.indptr).astype(np.float64)
    universe = tracks["track_id"].combine_chunks()
    feats = pq.read_table(BASE / f"features_{split}.parquet", columns=["playlist_id", "track_id"])
    cand = pc.index_in(feats["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    pl, pl_ids = pd.factorize(feats["playlist_id"].to_numpy(zero_copy_only=False))
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]
    inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
    seed_lists = [[str(t) for t in s] for s in inputs["tracks"]]
    flat = pc.index_in(pa.array([t for s in seed_lists for t in s], pa.string()), value_set=universe)
    flat = flat.to_numpy(zero_copy_only=False)
    offs = np.cumsum([0] + [len(s) for s in seed_lists])
    out = {c: np.full(len(cand), np.nan, np.float32) for c in ARTIST}
    lookup = np.full(n_art, -1, np.int64)
    for i in range(len(pl_ids)):
        a, b = starts[i], starts[i + 1]
        raw = flat[offs[i]:offs[i + 1]]
        s = raw[~np.isnan(raw)].astype(np.int64) if raw.dtype.kind == "f" else raw.astype(np.int64)
        sa = art[s] if len(s) else s
        sa = sa[sa >= 0]
        sa = sa[pop[sa] > 0] if len(sa) else sa
        if not len(sa):
            continue
        ca = art[cand[a:b]]
        ua, inv = np.unique(np.where(ca >= 0, ca, n_art), return_inverse=True)
        valid_u = ua < n_art
        R = (At[sa] @ A).tocsr()         # |S| × artistes
        lookup[ua[valid_u]] = np.arange(valid_u.sum())
        rr = np.repeat(np.arange(len(sa)), np.diff(R.indptr))
        pos = lookup[R.indices]
        m = pos >= 0
        M = np.zeros((len(sa), valid_u.sum() + 1), np.float64)
        M[rr[m], pos[m]] = R.data[m]
        lookup[ua[valid_u]] = -1
        pu = np.r_[pop[ua[valid_u]], 1.0][None, :]
        ps = pop[sa][:, None]
        cond = M / ps
        cos = M / np.sqrt(np.maximum(pu, 1) * ps)
        col = np.where(valid_u[inv], np.cumsum(valid_u)[inv] - 1, valid_u.sum())
        sel = lambda v: np.where(valid_u[inv], v[col], np.nan)  # noqa: E731
        out["art_cond_mean"][a:b] = sel(cond.mean(0))
        out["art_cond_max"][a:b] = sel(cond.max(0))
        out["art_cos_mean"][a:b] = sel(cos.mean(0))
        out["art_cos_last"][a:b] = sel(cos[-1])
        out["art_frac"][a:b] = sel((M > 0).mean(0))
        if i % 2000 == 0 and i:
            log(f"  artist {split} : {i:,}/{len(pl_ids):,} ({time.time() - t0:.0f}s)")
    pq.write_table(pa.table({k: pa.array(v) for k, v in out.items()}), OUT / f"extra_artist_{split}.parquet")
    log(f"extra_artist_{split} : {len(cand):,} lignes ({time.time() - t0:.0f}s)")


KNN = ["knn50_score", "knn200_score", "knn1000_score", "knn200_frac", "knn_all_score"]


def build_knn(split):
    """Vote des playlists de référence voisines (recouvrement de seeds) pour CHAQUE candidat du pool.

    sim(p) = |p ∩ seeds| / (|p|^0.5 · |seeds|^0.5) ; score_K(c) = Σ_{p ∈ top-K} sim(p) · 1[c ∈ p].
    """
    t0 = time.time()
    X = sp.load_npz(MATRIX).tocsr()
    Xt = X.T.tocsr()
    plen = np.diff(X.indptr).astype(np.float64)
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    feats = pq.read_table(BASE / f"features_{split}.parquet", columns=["playlist_id", "track_id"])
    cand = pc.index_in(feats["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    pl, pl_ids = pd.factorize(feats["playlist_id"].to_numpy(zero_copy_only=False))
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]
    inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
    seed_lists = [[str(t) for t in s] for s in inputs["tracks"]]
    flat = pc.index_in(pa.array([t for s in seed_lists for t in s], pa.string()), value_set=universe)
    flat = flat.to_numpy(zero_copy_only=False)
    offs = np.cumsum([0] + [len(s) for s in seed_lists])
    out = {c: np.full(len(cand), np.nan, np.float32) for c in KNN}
    lookup = np.full(X.shape[1], -1, np.int64)
    for i in range(len(pl_ids)):
        a, b = starts[i], starts[i + 1]
        raw = flat[offs[i]:offs[i + 1]]
        s = raw[~np.isnan(raw)].astype(np.int64) if raw.dtype.kind == "f" else raw.astype(np.int64)
        if not len(s):
            continue
        hits = Xt[s].indices
        if not len(hits):
            continue
        prow, overlap = np.unique(hits, return_counts=True)
        sim = overlap / np.sqrt(plen[prow] * len(s))
        order = np.argsort(-sim, kind="stable")
        c = cand[a:b]
        lookup[c] = np.arange(len(c))
        for K_, name in ((50, "knn50_score"), (200, "knn200_score"), (1000, "knn1000_score"),
                         (len(order), "knn_all_score")):
            top = prow[order[:K_]]
            sub = X[top]
            w = np.repeat(sim[order[:K_]], np.diff(sub.indptr))
            pos = lookup[sub.indices]
            m = pos >= 0
            score = np.bincount(pos[m], weights=w[m], minlength=len(c))
            out[name][a:b] = score / max(sim[order[:K_]].sum(), 1e-9)
            if K_ == 200:
                out["knn200_frac"][a:b] = np.bincount(pos[m], minlength=len(c)) / len(top)
        lookup[c] = -1
        if i % 2000 == 0 and i:
            log(f"  knn {split} : {i:,}/{len(pl_ids):,} ({time.time() - t0:.0f}s)")
    pq.write_table(pa.table({k: pa.array(v) for k, v in out.items()}), OUT / f"extra_knn_{split}.parquet")
    log(f"extra_knn_{split} : {len(cand):,} lignes ({time.time() - t0:.0f}s)")


TEXT = ["txt_artist", "txt_song", "txt_album"]
TEXTMAT = OUT / "text_tokens.npz"


def build_textmat():
    """Matrices morceau × mot (nom d'artiste, titre du morceau, titre d'album) des morceaux utiles."""
    import pickle

    from src.candidates.title import normalize_title
    from src.config import TRACKS_GLOB
    from src.data_io import parquet_parts

    t0 = time.time()
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        db.read_parquet([str(p) for p in parquet_parts(TRACKS_GLOB)]).project(
            "song_id, artist_name, song_title, album_title").create_view("cat")
        db.register("u", pa.table({"song_id": universe}))
        t = db.sql("""SELECT song_id, min(artist_name) a, min(song_title) s, min(album_title) al
                      FROM cat SEMI JOIN u USING (song_id) GROUP BY song_id""").to_arrow_table()
    code = pc.index_in(t["song_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    vocab, mats = {}, {}
    for field, col in (("artist", "a"), ("song", "s"), ("album", "al")):
        rows, cols = [], []
        for r, text in zip(code, t[col].to_pylist()):
            for w in set(normalize_title(text).split()):
                rows.append(r)
                cols.append(vocab.setdefault(w, len(vocab)))
        mats[field] = (np.asarray(rows, np.int64), np.asarray(cols, np.int64))
    out = {}
    for field, (r, c) in mats.items():
        out[f"{field}_r"], out[f"{field}_c"] = r, c
    np.savez(TEXTMAT, n_tracks=len(universe), n_vocab=len(vocab), **out)
    (OUT / "text_vocab.pkl").write_bytes(pickle.dumps(vocab))
    log(f"mots du catalogue : {len(vocab):,} mots ({time.time() - t0:.0f}s)")


def build_text(split):
    """Part des mots du titre de la playlist présents dans l'artiste / le morceau / l'album du candidat."""
    import pickle

    from src.candidates.title import normalize_title

    t0 = time.time()
    z = np.load(TEXTMAT)
    vocab = pickle.loads((OUT / "text_vocab.pkl").read_bytes())
    shape = (int(z["n_tracks"]), int(z["n_vocab"]))
    mats = {f: sp.csr_matrix((np.ones(len(z[f"{f}_r"]), np.float32), (z[f"{f}_r"], z[f"{f}_c"])), shape=shape)
            for f in ("artist", "song", "album")}
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    feats = pq.read_table(BASE / f"features_{split}.parquet", columns=["playlist_id", "track_id"])
    cand = pc.index_in(feats["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    pl, pl_ids = pd.factorize(feats["playlist_id"].to_numpy(zero_copy_only=False))
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]
    titles = load_inputs(split).set_index("playlist_id").loc[pl_ids, "title"].map(normalize_title).to_numpy()
    out = {c: np.full(len(cand), np.nan, np.float32) for c in TEXT}
    for i in range(len(pl_ids)):
        words = set(titles[i].split())
        if not words:
            continue
        a, b = starts[i], starts[i + 1]
        q = np.zeros(shape[1], np.float32)
        idx = [vocab[w] for w in words if w in vocab]
        q[idx] = 1.0
        for f in ("artist", "song", "album"):
            out[f"txt_{f}"][a:b] = (mats[f][cand[a:b]] @ q) / len(words)
    pq.write_table(pa.table({k: pa.array(v) for k, v in out.items()}), OUT / f"extra_text_{split}.parquet")
    log(f"extra_text_{split} : {len(cand):,} lignes ({time.time() - t0:.0f}s)")


COOC2 = ["co_inv_mean", "co_inv_max", "co_w_mean", "co_w_max", "co_last3_cond", "co_cond_min", "co_cond_std"]


def build_cooc2(split):
    """Variantes de co-occurrence : P(seed|candidat), pondération 1/longueur, 3 derniers seeds."""
    t0 = time.time()
    X = sp.load_npz(MATRIX).tocsr()
    plen = np.diff(X.indptr).astype(np.float32)
    Xw = sp.csr_matrix((X.data / plen[np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))], X.indices, X.indptr),
                       shape=X.shape)
    Xt = X.T.tocsr()
    pop = np.diff(Xt.indptr).astype(np.float64)
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    feats = pq.read_table(BASE / f"features_{split}.parquet", columns=["playlist_id", "track_id"])
    cand = pc.index_in(feats["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    pl, pl_ids = pd.factorize(feats["playlist_id"].to_numpy(zero_copy_only=False))
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]
    inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
    seed_lists = [[str(t) for t in s] for s in inputs["tracks"]]
    flat = pc.index_in(pa.array([t for s in seed_lists for t in s], pa.string()), value_set=universe)
    flat = flat.to_numpy(zero_copy_only=False)
    offs = np.cumsum([0] + [len(s) for s in seed_lists])
    out = {c: np.full(len(cand), np.nan, np.float32) for c in COOC2}
    lookup = np.full(X.shape[1], -1, np.int64)
    for i in range(len(pl_ids)):
        a, b = starts[i], starts[i + 1]
        raw = flat[offs[i]:offs[i + 1]]
        s = raw[~np.isnan(raw)].astype(np.int64) if raw.dtype.kind == "f" else raw.astype(np.int64)
        s = s[pop[s] > 0] if len(s) else s
        if not len(s):
            continue
        c = cand[a:b]
        lookup[c] = np.arange(len(c))
        Ts = Xt[s]
        mats = []
        for right in (X, Xw):
            R = (Ts @ right).tocsr()
            rr = np.repeat(np.arange(len(s)), np.diff(R.indptr))
            pos = lookup[R.indices]
            m = pos >= 0
            M = np.zeros((len(s), len(c)), np.float64)
            M[rr[m], pos[m]] = R.data[m]
            mats.append(M)
        lookup[c] = -1
        M, W = mats
        ps = pop[s][:, None]
        pcand = np.maximum(pop[c], 1)[None, :]
        cond = M / ps
        inv = M / pcand
        wn = W / ps
        out["co_inv_mean"][a:b] = inv.mean(0)
        out["co_inv_max"][a:b] = inv.max(0)
        out["co_w_mean"][a:b] = wn.mean(0)
        out["co_w_max"][a:b] = wn.max(0)
        out["co_last3_cond"][a:b] = cond[-3:].mean(0)
        out["co_cond_min"][a:b] = cond.min(0)
        out["co_cond_std"][a:b] = cond.std(0)
        if i % 2000 == 0 and i:
            log(f"  cooc2 {split} : {i:,}/{len(pl_ids):,} ({time.time() - t0:.0f}s)")
    pq.write_table(pa.table({k: pa.array(v) for k, v in out.items()}), OUT / f"extra_cooc2_{split}.parquet")
    log(f"extra_cooc2_{split} : {len(cand):,} lignes ({time.time() - t0:.0f}s)")


ALS = ["als_dot", "als_cos", "als_known"]
ALS_PATH = OUT / "als_items.npy"
ALS_CFG = dict(factors=128, regularization=0.05, alpha=10.0, iterations=12)


def train_als():
    """ALS implicite (Hu et al. 2008) sur la matrice de RÉFÉRENCE ; on ne garde que les facteurs morceaux."""
    import os

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from implicit.cpu.als import AlternatingLeastSquares

    t0 = time.time()
    X = sp.load_npz(MATRIX).tocsr()
    model = AlternatingLeastSquares(**ALS_CFG, random_state=2026, num_threads=8)
    model.fit(X, show_progress=False)
    np.save(ALS_PATH, np.asarray(model.item_factors, np.float32))
    log(f"ALS : {X.shape[0]:,} playlists × {X.shape[1]:,} morceaux, {ALS_CFG} ({time.time() - t0:.0f}s)")


def build_als(split):
    """u = vecteur de la playlist recalculé à partir de ses seeds seulement (formule ALS fermée)."""
    t0 = time.time()
    Y = np.load(ALS_PATH)
    X = sp.load_npz(MATRIX).tocsr()
    pop = np.diff(X.tocsc().indptr)
    del X
    known_item = pop > 0
    reg, alpha = ALS_CFG["regularization"], ALS_CFG["alpha"]
    YtY = Y.T @ Y
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    feats = pq.read_table(BASE / f"features_{split}.parquet", columns=["playlist_id", "track_id"])
    cand = pc.index_in(feats["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    pl, pl_ids = pd.factorize(feats["playlist_id"].to_numpy(zero_copy_only=False))
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]
    inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
    seed_lists = [[str(t) for t in s] for s in inputs["tracks"]]
    flat = pc.index_in(pa.array([t for s in seed_lists for t in s], pa.string()), value_set=universe)
    flat = flat.to_numpy(zero_copy_only=False)
    offs = np.cumsum([0] + [len(s) for s in seed_lists])
    out = {c: np.full(len(cand), np.nan, np.float32) for c in ALS}
    eye = reg * np.eye(Y.shape[1], dtype=np.float64)
    for i in range(len(pl_ids)):
        a, b = starts[i], starts[i + 1]
        c = cand[a:b]
        out["als_known"][a:b] = known_item[c]
        raw = flat[offs[i]:offs[i + 1]]
        s = raw[~np.isnan(raw)].astype(np.int64) if raw.dtype.kind == "f" else raw.astype(np.int64)
        s = s[known_item[s]] if len(s) else s
        if not len(s):
            continue
        Ys = Y[s].astype(np.float64)
        A = YtY + alpha * Ys.T @ Ys + eye
        u = np.linalg.solve(A, (1 + alpha) * Ys.sum(0))
        Yc = Y[c].astype(np.float64)
        dot = Yc @ u
        norm = np.linalg.norm(Yc, axis=1) * np.linalg.norm(u)
        ok = known_item[c]
        out["als_dot"][a:b] = np.where(ok, dot, np.nan)
        out["als_cos"][a:b] = np.where(ok & (norm > 0), dot / np.maximum(norm, 1e-12), np.nan)
    pq.write_table(pa.table({k: pa.array(v) for k, v in out.items()}), OUT / f"extra_als_{split}.parquet")
    log(f"extra_als_{split} : {len(cand):,} lignes ({time.time() - t0:.0f}s)")


EASE = ["ease_score", "ease_max"]


def build_ease(lam=500.0, n_top=20_000, splits=("rank", "valid", "test"), tag=""):
    """EASE (Steck 2019) sur les n_top morceaux les plus présents dans la RÉFÉRENCE.

    B = −P / diag(P), P = (XᵀX + λI)⁻¹, diagonale nulle. Features : somme et max de B[seed, candidat].
    """
    t0 = time.time()
    X = sp.load_npz(MATRIX).tocsc()
    pop = np.diff(X.indptr)
    top = np.sort(np.argpartition(-pop, n_top)[:n_top])
    Xtop = X[:, top].tocsr()
    del X
    G = (Xtop.T @ Xtop).toarray().astype(np.float32)
    del Xtop
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    del G
    B = -P / np.diag(P)[None, :]
    B[np.diag_indices_from(B)] = 0
    del P
    B = B.astype(np.float32)
    log(f"EASE λ={lam:g}, {n_top:,} morceaux : inversion {time.time() - t0:.0f}s")
    pos_of = np.full(len(pop), -1, np.int64)
    pos_of[top] = np.arange(n_top)
    universe = pq.read_table(BASE / "tracks.parquet", columns=["track_id"])["track_id"].combine_chunks()
    for split in splits:
        t1 = time.time()
        feats = pq.read_table(BASE / f"features_{split}.parquet", columns=["playlist_id", "track_id"])
        cand = pc.index_in(feats["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
        pl, pl_ids = pd.factorize(feats["playlist_id"].to_numpy(zero_copy_only=False))
        starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]
        inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
        lists = [[str(t) for t in s] for s in inputs["tracks"]]
        flat = pc.index_in(pa.array([t for s in lists for t in s], pa.string()), value_set=universe)
        flat = flat.to_numpy(zero_copy_only=False)
        offs = np.cumsum([0] + [len(s) for s in lists])
        cpos = pos_of[cand]
        out = {c: np.full(len(cand), np.nan, np.float32) for c in EASE}
        for i in range(len(pl_ids)):
            raw = flat[offs[i]:offs[i + 1]]
            s = (raw[~np.isnan(raw)] if raw.dtype.kind == "f" else raw).astype(np.int64)
            sp_ = pos_of[s] if len(s) else s
            sp_ = sp_[sp_ >= 0]
            if not len(sp_):
                continue
            a, b = starts[i], starts[i + 1]
            cp = cpos[a:b]
            ok = cp >= 0
            if not ok.any():
                continue
            sub = B[sp_][:, cp[ok]]
            sc = np.full(b - a, np.nan, np.float32)
            mx = np.full(b - a, np.nan, np.float32)
            sc[ok] = sub.sum(0)
            mx[ok] = sub.max(0)
            out["ease_score"][a:b] = sc
            out["ease_max"][a:b] = mx
        pq.write_table(pa.table({f"{k}{tag}": pa.array(v) for k, v in out.items()}),
                       OUT / f"extra_ease{tag}_{split}.parquet")
        log(f"extra_ease{tag}_{split} : {len(cand):,} lignes, {np.isfinite(out['ease_score']).mean():.1%} renseignées "
            f"({time.time() - t1:.0f}s)")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("family", choices=("rel", "artist", "knn", "textmat", "text", "cooc2", "als_train", "als", "ease"))
    p.add_argument("split", nargs="?")
    p.add_argument("--frac", type=float, default=1.0)
    a = p.parse_args()
    if a.family == "ease":
        lam = float(a.split or 500)
        splits = ("rank",) if a.frac < 1 else ("rank", "valid", "test")
        build_ease(lam, n_top=int(os.environ.get("EASE_N", "20000")), splits=splits,
                   tag="" if a.frac >= 1 else f"_l{int(lam)}")
    elif a.family == "als_train":
        train_als()
    elif a.family in ("textmat",):
        build_textmat()
    else:
        {"rel": build_rel, "artist": build_artist, "knn": build_knn, "text": build_text,
         "cooc2": build_cooc2, "als": build_als}[a.family](a.split)


if __name__ == "__main__":
    main()
