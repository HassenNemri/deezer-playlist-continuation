"""Reranker-bis : pool de candidats + features + LightGBM LambdaRank, sans fuite.

Pipeline (depuis la racine du repo) :
    python -m src.ranking.pool_features pool        # 1 000 meilleurs candidats RRF (poids égaux) par playlist
    python -m src.ranking.pool_features tracks      # table des morceaux : popularité, artiste, album, embeddings
    python -m src.ranking.pool_features features    # features A (sources) B (playlist) C (morceau) D (couple)
    python -m src.ranking.pool_features check       # contrôle anti-fuite : distribution rank vs valid
    python -m src.ranking.pool_features train       # LightGBM v1 / v2 / v3, évaluation sur valid vs RRF
    python -m src.ranking.pool_features submit      # meilleure version -> submissions/<date>_lgbm.csv

Règles anti-fuite appliquées dans le code :
1. Toutes les statistiques (popularité, artistes) viennent de ReferencePlaylists(), qui exclut
   valid ∪ rank ; on vérifie la signature des pools et l'exclusion avant tout calcul.
2. Liste blanche de features, calculables pour une playlist de test : titre, seeds, scénario,
   catalogue, référence. Aucune colonne nb_* des playlists évaluées, aucun label.
3. Le pool et la feature RRF utilisent des poids ÉGAUX (rien n'est appris sur valid).
4. LightGBM apprend sur 90 % de rank, s'arrête sur 10 % de rank (découpe par playlist) ;
   valid ne sert qu'à la mesure finale.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src import config
from src.config import ARTIFACTS_DIR, K, RRF_K, SCENARIOS, SEED, SUBMISSIONS_DIR, TRACKS_GLOB
from src.data_io import ReferencePlaylists, dequantize, load_inputs, parquet_parts

POOL = int(os.environ.get("RERANK_POOL", "1000"))  # taille du pool (expérience : RERANK_POOL=1500)
TAG = os.environ.get("RERANK_TAG", "")  # expérience isolée (ex. RERANK_TAG=c7 : 7ᵉ source « cond »)
OUT = ARTIFACTS_DIR / (("rerank_bis" if POOL == 1000 else f"rerank_bis_p{POOL}") + (f"_{TAG}" if TAG else ""))
# s1 = pool choisi par un premier étage appris sur l'union à 7 sources (src/stage1.py)
UNION = ARTIFACTS_DIR / ("rrf" if not TAG else ("rrf_c7" if TAG in ("c7", "s1") else f"rrf_{TAG}"))
SOURCES = ("artist", "cooc", "embeddings", "playlist_knn", "popularity", "title") + (("cond",) if TAG in ("c7", "s1") else ())
SPLITS = ("rank", "valid", "test")
NEGATIVES = 300          # négatifs gardés par playlist pour l'entraînement (tous les positifs gardés)
SCENARIO_CODE = {s: i for i, s in enumerate(SCENARIOS)}

FEATURES_A = [f"{s}_{x}" for s in SOURCES for x in ("rank", "score_rel")] + [
    "n_sources", "best_rank", "rrf_equal", "pool_pos"]
FEATURES_B = ["scenario", "n_seeds", "has_title", "title_tokens", "n_seeds_known",
              "seed_artist_div", "seed_cohesion", "seed_pop_mean"]
FEATURES_C = ["ref_pop", "catalog_pop", "artist_size", "album_size", "artist_ref_pop", "has_collab"]
FEATURES_D = ["collab_cos_mean", "collab_cos_max", "collab_cos_last", "same_artist_frac",
              "same_album_frac", "pop_gap"]
VERSIONS = {"v1": FEATURES_A, "v2": FEATURES_A + FEATURES_B,
            "v3": FEATURES_A + FEATURES_B + FEATURES_C + FEATURES_D}
WHITELIST = set(VERSIONS["v3"])


def log(message):
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def truth(split):
    from src.score import load_valid
    if split == "valid":
        return load_valid()
    if split == "rank":
        return load_valid(config.RANK_INPUTS_PATH, config.RANK_TARGETS_PATH)
    return None


def check_reference(reference=None):
    """Règle 1 : la référence exclut valid ∪ rank, et les pools ont été construits avec elle."""
    reference = reference or ReferencePlaylists()
    ids = set(load_inputs("valid")["playlist_id"]) | set(load_inputs("rank")["playlist_id"])
    if not ids <= reference.excluded:
        raise RuntimeError("Fuite : des playlists valid/rank ne sont pas exclues de la référence.")
    for split in SPLITS:
        meta = pq.read_schema(UNION / f"union_{split}.parquet").metadata or {}
        if meta.get(b"reference") != reference.signature:
            raise RuntimeError(f"union_{split} a été construit avec une autre référence.")
    return reference


# ---------------------------------------------------------------- 1. pool
def _pool_chunk(table):
    """Features A + coupe aux POOL meilleurs (RRF poids égaux) pour un bloc de playlists complètes."""
    pids = table["playlist_id"].to_numpy(zero_copy_only=False)
    tracks = table["track_id"].to_numpy(zero_copy_only=False)
    contrib = table["contributions"].combine_chunks()
    parent = pc.list_parent_indices(contrib).to_numpy()
    flat = pc.list_flatten(contrib)
    src = flat.field("source").to_numpy(zero_copy_only=False)
    rnk = flat.field("rank").to_numpy().astype(np.float64)
    val = flat.field("score").to_numpy()
    n = len(pids)
    pl, _ = pd.factorize(pids)
    n_pl = pl.max() + 1
    cols = {}
    for s in SOURCES:
        sel = src == s
        rank_s = np.full(n, np.nan, np.float32)
        rank_s[parent[sel]] = rnk[sel]
        score_s = np.full(n, np.nan, np.float64)
        score_s[parent[sel]] = val[sel]
        # score relatif : score / meilleur score de la source pour cette playlist (échelle comparable)
        best = np.full(n_pl, np.nan)
        rows = parent[sel]
        if len(rows):
            tmp = np.full(n_pl, -np.inf)
            np.maximum.at(tmp, pl[rows], val[sel])
            best = np.where(np.isfinite(tmp), tmp, np.nan)
        denom = best[pl]
        rel = np.where(denom > 0, score_s / denom, score_s)
        cols[f"{s}_rank"] = rank_s
        cols[f"{s}_score_rel"] = rel.astype(np.float32)
    rrf = np.bincount(parent, 1.0 / (RRF_K + rnk), minlength=n)
    best_rank = np.full(n, np.inf)
    np.minimum.at(best_rank, parent, rnk)
    n_sources = np.bincount(parent, minlength=n)
    order = np.lexsort((tracks, -rrf, pl))
    starts = np.r_[0, np.flatnonzero(np.diff(pl[order])) + 1]
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
    keep = order[pos[order] < POOL]  # garde l'ordre (playlist, RRF décroissant)
    out = {"playlist_id": pids[keep], "track_id": tracks[keep]}
    out.update({k: v[keep] for k, v in cols.items()})
    out["n_sources"] = n_sources[keep].astype(np.float32)
    out["best_rank"] = best_rank[keep].astype(np.float32)
    out["rrf_equal"] = rrf[keep].astype(np.float32)
    out["pool_pos"] = (pos[keep] + 1).astype(np.float32)
    return pa.table(out)


def build_pool(split):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    source = pq.ParquetFile(UNION / f"union_{split}.parquet")
    path = OUT / f"pool_{split}.parquet"
    writer, leftover, n_rows, n_pl = None, None, 0, 0
    for batch in source.iter_batches(batch_size=400_000):
        table = pa.Table.from_batches([batch])
        if leftover is not None:
            table = pa.concat_tables([leftover, table])
        pids = table["playlist_id"]
        last = pids[len(pids) - 1]
        is_last = pc.equal(pids, last)
        complete, leftover = table.filter(pc.invert(is_last)), table.filter(is_last)
        if complete.num_rows:
            chunk = _pool_chunk(complete)
            writer = writer or pq.ParquetWriter(path, chunk.schema)
            writer.write_table(chunk)
            n_rows += chunk.num_rows
            n_pl += pc.count_distinct(chunk["playlist_id"]).as_py()
    if leftover is not None and leftover.num_rows:
        chunk = _pool_chunk(leftover)
        writer = writer or pq.ParquetWriter(path, chunk.schema)
        writer.write_table(chunk)
        n_rows += chunk.num_rows
        n_pl += 1
    writer.close()
    log(f"pool_{split} : {n_pl:,} playlists, {n_rows:,} candidats ({n_rows / max(n_pl, 1):.0f}/playlist) "
        f"en {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- 2. table des morceaux
def build_tracks(reference):
    """Une ligne par morceau utile (pools ∪ seeds) : stats de la référence + catalogue + embedding."""
    t0 = time.time()
    universe = set()
    for split in SPLITS:
        universe.update(pq.read_table(OUT / f"pool_{split}.parquet", columns=["track_id"])["track_id"]
                        .unique().to_pylist())
        for tracks in load_inputs(split)["tracks"]:
            universe.update(map(str, tracks))
    universe = pa.array(sorted(universe), pa.string())
    log(f"univers : {len(universe):,} morceaux distincts (pools ∪ seeds)")
    spill = OUT / "duckdb_spill"
    spill.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"memory_limit": "3GB", "threads": 2, "temp_directory": str(spill),
                                "preserve_insertion_order": False}) as db:
        reference.register(db)
        db.register("universe", pa.table({"song_id": universe}))
        catalog_files = [str(p) for p in parquet_parts(TRACKS_GLOB)]
        db.read_parquet(catalog_files).project(
            "song_id, artist_id, album_id, popularity_rank").create_view("catalog_raw")
        db.read_parquet(catalog_files).project(
            "song_id, collaborative_embedding, collaborative_embedding_scale").create_view("catalog_emb")
        # Catalogue des morceaux utiles, dédoublonné par agrégation (choix déterministe : min/max).
        db.execute("""
            CREATE TEMP TABLE catalog_u AS
            SELECT song_id, min(artist_id) AS artist_id, min(album_id) AS album_id,
                   max(popularity_rank) AS popularity_rank
            FROM catalog_raw SEMI JOIN universe USING (song_id)
            GROUP BY song_id
        """)
        # Tailles d'artiste / d'album dans le catalogue (morceaux distincts), pour les seuls artistes utiles.
        db.execute("""
            CREATE TEMP TABLE artist_size AS
            SELECT artist_id, count(DISTINCT song_id) AS n FROM catalog_raw
            WHERE artist_id IN (SELECT DISTINCT artist_id FROM catalog_u) GROUP BY artist_id
        """)
        db.execute("""
            CREATE TEMP TABLE album_size AS
            SELECT album_id, count(DISTINCT song_id) AS n FROM catalog_raw
            WHERE album_id IN (SELECT DISTINCT album_id FROM catalog_u) GROUP BY album_id
        """)
        # f(t) = nombre de playlists de la RÉFÉRENCE (hors valid ∪ rank) contenant t.
        db.execute("""
            CREATE TEMP TABLE ref_counts AS
            SELECT t AS song_id, count(*) AS n
            FROM (SELECT unnest(list_distinct(tracks)) AS t FROM reference_playlists)
            GROUP BY t
        """)
        # Popularité d'un artiste = somme des f(t) de ses morceaux (artistes utiles seulement).
        db.execute("""
            CREATE TEMP TABLE artist_pop AS
            SELECT a.artist_id, sum(r.n) AS n
            FROM ref_counts r
            JOIN (SELECT song_id, min(artist_id) AS artist_id FROM catalog_raw
                  WHERE artist_id IN (SELECT DISTINCT artist_id FROM catalog_u) GROUP BY song_id) a
              USING (song_id)
            GROUP BY a.artist_id
        """)
        stats = db.sql("""
            SELECT u.song_id, coalesce(r.n, 0) AS ref_count, c.popularity_rank, c.artist_id, c.album_id,
                   coalesce(a.n, 0) AS artist_size, coalesce(b.n, 0) AS album_size,
                   coalesce(p.n, 0) AS artist_ref_count
            FROM universe u
            LEFT JOIN ref_counts r USING (song_id)
            LEFT JOIN catalog_u c USING (song_id)
            LEFT JOIN artist_size a ON a.artist_id = c.artist_id
            LEFT JOIN album_size b ON b.album_id = c.album_id
            LEFT JOIN artist_pop p ON p.artist_id = c.artist_id
        """).to_arrow_table()
        for name in ("catalog_u", "artist_size", "album_size", "ref_counts", "artist_pop"):
            db.execute(f"DROP TABLE {name}")
        emb_rel = db.sql("""
            SELECT song_id, collaborative_embedding AS e, collaborative_embedding_scale AS s
            FROM catalog_emb SEMI JOIN universe USING (song_id)
            WHERE len(collaborative_embedding) > 0 AND collaborative_embedding_scale IS NOT NULL
        """)
        emb = None
        has = np.zeros(len(universe), bool)
        for batch in emb_rel.to_arrow_reader(65_536):
            idx = pc.index_in(batch["song_id"], value_set=universe).to_numpy(zero_copy_only=False)
            codes = pc.list_flatten(batch["e"]).to_numpy(zero_copy_only=False)
            dim = len(codes) // batch.num_rows
            vec = dequantize(codes.reshape(-1, dim), batch["s"].to_numpy(zero_copy_only=False)[:, None])
            norm = np.linalg.norm(vec, axis=1)
            ok = np.isfinite(norm) & (norm > 0)
            if emb is None:
                emb = np.zeros((len(universe), dim), np.float16)
            emb[idx[ok].astype(np.int64)] = (vec[ok] / norm[ok, None]).astype(np.float16)
            has[idx[ok].astype(np.int64)] = True
    stats = stats.sort_by("song_id")
    if not stats["song_id"].combine_chunks().equals(universe):
        raise RuntimeError("Table des morceaux désalignée avec l'univers (doublons de jointure ?).")
    np.save(OUT / "track_collab.npy", emb)
    artist_codes, _ = pd.factorize(stats["artist_id"].to_numpy(zero_copy_only=False))
    album_codes, _ = pd.factorize(stats["album_id"].to_numpy(zero_copy_only=False))
    table = pa.table({
        "track_id": universe,
        "ref_pop": np.log1p(stats["ref_count"].to_numpy(zero_copy_only=False).astype(np.float64)).astype(np.float32),
        "catalog_pop": stats["popularity_rank"].to_numpy(zero_copy_only=False).astype(np.float32),
        "artist_size": np.log1p(stats["artist_size"].to_numpy(zero_copy_only=False).astype(np.float64)).astype(np.float32),
        "album_size": np.log1p(stats["album_size"].to_numpy(zero_copy_only=False).astype(np.float64)).astype(np.float32),
        "artist_ref_pop": np.log1p(stats["artist_ref_count"].to_numpy(zero_copy_only=False).astype(np.float64)).astype(np.float32),
        "has_collab": has.astype(np.float32),
        "artist_code": artist_codes.astype(np.int32),   # -1 si inconnu
        "album_code": album_codes.astype(np.int32),
    })
    pq.write_table(table, OUT / "tracks.parquet")
    log(f"tables des morceaux : {len(universe):,} morceaux, {has.mean():.1%} avec embedding "
        f"({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- 3. features
def build_features(split):
    from src.candidates.title import normalize_title

    t0 = time.time()
    tracks = pq.read_table(OUT / "tracks.parquet")
    universe = tracks["track_id"]
    emb = np.load(OUT / "track_collab.npy")
    has = tracks["has_collab"].to_numpy() > 0
    artist = tracks["artist_code"].to_numpy()
    album = tracks["album_code"].to_numpy()
    ref_pop = tracks["ref_pop"].to_numpy()
    track_cols = {c: tracks[c].to_numpy() for c in FEATURES_C}

    pool = pq.read_table(OUT / f"pool_{split}.parquet")
    cand = pc.index_in(pool["track_id"], value_set=universe).to_numpy(zero_copy_only=False).astype(np.int64)
    pids = pool["playlist_id"].to_numpy(zero_copy_only=False)
    pl, pl_ids = pd.factorize(pids)
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1, len(pl)]

    inputs = load_inputs(split).set_index("playlist_id").loc[pl_ids]
    # Codes des seeds de TOUTES les playlists en un seul appel (une table de hachage, pas 22 000).
    seed_lists = [[str(t) for t in seeds] for seeds in inputs["tracks"]]
    seed_offsets = np.cumsum([0] + [len(s) for s in seed_lists])
    seed_codes = np.asarray(pc.index_in(pa.array([t for s in seed_lists for t in s], pa.string()),
                                        value_set=universe).to_numpy(zero_copy_only=False), dtype=np.float64)
    n = len(cand)
    B = {c: np.zeros(n, np.float32) for c in FEATURES_B}
    D = {c: np.full(n, np.nan, np.float32) for c in FEATURES_D}
    for i, (title, seeds, scenario) in enumerate(zip(inputs["title"], inputs["tracks"], inputs["scenario"])):
        a, b = starts[i], starts[i + 1]
        raw = seed_codes[seed_offsets[i]:seed_offsets[i + 1]]
        seed_idx = raw[~np.isnan(raw)].astype(np.int64)
        known = seed_idx[ref_pop[seed_idx] > 0] if len(seed_idx) else seed_idx
        with_emb = seed_idx[has[seed_idx]] if len(seed_idx) else seed_idx
        s_art = artist[seed_idx][artist[seed_idx] >= 0] if len(seed_idx) else seed_idx
        seed_pop = float(ref_pop[seed_idx].mean()) if len(seed_idx) else np.nan
        B["scenario"][a:b] = SCENARIO_CODE.get(scenario, -1)
        B["n_seeds"][a:b] = len(seeds)
        B["has_title"][a:b] = bool(str(title).strip())
        B["title_tokens"][a:b] = len(normalize_title(title).split())
        B["n_seeds_known"][a:b] = len(known)
        B["seed_artist_div"][a:b] = (len(set(s_art.tolist())) / len(s_art)) if len(s_art) else np.nan
        B["seed_pop_mean"][a:b] = seed_pop
        if len(with_emb) >= 2:
            S = emb[with_emb].astype(np.float32)
            G = S @ S.T
            B["seed_cohesion"][a:b] = (G.sum() - np.trace(G)) / (len(S) * (len(S) - 1))
        else:
            B["seed_cohesion"][a:b] = np.nan
        c = cand[a:b]
        if len(with_emb):
            S = emb[with_emb].astype(np.float32)
            C = emb[c].astype(np.float32)
            sims = C @ S.T
            profile = S.mean(axis=0)
            norm = np.linalg.norm(profile)
            ok = has[c]
            D["collab_cos_mean"][a:b] = np.where(ok, C @ (profile / norm) if norm > 0 else np.nan, np.nan)
            D["collab_cos_max"][a:b] = np.where(ok, sims.max(axis=1), np.nan)
            D["collab_cos_last"][a:b] = np.where(ok, sims[:, -1], np.nan)  # dernier seed avec embedding
        if len(s_art):
            values, counts = np.unique(s_art, return_counts=True)
            pos = np.searchsorted(values, artist[c])
            pos = np.clip(pos, 0, len(values) - 1)
            hit = (values[pos] == artist[c]) & (artist[c] >= 0)
            D["same_artist_frac"][a:b] = np.where(hit, counts[pos], 0) / len(seed_idx)
            s_alb = album[seed_idx][album[seed_idx] >= 0]
            if len(s_alb):
                values, counts = np.unique(s_alb, return_counts=True)
                pos = np.clip(np.searchsorted(values, album[c]), 0, len(values) - 1)
                hit = (values[pos] == album[c]) & (album[c] >= 0)
                D["same_album_frac"][a:b] = np.where(hit, counts[pos], 0) / len(seed_idx)
        if len(seed_idx):
            D["pop_gap"][a:b] = ref_pop[c] - seed_pop
        if i % 2000 == 0 and i:
            log(f"  {split} : {i:,}/{len(pl_ids):,} playlists")

    columns = {"playlist_id": pool["playlist_id"], "track_id": pool["track_id"]}
    columns.update({c: pool[c] for c in FEATURES_A})
    columns.update({c: pa.array(v) for c, v in B.items()})
    columns.update({c: pa.array(track_cols[c][cand]) for c in FEATURES_C})
    columns.update({c: pa.array(v) for c, v in D.items()})
    table = pa.table(columns)
    feats = set(table.column_names) - {"playlist_id", "track_id"}
    if feats != WHITELIST:
        raise RuntimeError(f"Features hors liste blanche : {sorted(feats ^ WHITELIST)}")
    # Le label est ajouté EN DERNIER, après toutes les features.
    t = truth(split)
    if t is not None:
        pairs = pa.table({"playlist_id": t.target_pairs["playlist_id"].astype(str).to_numpy(),
                          "track_id": t.target_pairs["track_id"].astype(str).to_numpy(),
                          "label": np.ones(len(t.target_pairs), np.int8)})
        table = table.join(pairs, ["playlist_id", "track_id"], join_type="left outer")
        table = table.set_column(table.schema.get_field_index("label"), "label",
                                 pc.fill_null(table["label"], 0))
        table = table.sort_by([("playlist_id", "ascending"), ("pool_pos", "ascending")])
    pq.write_table(table, OUT / f"features_{split}.parquet")
    pos_rate = (pc.sum(table["label"]).as_py() / table.num_rows) if t is not None else float("nan")
    log(f"features_{split} : {table.num_rows:,} lignes, {len(feats)} features, "
        f"{pos_rate:.2%} de positifs ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- 4. contrôle anti-fuite
def check_leakage(sample=400_000):
    """Compare chaque feature entre rank et valid : distribution et pouvoir prédictif (AUC).

    Une feature qui fuit (calculée avec des playlists rank) serait nettement plus
    prédictive sur rank que sur valid. On signale tout écart d'AUC > 0,02.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(SEED)
    rows = []
    frames = {}
    for split in ("rank", "valid"):
        table = pq.read_table(OUT / f"features_{split}.parquet", columns=[*sorted(WHITELIST), "label"])
        take = np.sort(rng.choice(table.num_rows, min(sample, table.num_rows), replace=False))
        frames[split] = table.take(take).to_pandas()
    for f in sorted(WHITELIST):
        r = {"feature": f}
        for split, df in frames.items():
            x = df[f].to_numpy(dtype=np.float64)
            y = df["label"].to_numpy()
            m = np.isfinite(x)
            r[f"moy_{split}"] = float(np.nanmean(x)) if m.any() else np.nan
            r[f"auc_{split}"] = (roc_auc_score(y[m], x[m]) if m.sum() > 100 and len(set(y[m])) == 2 else np.nan)
        r["ecart_auc"] = r["auc_rank"] - r["auc_valid"]
        rows.append(r)
    table = pd.DataFrame(rows).set_index("feature")
    table["alerte"] = np.where(table["ecart_auc"].abs() > 0.02, "⚠", "")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(table.to_string())
    table.to_csv(OUT / "leakage_check.csv")
    flagged = table.index[table["alerte"] != ""].tolist()
    log(f"contrôle anti-fuite : {len(flagged)} feature(s) signalée(s) {flagged}")
    return flagged


# ---------------------------------------------------------------- 5. LightGBM
def _load(split, columns):
    cols = ["playlist_id", "track_id", *columns] + (["label"] if split != "test" else [])
    return pq.read_table(OUT / f"features_{split}.parquet", columns=list(dict.fromkeys(cols))).to_pandas()


def _top50(df, scores):
    df = df[["playlist_id", "track_id"]].assign(score=scores)
    df = df.sort_values(["playlist_id", "score", "track_id"], ascending=[True, False, True], kind="stable")
    return df.groupby("playlist_id", sort=False).head(K)


def _finalize(top, split):
    from src.candidates.popularity import top_tracks
    from src.submit import fill_to_50

    inputs = load_inputs(split)
    popular = top_tracks(reference=ReferencePlaylists())["track_id"].tolist()
    return fill_to_50(top, inputs, popular)


def _bootstrap(a, b, n=1000):
    """IC 95 % de score(a) − score(b) par rééchantillonnage des playlists (appariées)."""
    from src.evaluate import harmonic_mean

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = []
    for row in idx:
        sa = harmonic_mean(a["ndcg"].to_numpy()[row].mean(), a["recall"].to_numpy()[row].mean())
        sb = harmonic_mean(b["ndcg"].to_numpy()[row].mean(), b["recall"].to_numpy()[row].mean())
        diffs.append(sa - sb)
    return np.percentile(diffs, [2.5, 50, 97.5])


def _rrf_reference():
    """Prédictions RRF retenues par la campagne (0,1675), pour la comparaison appariée."""
    from src.candidates import generate as run_rrf
    from src.candidates.popularity import top_tracks

    report = json.loads((UNION / "validation.json").read_text(encoding="utf8"))
    winner = report["winner"]
    inputs = load_inputs("valid")
    popular = top_tracks(reference=ReferencePlaylists())["track_id"].tolist()
    return run_rrf._rank_configurations(UNION / "union_valid.parquet", inputs,
                                        {winner: report["weights"][winner]}, popular)[winner]


def train(versions=("v1", "v2", "v3")):
    import lightgbm as lgb
    from src.score import load_valid, per_playlist, score_by_scenario

    t0 = time.time()
    all_feats = VERSIONS["v3"]
    rank = _load("rank", all_feats)
    scen = rank.groupby("playlist_id", sort=False)["scenario"].first()
    rng = np.random.default_rng(SEED)
    # Découpe 90/10 de rank PAR PLAYLIST, stratifiée par scénario (arrêt anticipé sur les 10 %).
    holdout = set()
    for _, ids in scen.groupby(scen):
        ids = ids.index.to_numpy()
        holdout.update(rng.choice(ids, max(1, len(ids) // 10), replace=False).tolist())
    is_hold = rank["playlist_id"].isin(holdout).to_numpy()
    fit, hold = rank[~is_hold], rank[is_hold]
    # Sous-échantillonnage des négatifs (entraînement seulement) : tous les positifs + NEGATIVES négatifs.
    noise = rng.random(len(fit))
    neg_rank = pd.Series(noise).where(fit["label"].to_numpy() == 0).groupby(fit["playlist_id"].to_numpy()).rank()
    keep = (fit["label"].to_numpy() == 1) | (neg_rank.to_numpy() <= NEGATIVES)
    fit = fit[keep]
    groups_fit = fit.groupby("playlist_id", sort=False).size().to_numpy()
    groups_hold = hold.groupby("playlist_id", sort=False).size().to_numpy()
    log(f"entraînement : {len(groups_fit):,} playlists / {len(fit):,} lignes ({fit['label'].mean():.2%} positifs) ; "
        f"arrêt anticipé : {len(groups_hold):,} playlists / {len(hold):,} lignes")
    del rank
    gc.collect()

    valid_df = _load("valid", all_feats)
    valid_truth = load_valid()
    rrf_pred = _rrf_reference()
    rrf_pp = per_playlist(rrf_pred, valid_truth)
    results, models = {}, {}
    for version in versions:
        feats = VERSIONS[version]
        model = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=3000, learning_rate=0.05, num_leaves=63,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, lambdarank_truncation_level=K + 10, random_state=SEED,
            n_jobs=8, verbose=-1)
        t1 = time.time()
        model.fit(fit[feats], fit["label"], group=groups_fit,
                  eval_set=[(hold[feats], hold["label"])], eval_group=[groups_hold],
                  eval_at=[K], categorical_feature=["scenario"] if "scenario" in feats else "auto",
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        best_it = model.best_iteration_
        hold_ndcg = model.best_score_["valid_0"][f"ndcg@{K}"]
        pred = _finalize(_top50(valid_df, model.predict(valid_df[feats], num_iteration=best_it)), "valid")
        table = score_by_scenario(pred, valid_truth)
        ci = _bootstrap(per_playlist(pred, valid_truth), rrf_pp)
        importance = pd.Series(model.booster_.feature_importance("gain"), index=feats)
        results[version] = {"score": float(table.loc["ALL", "score"]), "ndcg@50": float(table.loc["ALL", "ndcg@50"]),
                            "recall@50": float(table.loc["ALL", "recall@50"]), "iterations": int(best_it),
                            "holdout_ndcg@50_pool": float(hold_ndcg), "gain_vs_rrf_ci95": ci.tolist(),
                            "by_scenario": table["score"].to_dict(),
                            "top_features": (importance / importance.sum()).sort_values(ascending=False).head(12).round(4).to_dict()}
        models[version] = model
        model.booster_.save_model(str(OUT / f"model_{version}.txt"), num_iteration=best_it)
        log(f"{version} ({len(feats)} features) : valid {results[version]['score']:.4f} "
            f"(RRF 0.1675) ; gain IC95 [{ci[0]:+.4f}, {ci[2]:+.4f}] ; {best_it} arbres ({time.time() - t1:.0f}s)")
    rrf_table = score_by_scenario(rrf_pred, valid_truth)
    results["rrf"] = {"score": float(rrf_table.loc["ALL", "score"]), "by_scenario": rrf_table["score"].to_dict()}
    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8")
    comp = pd.DataFrame({v: r["by_scenario"] for v, r in results.items()})
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(comp.to_string())
    log(f"entraînements terminés ({time.time() - t0:.0f}s)")
    return results


def submit(version=None):
    import lightgbm as lgb
    from src.evaluate import predictions
    from src.submit import check_submission, write_submission

    results = json.loads((OUT / "results.json").read_text(encoding="utf8"))
    candidates = {v: r for v, r in results.items() if v != "rrf"}
    version = version or max(candidates, key=lambda v: candidates[v]["score"])
    r = candidates[version]
    if r["gain_vs_rrf_ci95"][0] <= 0:
        raise SystemExit(f"{version} ne bat pas nettement le RRF (IC95 {r['gain_vs_rrf_ci95']}) : "
                         "garder submission_rrf.csv.")
    booster = lgb.Booster(model_file=str(OUT / f"model_{version}.txt"))
    test = _load("test", VERSIONS[version])
    sub = _finalize(_top50(test, booster.predict(test[VERSIONS[version]])), "test")
    inputs = load_inputs("test")
    path = SUBMISSIONS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_lgbm_{version}.csv"
    write_submission(sub, path, inputs, n_playlists=config.N_TEST_PLAYLISTS)
    check_submission(path, inputs)
    predictions(path, {pid: (set(t),) for pid, t in inputs[["playlist_id", "tracks"]].itertuples(index=False)})
    log(f"{path} : {len(sub):,} lignes, check_submission et evaluate.predictions OK "
        f"(valid {r['score']:.4f}, IC95 gain {r['gain_vs_rrf_ci95']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("pool", "tracks", "features", "check", "train", "submit", "all"))
    parser.add_argument("--version")
    args = parser.parse_args()
    reference = check_reference()
    log(f"référence vérifiée : {len(reference.excluded):,} playlists exclues (valid ∪ rank)")
    if args.step in ("pool", "all"):
        for split in SPLITS:
            build_pool(split)
    if args.step in ("tracks", "all"):
        build_tracks(reference)
    if args.step in ("features", "all"):
        for split in SPLITS:
            build_features(split)
            gc.collect()
    if args.step in ("check", "all"):
        check_leakage()
    if args.step in ("train", "all"):
        train()
    if args.step == "submit":
        submit(args.version)


if __name__ == "__main__":
    main()
