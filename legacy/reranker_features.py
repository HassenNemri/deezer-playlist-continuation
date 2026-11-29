"""
Feature engineering pour le reranker (LightGBM lambdarank) du data challenge Deezer.

Entrée  : des playlists (playlist_id, title, tracks = seeds) et des candidats
          (playlist_id, song_id, + colonnes libres venant des générateurs, ex. rank_collab).
Sortie  : un DataFrame polars, une ligne par couple (playlist, candidat), trié par playlist,
          avec ~45 features, le label (si la vérité est fournie) et de quoi construire les groupes.

Trois familles de features :
  * morceau   : popularité, fréquence dans le train, position moyenne, taille artiste/album...
  * playlist  : nb de seeds, titre présent, cohésion des seeds, diversité artistes...
  * couple    : similarités collab/audio (profil, dernier seed, max, moyenne), co-occurrence
                (somme, normalisée, max, couverture), même artiste/album, co-occurrence d'artistes,
                affinité titre -> morceau, écarts de popularité, rangs dans le groupe.

ANTI-FUITE : TrainStats (co-occurrence, titres, fréquences) doit être calculé sur des playlists
DISJOINTES de celles qui servent à entraîner le reranker (voir make_holdout). Pour le test final,
on recalcule TrainStats sur tout le train.

Usage minimal :
    cat   = Catalog.from_parquet("tracks/tracks_metadata-*.parquet",
                                 "embeddings-audio/tracks_audio_embeddings-*.parquet")
    train = read_parquets("playlists/train/playlists_train-*.parquet")
    fit_pl, holdout_pl, truth = make_holdout(train, n_holdout=10_000, scenarios=SCENARIOS)
    stats = TrainStats(cat, fit_pl)
    feats = build_features(holdout_pl, candidates, cat, stats, truth=truth)
"""
from __future__ import annotations

import glob
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp

ID_COLS = ("playlist_id", "song_id")


# --------------------------------------------------------------------------------------
# Chargement
# --------------------------------------------------------------------------------------
def read_parquets(pattern: str, columns: list[str] | None = None) -> pl.DataFrame:
    """Lit toutes les partitions d'un jeu de données et garde les ids en chaînes."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    df = pl.concat([pl.read_parquet(f, columns=columns) for f in files], how="vertical_relaxed")
    casts = []
    for c in ("playlist_id", "song_id", "album_id", "artist_id", "lyrics_id"):
        if c in df.columns:
            casts.append(pl.col(c).cast(pl.Utf8))
    if "tracks" in df.columns:
        casts.append(pl.col("tracks").cast(pl.List(pl.Utf8)))
    return df.with_columns(casts) if casts else df


def _dequantize(emb: pl.Series, scale: pl.Series, n: int) -> tuple[np.ndarray, np.ndarray]:
    """int8 x scale -> float32, normalisé L2. Lignes manquantes = 0. Renvoie (E, has_emb)."""
    lens = emb.list.len().fill_null(0).to_numpy()
    has = (lens > 0) & scale.is_not_null().to_numpy()
    if not has.any():
        return np.zeros((n, 1), np.float32), has
    d = int(np.bincount(lens[has]).argmax())
    has &= lens == d  # on ignore les vecteurs de dimension incohérente
    E = np.zeros((n, d), np.float32)
    vals = emb.filter(pl.Series(has)).explode().to_numpy().astype(np.float32).reshape(-1, d)
    vals *= scale.filter(pl.Series(has)).to_numpy().astype(np.float32)[:, None]
    norms = np.linalg.norm(vals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    E[has] = vals / norms
    return E, has


def norm_title(s: str | None) -> str:
    """minuscules, sans accents ni ponctuation/emojis, espaces compactés."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_titles(col: pl.Series) -> list[str]:
    return [norm_title(t) for t in col.to_list()]


# --------------------------------------------------------------------------------------
# Catalogue (métadonnées + embeddings)
# --------------------------------------------------------------------------------------
class Catalog:
    def __init__(self, meta: pl.DataFrame, audio: pl.DataFrame | None = None):
        meta = meta.unique("song_id", keep="first", maintain_order=True)
        self.n = meta.height
        self.song_ids = meta["song_id"].to_numpy()
        self.index = pl.DataFrame(
            {"song_id": meta["song_id"], "tidx": np.arange(self.n, dtype=np.int32)}
        )
        codes = meta.select(
            (pl.col("artist_id").fill_null("?").rank("dense") - 1).alias("a"),
            (pl.col("album_id").fill_null("?").rank("dense") - 1).alias("b"),
        )
        self.artist = codes["a"].to_numpy().astype(np.int32)
        self.album = codes["b"].to_numpy().astype(np.int32)
        self.n_artists = int(self.artist.max()) + 1
        self.n_albums = int(self.album.max()) + 1
        self.artist_size = np.bincount(self.artist, minlength=self.n_artists)[self.artist]
        self.album_size = np.bincount(self.album, minlength=self.n_albums)[self.album]

        pop = meta["popularity_rank"].fill_null(0).to_numpy().astype(np.float32)
        self.pop = np.where(pop > 0, pop / 1e6, np.nan).astype(np.float32)  # 0..1, NaN = non classé
        self.has_lyrics = (
            meta["lyrics_id"].is_not_null().to_numpy() if "lyrics_id" in meta.columns
            else np.zeros(self.n, bool)
        )
        self.collab, self.has_collab = _dequantize(
            meta["collaborative_embedding"], meta["collaborative_embedding_scale"], self.n
        )
        if audio is not None:
            a = self.index.join(audio, on="song_id", how="left").sort("tidx")
            self.audio, self.has_audio = _dequantize(
                a["audio_embedding"], a["audio_embedding_scale"], self.n
            )
        else:
            self.audio, self.has_audio = None, np.zeros(self.n, bool)

    @classmethod
    def from_parquet(cls, meta_pattern: str, audio_pattern: str | None = None) -> "Catalog":
        meta = read_parquets(meta_pattern)
        audio = read_parquets(audio_pattern) if audio_pattern else None
        return cls(meta, audio)

    def encode(self, tracks: pl.Series) -> list[np.ndarray]:
        """Liste de song_id -> liste d'index entiers (ordre conservé, inconnus retirés)."""
        n_rows = len(tracks)
        ex = (
            pl.DataFrame({"tracks": tracks})
            .with_row_index("row")
            .explode("tracks")
            .with_columns(pl.int_range(pl.len()).alias("ord"))
            .join(self.index, left_on="tracks", right_on="song_id", how="inner")
            .sort("ord")
        )
        rows = ex["row"].to_numpy()
        idx = ex["tidx"].to_numpy()
        counts = np.bincount(rows, minlength=n_rows)
        return np.split(idx, np.cumsum(counts)[:-1])


# --------------------------------------------------------------------------------------
# Statistiques apprises sur les playlists "fit" (jamais sur celles du reranker)
# --------------------------------------------------------------------------------------
class TrainStats:
    def __init__(self, cat: Catalog, fit_pl: pl.DataFrame, min_title_count: int = 3,
                 min_token_count: int = 5):
        seqs = cat.encode(fit_pl["tracks"])
        lens = np.array([len(s) for s in seqs])
        N = len(seqs)
        self.N = N
        rows = np.repeat(np.arange(N), lens)
        cols = np.concatenate(seqs) if N else np.array([], int)

        X = sp.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(N, cat.n))
        X.sum_duplicates()
        X.data[:] = 1.0
        self.Xc = X.tocsc()  # slicing par colonnes (morceaux) rapide
        self.n_pl = np.asarray(X.sum(0)).ravel().astype(np.float32)

        # position relative moyenne (0 = début, 1 = fin) et longueur moyenne des playlists hôtes
        rel = np.concatenate([np.arange(l) / max(l - 1, 1) for l in lens]) if N else np.array([])
        occ = np.bincount(cols, minlength=cat.n).astype(np.float32)
        safe = np.maximum(occ, 1)
        self.mean_pos = np.where(occ > 0, np.bincount(cols, rel, cat.n) / safe, np.nan).astype(np.float32)
        self.mean_len = np.where(
            occ > 0, np.bincount(cols, np.repeat(lens, lens).astype(float), cat.n) / safe, np.nan
        ).astype(np.float32)
        if "nb_favorites" in fit_pl.columns:
            fav = np.log1p(fit_pl["nb_favorites"].fill_null(0).to_numpy().astype(float))
            self.mean_logfav = np.where(
                occ > 0, np.bincount(cols, np.repeat(fav, lens), cat.n) / safe, np.nan
            ).astype(np.float32)
        else:
            self.mean_logfav = np.full(cat.n, np.nan, np.float32)

        # co-occurrence d'artistes : playlists x artistes binaire
        Xa = sp.csr_matrix(
            (np.ones(len(cols), np.float32), (rows, cat.artist[cols])), shape=(N, cat.n_artists)
        )
        Xa.sum_duplicates()
        Xa.data[:] = 1.0
        self.Xa_c = Xa.tocsc()
        self.n_pl_artist = np.asarray(Xa.sum(0)).ravel().astype(np.float32)

        # titres : exact (normalisé) et par token -> matrices titre x morceau
        titles = _norm_titles(fit_pl["title"]) if "title" in fit_pl.columns else [""] * N
        self.title_vocab, self.title_count, self.T_title = self._title_matrix(
            [[t] if t else [] for t in titles], X, min_title_count
        )
        self.tok_vocab, self.tok_count, self.T_tok = self._title_matrix(
            [t.split() for t in titles], X, min_token_count
        )

    @staticmethod
    def _title_matrix(docs: list[list[str]], X: sp.csr_matrix, min_count: int):
        from collections import Counter

        cnt = Counter(w for d in docs for w in set(d))
        vocab = {w: i for i, (w, c) in enumerate(cnt.items()) if c >= min_count}
        vocab = {w: i for i, w in enumerate(vocab)}
        r, c = [], []
        for i, d in enumerate(docs):
            for w in set(d):
                j = vocab.get(w)
                if j is not None:
                    r.append(i)
                    c.append(j)
        P = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(X.shape[0], len(vocab)))
        counts = np.asarray(P.sum(0)).ravel().astype(np.float32)
        T = (P.T @ X).tocsr()  # T[titre, morceau] = nb de playlists avec ce titre contenant le morceau
        return vocab, counts, T


# --------------------------------------------------------------------------------------
# Simulation des scénarios du test sur le train
# --------------------------------------------------------------------------------------
@dataclass
class Scenario:
    n_seeds: int
    with_title: bool
    weight: float
    seeds: str = "first"  # "first" = k premiers morceaux, "random" = k morceaux au hasard


def estimate_scenarios(test_input: pl.DataFrame) -> pl.DataFrame:
    """Proportions (nb de seeds, titre présent) observées dans le test, pour calquer la validation."""
    return (
        test_input.select(
            pl.col("tracks").list.len().alias("n_seeds"),
            (pl.col("title").is_not_null() & (pl.col("title").str.strip_chars() != "")).alias("with_title"),
        )
        .group_by("n_seeds", "with_title")
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum()).alias("weight"))
        .sort("len", descending=True)
    )


def make_holdout(train: pl.DataFrame, n_holdout: int, scenarios: list[Scenario],
                 seed: int = 0, min_hidden: int = 1):
    """Coupe le train en (fit_pl, holdout_pl, truth).

    holdout_pl a le schéma du test (playlist_id, title, tracks=seeds) ; truth associe
    playlist_id -> liste des morceaux cachés.
    """
    rng = np.random.default_rng(seed)
    w = np.array([s.weight for s in scenarios], float)
    w /= w.sum()
    perm = rng.permutation(train.height)
    hold_idx, fit_idx = perm[:n_holdout], perm[n_holdout:]
    hold = train[hold_idx]
    pids, titles, seeds_l, truth_l = [], [], [], []
    for pid, title, tracks in zip(hold["playlist_id"].to_list(), hold["title"].to_list(), hold["tracks"].to_list()):
        sc = scenarios[rng.choice(len(scenarios), p=w)]
        tracks = list(dict.fromkeys(t for t in (tracks or []) if t))  # dédoublonné, comme la baseline
        k = min(sc.n_seeds, len(tracks) - min_hidden)  # playlists courtes : on garde >= 1 caché
        if k < 0:
            continue
        if sc.seeds == "random" and k:
            pos = np.sort(rng.choice(len(tracks), k, replace=False))
            mask = np.zeros(len(tracks), bool)
            mask[pos] = True
            s = [t for t, m in zip(tracks, mask) if m]
            h = [t for t, m in zip(tracks, mask) if not m]
        else:
            s, h = tracks[:k], tracks[k:]
        pids.append(pid)
        titles.append(title if sc.with_title else None)
        seeds_l.append(s)
        truth_l.append(h)
    holdout_pl = pl.DataFrame(
        {"playlist_id": pids, "title": titles, "tracks": seeds_l},
        schema={"playlist_id": pl.Utf8, "title": pl.Utf8, "tracks": pl.List(pl.Utf8)},
    )
    truth = pl.DataFrame(
        {"playlist_id": pids, "truth": truth_l},
        schema={"playlist_id": pl.Utf8, "truth": pl.List(pl.Utf8)},
    )
    return train[fit_idx], holdout_pl, truth


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def _emb_block(E, has, seeds, cand, w, prefix):
    """cos(profil pondéré), cos(dernier seed), max et moyenne des cos aux seeds."""
    nc = len(cand)
    out = {f"{prefix}_{k}": np.full(nc, np.nan, np.float32) for k in ("profile", "last", "max", "mean")}
    s_ok = has[seeds]
    if E is None or not s_ok.any():
        return out, np.nan
    S, ws = E[seeds[s_ok]], w[s_ok]
    prof = (ws[:, None] * S).sum(0)
    cohesion = float(np.linalg.norm(S.mean(0)))  # 1 = seeds très homogènes
    nrm = np.linalg.norm(prof)
    C = E[cand]
    sims = C @ S.T  # (nc, ns)
    miss = ~has[cand]
    vals = {
        "profile": C @ (prof / nrm) if nrm > 0 else np.full(nc, np.nan),
        "last": sims[:, -1],
        "max": sims.max(1),
        "mean": sims.mean(1),
    }
    for k, v in vals.items():
        v = v.astype(np.float32)
        v[miss] = np.nan
        out[f"{prefix}_{k}"] = v
    return out, cohesion


def _cooc_block(stats: TrainStats, seeds, cand, w):
    """Co-occurrence playlist calculée à la volée : M = X[:,cand]^T X[:,seeds] (pas de matrice CxC)."""
    nc, ns = len(cand), len(seeds)
    if ns == 0:
        return {k: np.full(nc, np.nan, np.float32) for k in
                ("cooc_sum", "cooc_norm", "cooc_max", "cooc_cover", "cooc_last", "cooc_wsum")}
    M = (stats.Xc[:, cand].T @ stats.Xc[:, seeds]).toarray().astype(np.float32)  # (nc, ns)
    same = cand[:, None] == seeds[None, :]
    M[same] = 0.0
    n_c = np.maximum(stats.n_pl[cand], 1)[:, None]
    n_s = np.maximum(stats.n_pl[seeds], 1)[None, :]
    Mn = M / np.sqrt(n_c * n_s)
    return {
        "cooc_sum": M.sum(1),
        "cooc_norm": Mn.sum(1),
        "cooc_max": Mn.max(1),
        "cooc_cover": (M > 0).mean(1).astype(np.float32),  # part des seeds qui co-occurrent
        "cooc_last": Mn[:, -1],
        "cooc_wsum": Mn @ w,  # pondéré position (derniers seeds plus forts)
    }


def _artist_cooc(stats: TrainStats, cat: Catalog, seeds, cand):
    nc = len(cand)
    if len(seeds) == 0:
        return np.full(nc, np.nan, np.float32)
    sa = np.unique(cat.artist[seeds])
    ca = cat.artist[cand]
    ua, inv = np.unique(ca, return_inverse=True)
    M = (stats.Xa_c[:, ua].T @ stats.Xa_c[:, sa]).toarray().astype(np.float32)
    M[ua[:, None] == sa[None, :]] = 0.0
    n_c = np.maximum(stats.n_pl_artist[ua], 1)[:, None]
    n_s = np.maximum(stats.n_pl_artist[sa], 1)[None, :]
    return (M / np.sqrt(n_c * n_s)).mean(1)[inv].astype(np.float32)


def _title_block(stats: TrainStats, cat: Catalog, title_n: str, cand):
    nc = len(cand)
    nan = np.full(nc, np.nan, np.float32)
    out = {"title_rate": nan.copy(), "title_lift": nan.copy(), "tok_rate_mean": nan.copy(),
           "tok_rate_max": nan.copy(), "title_collab_cos": nan.copy()}
    if not title_n:
        return out, np.nan, 0
    base = np.maximum(stats.n_pl[cand], 0.5) / max(stats.N, 1)
    j = stats.title_vocab.get(title_n)
    title_freq = 0.0
    row = None
    if j is not None:
        title_freq = float(stats.title_count[j])
        row = stats.T_title[j]
        r = row[:, cand].toarray().ravel() / title_freq
        out["title_rate"] = r.astype(np.float32)
        out["title_lift"] = np.log((r + 1e-6) / base).astype(np.float32)
    toks = [stats.tok_vocab[t] for t in title_n.split() if t in stats.tok_vocab]
    if toks:
        R = stats.T_tok[toks][:, cand].toarray() / stats.tok_count[toks][:, None]
        out["tok_rate_mean"] = R.mean(0).astype(np.float32)
        out["tok_rate_max"] = R.max(0).astype(np.float32)
        if row is None:
            row = stats.T_tok[toks].sum(0)
            row = sp.csr_matrix(row)
    # profil collab du titre : moyenne des embeddings des morceaux typiques du titre (utile à 0 seed)
    if row is not None and row.nnz:
        r = sp.csr_matrix(row)
        top = np.argsort(-r.data)[:200]
        idx, wt = r.indices[top], r.data[top]
        v = (wt[:, None] * cat.collab[idx]).sum(0)
        nv = np.linalg.norm(v)
        if nv > 0:
            s = (cat.collab[cand] @ (v / nv)).astype(np.float32)
            s[~cat.has_collab[cand]] = np.nan
            out["title_collab_cos"] = s
    return out, title_freq, len(toks)


def _rank_pct(x: np.ndarray) -> np.ndarray:
    """Rang décroissant normalisé dans le groupe (0 = meilleur), NaN en dernier."""
    x = np.where(np.isnan(x), -np.inf, x)
    order = np.argsort(-x, kind="stable")
    r = np.empty(len(x), np.float32)
    r[order] = np.arange(len(x)) / max(len(x) - 1, 1)
    return r


RANK_COLS = ("collab_profile", "cooc_norm", "cooc_wsum", "title_rate", "tok_rate_mean", "audio_profile")


def build_features(playlists: pl.DataFrame, candidates: pl.DataFrame, cat: Catalog,
                   stats: TrainStats, truth: pl.DataFrame | None = None,
                   decay: float = 0.9, verbose: int = 1000, lyrics=None) -> pl.DataFrame:
    """playlists : playlist_id, title, tracks (seeds)  |  candidates : playlist_id, song_id, [extras]

    lyrics accepte un LyricsFeatures chargé pour le découpage d’apprentissage courant.
    Les colonnes extras des candidats (ex. rank_collab, score_cooc, src_title...) sont recopiées
    telles quelles : ce sont souvent de très bonnes features.
    """
    extra_cols = [c for c in candidates.columns if c not in ID_COLS]
    cands = (
        candidates.with_columns(pl.col("playlist_id").cast(pl.Utf8), pl.col("song_id").cast(pl.Utf8))
        .unique(["playlist_id", "song_id"], keep="first", maintain_order=True)
        .join(cat.index, on="song_id", how="inner", maintain_order="left")
    )
    groups = {k[0]: g for k, g in cands.group_by("playlist_id", maintain_order=True)}
    seeds_all = cat.encode(playlists["tracks"])
    visible_ids = playlists["tracks"].to_list() if lyrics is not None else None
    titles = _norm_titles(playlists["title"]) if "title" in playlists.columns else [""] * playlists.height
    truth_map = (
        {p: set(t) for p, t in zip(truth["playlist_id"], truth["truth"])} if truth is not None else None
    )

    blocks = []
    for i, pid in enumerate(playlists["playlist_id"].to_list()):
        g = groups.get(pid)
        if g is None or g.height == 0:
            continue
        cand = g["tidx"].to_numpy()
        seeds = seeds_all[i]
        ns, nc = len(seeds), len(cand)
        w = decay ** (ns - 1 - np.arange(ns)) if ns else np.zeros(0)
        w = (w / w.sum()).astype(np.float32) if ns else w
        f: dict[str, np.ndarray] = {}
        if lyrics is not None:
            f.update(lyrics.features(visible_ids[i] or [], g["song_id"].to_list()))

        # --- couple : embeddings
        e, coh_c = _emb_block(cat.collab, cat.has_collab, seeds, cand, w, "collab")
        f.update(e)
        e, coh_a = _emb_block(cat.audio, cat.has_audio, seeds, cand, w, "audio")
        f.update(e)
        # --- couple : co-occurrence
        f.update(_cooc_block(stats, seeds, cand, w))
        f["artist_cooc"] = _artist_cooc(stats, cat, seeds, cand)
        # --- couple : même artiste / album
        if ns:
            sa, sb = cat.artist[seeds], cat.album[seeds]
            ua, ca = np.unique(sa, return_counts=True)
            ub, cb = np.unique(sb, return_counts=True)
            a_cnt = dict(zip(ua, ca))
            b_cnt = dict(zip(ub, cb))
            f["same_artist_n"] = np.array([a_cnt.get(a, 0) for a in cat.artist[cand]], np.float32)
            f["same_album_n"] = np.array([b_cnt.get(b, 0) for b in cat.album[cand]], np.float32)
            f["same_artist_frac"] = f["same_artist_n"] / ns
            f["same_artist_last"] = (cat.artist[cand] == sa[-1]).astype(np.float32)
            f["same_album_last"] = (cat.album[cand] == sb[-1]).astype(np.float32)
        else:
            for k in ("same_artist_n", "same_album_n", "same_artist_frac", "same_artist_last", "same_album_last"):
                f[k] = np.full(nc, np.nan, np.float32)
        # --- couple : titre
        tb, title_freq, n_tok = _title_block(stats, cat, titles[i], cand)
        f.update(tb)
        # --- couple : écarts de popularité / fréquence
        s_pop = np.nanmean(cat.pop[seeds]) if ns and np.isfinite(cat.pop[seeds]).any() else np.nan
        s_lnpl = float(np.log1p(stats.n_pl[seeds]).mean()) if ns else np.nan
        f["pop_diff"] = (cat.pop[cand] - s_pop).astype(np.float32)
        f["lognpl_diff"] = (np.log1p(stats.n_pl[cand]) - s_lnpl).astype(np.float32)

        # --- morceau
        f["pop"] = cat.pop[cand]
        f["log_npl"] = np.log1p(stats.n_pl[cand]).astype(np.float32)
        f["log_npl_artist"] = np.log1p(stats.n_pl_artist[cat.artist[cand]]).astype(np.float32)
        f["mean_pos"] = stats.mean_pos[cand]
        f["mean_len"] = stats.mean_len[cand]
        f["mean_logfav"] = stats.mean_logfav[cand]
        f["log_artist_size"] = np.log1p(cat.artist_size[cand]).astype(np.float32)
        f["log_album_size"] = np.log1p(cat.album_size[cand]).astype(np.float32)
        f["has_lyrics"] = cat.has_lyrics[cand].astype(np.float32)
        f["has_collab"] = cat.has_collab[cand].astype(np.float32)

        # --- playlist (constantes dans le groupe, mais elles conditionnent les autres features)
        const = {
            "pl_n_seeds": ns,
            "pl_has_title": float(bool(titles[i])),
            "pl_title_freq": np.log1p(title_freq) if titles[i] else np.nan,
            "pl_title_ntok": n_tok,
            "pl_n_cands": nc,
            "pl_artist_div": len(np.unique(cat.artist[seeds])) / ns if ns else np.nan,
            "pl_album_div": len(np.unique(cat.album[seeds])) / ns if ns else np.nan,
            "pl_seed_pop": s_pop,
            "pl_seed_lognpl": s_lnpl,
            "pl_collab_cohesion": coh_c,
            "pl_audio_cohesion": coh_a,
        }
        for k, v in const.items():
            f[k] = np.full(nc, v, np.float32)

        # --- rangs dans le groupe
        for c in RANK_COLS:
            if c in f:
                f[f"rk_{c}"] = _rank_pct(f[c])

        df = pl.DataFrame(f).with_columns(
            pl.Series("playlist_id", [pid] * nc, pl.Utf8),
            pl.Series("song_id", cat.song_ids[cand], pl.Utf8),
        )
        if extra_cols:
            df = pl.concat([df, g.select(extra_cols)], how="horizontal")
        if truth_map is not None:
            t = truth_map.get(pid, set())
            df = df.with_columns(pl.Series("label", [int(s in t) for s in cat.song_ids[cand]], pl.Int8))
        blocks.append(df)
        if verbose and (i + 1) % verbose == 0:
            print(f"{i + 1}/{playlists.height} playlists")

    out = pl.concat(blocks, how="vertical_relaxed")
    front = ["playlist_id", "song_id"] + (["label"] if truth_map is not None else [])
    return out.select(front + [c for c in out.columns if c not in front])


def build_features_chunked(playlists, candidates, cat, stats, out_dir, truth=None, chunk=1000, **kw):
    """Même chose, écrit un parquet par paquet de `chunk` playlists (pour ~7M lignes)."""
    import os

    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for k in range(0, playlists.height, chunk):
        part = playlists[k: k + chunk]
        c = candidates.filter(pl.col("playlist_id").is_in(part["playlist_id"].implode()))
        p = os.path.join(out_dir, f"features_{k // chunk:05d}.parquet")
        build_features(part, c, cat, stats, truth=truth, verbose=0, **kw).write_parquet(p)
        paths.append(p)
        print(f"{min(k + chunk, playlists.height)}/{playlists.height} -> {p}")
    return paths


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("playlist_id", "song_id", "label")]


def group_sizes(df: pl.DataFrame) -> np.ndarray:
    """Tailles de groupes pour LightGBM (df doit être trié/contigu par playlist, ce que build_features garantit)."""
    return df.group_by("playlist_id", maintain_order=True).len()["len"].to_numpy()
