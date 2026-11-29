"""
Baseline « embeddings collaboratifs » pour la complétion de playlists (Data challenge Deezer).

Pipeline
  1. Déquantification : vecteur = collaborative_embedding (int8) * collaborative_embedding_scale
  2. Normalisation L2 (produit scalaire = cosinus)
  3. Profil de playlist = moyenne pondérée des seeds, poids decay^(distance à la fin)
  4. Recherche des plus proches voisins avec FAISS (IndexFlatIP), seeds exclues
  5. Repli : morceaux les plus fréquents des playlists du train de même titre normalisé,
     puis popularité (fréquence dans le train) pour compléter jusqu'à K

Modes
  validate   : évalue les playlists masquées par src.make_valid.
  submit     : prédit les 7 000 playlists du test, CSV playlist_id,rank,track_id (50 par playlist).
  candidates : exporte 500 candidats par playlist pour le reranker.

Exemples
  python -m legacy.baseline_embeddings validate --data-dir dataset
  python -m legacy.baseline_embeddings submit --data-dir dataset --out submission.csv

Dépendances : pip install numpy pandas pyarrow faiss-cpu
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from heapq import nsmallest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.config import DATASET_DIR, TEST_GLOB, TRAIN_GLOB
from src.data_io import ReferencePlaylists, load_inputs, parquet_parts, write_candidate_export

try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- chargement
def read_parts(pattern: str, columns: list[str] | None = None) -> pa.Table:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Aucun fichier pour {pattern}")
    tables = [pq.read_table(f, columns=columns) for f in files]
    return pa.concat_tables(tables, promote_options="default")


def load_test(data_dir: str) -> pd.DataFrame:
    pattern = Path(data_dir) / TEST_GLOB.relative_to(DATASET_DIR)
    t = pa.concat_tables([pq.read_table(path, columns=["playlist_id", "title", "tracks"])
                          for path in parquet_parts(pattern)])
    df = t.to_pandas()
    df["playlist_id"] = df["playlist_id"].astype(str)
    df["tracks"] = df["tracks"].map(lambda x: [str(s) for s in x] if x is not None else [])
    return df


def load_collab_embeddings(data_dir: str):
    """Renvoie (song_ids np.array[str], E float32 normalisé (n, d))."""
    t = read_parts(os.path.join(data_dir, "tracks/tracks_metadata-*.parquet"),
                   ["song_id", "collaborative_embedding", "collaborative_embedding_scale"])
    emb = t.column("collaborative_embedding").combine_chunks()
    scale = t.column("collaborative_embedding_scale").combine_chunks()
    ok = pc.and_(emb.is_valid(), scale.is_valid())
    lengths = pc.list_value_length(emb)
    ok = pc.and_(ok, pc.greater(pc.fill_null(lengths, 0), 0))
    emb, scale = pc.filter(emb, ok), pc.filter(scale, ok)
    ids = pc.filter(t.column("song_id").combine_chunks(), ok)
    lengths = pc.list_value_length(emb).to_numpy()
    d = int(lengths[0])
    if not (lengths == d).all():
        raise ValueError("Embeddings de tailles différentes")
    E = pc.list_flatten(emb).to_numpy().astype(np.float32).reshape(-1, d)
    E *= scale.to_numpy(zero_copy_only=False).astype(np.float32)[:, None]
    norms = np.linalg.norm(E, axis=1)
    keep = norms > 0
    E = E[keep] / norms[keep, None]
    song_ids = np.array([str(s) for s in ids.to_pylist()], dtype=object)[keep]
    return song_ids, np.ascontiguousarray(E, dtype=np.float32)


# --------------------------------------------------------------------------- titres
_non_alnum = re.compile(r"[^a-z0-9]+")


def norm_title(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return _non_alnum.sub(" ", s).strip()


# --------------------------------------------------------------------------- modèle
class EmbeddingBaseline:
    def __init__(self, song_ids, E, reference: ReferencePlaylists, k: int = 500, decay: float = 0.9,
                 catalog: str = "train", title_top: int = 1000):
        self.k, self.decay, self.title_top = k, decay, title_top

        counts = Counter()
        for batch in reference.batches(["tracks"]):
            for tracks in batch["tracks"]:
                counts.update(set(t for t in tracks if t))
        self.popular = np.array(
            nsmallest(max(5 * k, 5000), counts, key=lambda t: (-counts[t], t)), dtype=object
        )
        self.reference = reference

        # catalogue de recherche
        if catalog == "train":
            mask = np.fromiter((s in counts for s in song_ids), dtype=bool, count=len(song_ids))
            song_ids, E = song_ids[mask], E[mask]
        del counts
        self.song_ids = song_ids
        self.id2row = {s: i for i, s in enumerate(song_ids)}
        log(f"Catalogue FAISS : {len(song_ids):,} morceaux, dim {E.shape[1]}")
        self.index = faiss.IndexFlatIP(E.shape[1])
        self.index.add(E)
        self.E = E
        self.title_lists: dict[str, np.ndarray] = {}
        self._scores = self._src = None  # remplis seulement par candidates()

    def prepare_titles(self, titles) -> None:
        """Pour chaque titre normalisé demandé : morceaux les plus fréquents des playlists du
        train ayant exactement ce titre normalisé."""
        wanted = {norm_title(t) for t in titles} - {""}
        if not wanted:
            return
        acc: dict[str, Counter] = defaultdict(Counter)
        for batch in self.reference.batches(["title", "tracks"]):
            for raw_title, tracks in batch.itertuples(index=False, name=None):
                title = norm_title(raw_title)
                if title in wanted:
                    acc[title].update(set(t for t in tracks if t))
        for title, d in acc.items():
            items = nsmallest(self.title_top, d.items(), key=lambda kv: (-kv[1], kv[0]))
            self.title_lists[title] = np.array([i for i, _ in items], dtype=object)
        log(f"Listes par titre : {len(self.title_lists):,} titres sur {len(wanted):,} demandés")

    def _profile(self, seeds: list[str]):
        rows = [self.id2row[s] for s in seeds if s in self.id2row]
        if not rows:
            return None
        n = len(seeds)
        # poids selon la position dans la playlist (le dernier morceau pèse 1)
        pos = [i for i, s in enumerate(seeds) if s in self.id2row]
        w = np.array([self.decay ** (n - 1 - p) for p in pos], dtype=np.float32)
        v = (self.E[rows] * w[:, None]).sum(0)
        nv = np.linalg.norm(v)
        return v / nv if nv > 0 else None

    def predict(self, df: pd.DataFrame, batch: int = 2048) -> list[list[str]]:
        self.prepare_titles(df["title"].tolist())
        n = len(df)
        out: list[list[str]] = [None] * n
        seeds_all = df["tracks"].tolist()
        titles = df["title"].map(norm_title).tolist()

        profiles, qidx = [], []
        for i, seeds in enumerate(seeds_all):
            p = self._profile(seeds)
            if p is not None:
                profiles.append(p)
                qidx.append(i)
        log(f"{len(qidx):,}/{n:,} playlists ont un profil embedding")

        # recherche par lots, triés par nombre de seeds pour limiter k_search
        order = sorted(range(len(qidx)), key=lambda j: len(seeds_all[qidx[j]]))
        for b in range(0, len(order), batch):
            js = order[b:b + batch]
            Q = np.stack([profiles[j] for j in js]).astype(np.float32)
            k_search = min(self.k + max(len(seeds_all[qidx[j]]) for j in js), self.index.ntotal)
            D, I = self.index.search(Q, k_search)
            for j, row, drow in zip(js, I, D):
                i = qidx[j]
                out[i] = [self.song_ids[r] for r in row if r >= 0]
                if self._scores is not None:
                    self._scores[i] = {self.song_ids[r]: float(x) for r, x in zip(row, drow) if r >= 0}

        for i in range(n):
            out[i] = self._finalize(out[i] or [], seeds_all[i], titles[i], i)
        return out

    def candidates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Export pour le reranker : playlist_id, song_id, rank_final (1 = meilleur),
        rank_collab / score_collab (NaN si le morceau ne vient pas de FAISS), src."""
        self._scores, self._src = {}, {}
        preds = self.predict(df)
        rows_pid, rows_sid, rk, rkc, sc, src = [], [], [], [], [], []
        for i, (pid, lst) in enumerate(zip(df["playlist_id"], preds)):
            scores, srcs = self._scores.get(i, {}), self._src[i]
            c = 0
            for r, t in enumerate(lst, 1):
                rows_pid.append(pid); rows_sid.append(t); rk.append(r); src.append(srcs[t])
                if srcs[t] == "collab":
                    c += 1; rkc.append(c); sc.append(scores.get(t, np.nan))
                else:
                    rkc.append(np.nan); sc.append(np.nan)
        self._scores = self._src = None
        return pd.DataFrame({"playlist_id": rows_pid, "song_id": rows_sid,
                             "rank_final": np.array(rk, dtype=np.int32),
                             "rank_collab": np.array(rkc, dtype=np.float32),
                             "score_collab": np.array(sc, dtype=np.float32),
                             "src_collab": pd.Categorical(src)})

    def _finalize(self, cands, seeds, title, i=None) -> list[str]:
        seen = set(seeds)
        res = []
        sources = [("collab", cands)]
        if title in self.title_lists:
            sources.append(("title", self.title_lists[title]))
        sources.append(("pop", self.popular))
        track_src = {} if self._src is not None else None
        for name, src in sources:
            for t in src:
                if t not in seen:
                    seen.add(t)
                    res.append(t)
                    if track_src is not None:
                        track_src[t] = name
                    if len(res) == self.k:
                        break
            if len(res) == self.k:
                break
        if track_src is not None:
            self._src[i] = track_src
        return res


# --------------------------------------------------------------------------- validation
DISCOUNTS = 1 / np.log2(np.arange(2, 52))


def metrics(pred: list[str], truth: list[str], k: int = 50, k_cand: int | None = None):
    """NDCG@50 binaire et Recall@50 comme le notebook officiel (dénominateur = tous les cachés),
    plus le rappel de la liste de candidats complète."""
    G = set(truth)
    R = len(G)
    hits = np.array([p in G for p in pred[:k]], dtype=np.float32)
    ndcg = float(hits @ DISCOUNTS[: len(hits)] / DISCOUNTS[: min(k, R)].sum())
    recall = float(hits.sum() / R)
    cand_recall = len(G.intersection(pred[:k_cand])) / R if k_cand else np.nan
    return ndcg, recall, cand_recall


def harmonic(ndcg: float, recall: float) -> float:
    return 2 * ndcg * recall / (ndcg + recall) if ndcg + recall else 0.0


def report(val: pd.DataFrame, preds, k: int, k_cand: int) -> pd.DataFrame:
    m = np.array([metrics(p, h, k, k_cand) for p, h in zip(preds, val["hidden"])])
    val = val.assign(ndcg=m[:, 0], recall=m[:, 1], cand_recall=m[:, 2])
    nd, rc = m[:, 0].mean(), m[:, 1].mean()
    log(f"SCORE {harmonic(nd, rc):.5f}  (NDCG@{k} {nd:.5f}, Recall@{k} {rc:.5f}, "
        f"rappel des {k_cand} candidats {np.nanmean(m[:, 2]):.4f}, n={len(val)})")
    log("Référence : baseline officielle XGBoost 0.0309 en local, 0.0360 au leaderboard")
    g = val.groupby(["scenario", "has_title"])
    by = g[["ndcg", "recall", "cand_recall"]].mean()
    by.insert(0, "score", [harmonic(a, b) for a, b in zip(by["ndcg"], by["recall"])])
    by["n"] = g.size()
    print(by.round(4).to_string())
    return val


# --------------------------------------------------------------------------- CLI
def write_submission(df: pd.DataFrame, preds, path: str, k: int = 50) -> None:
    """Format officiel : playlist_id,rank,track_id ; exactement k morceaux distincts par playlist."""
    rows = []
    for pid, p in zip(df["playlist_id"], preds):
        p = list(dict.fromkeys(p))[:k]
        if len(p) != k:
            raise ValueError(f"{pid} : {len(p)} recommandations au lieu de {k}")
        rows.extend((pid, r, t) for r, t in enumerate(p, 1))
    pd.DataFrame(rows, columns=["playlist_id", "rank", "track_id"]).to_csv(
        path, index=False, lineterminator="\n")
    log(f"Soumission écrite : {path} ({len(df):,} playlists, {len(rows):,} lignes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "submit", "candidates"],
                    help="candidates : écrit candidates_val.parquet (+ val_truth.parquet) "
                         "et candidates_test.parquet pour le reranker")
    ap.add_argument("--data-dir", default=str(DATASET_DIR))
    ap.add_argument("--k", type=int, default=50, help="taille de la liste soumise (officiel : 50)")
    ap.add_argument("--n-cand", type=int, default=500,
                    help="taille de la liste de candidats (export reranker, rappel en validation)")
    ap.add_argument("--decay", type=float, default=0.9)
    ap.add_argument("--catalog", choices=["train", "all"], default="train",
                    help="train = ne recommander que des morceaux vus dans le train")
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()

    if faiss is None:
        raise SystemExit("pip install faiss-cpu")
    reference = ReferencePlaylists(train_glob=Path(a.data_dir) / TRAIN_GLOB.relative_to(DATASET_DIR))
    log("Chargement des embeddings collaboratifs")
    song_ids, embeddings = load_collab_embeddings(a.data_dir)
    size = {"validate": max(a.k, a.n_cand), "submit": a.k, "candidates": a.n_cand}
    model = EmbeddingBaseline(
        song_ids, embeddings, reference, k=size[a.mode], decay=a.decay, catalog=a.catalog,
    )
    if a.mode == "submit":
        test = load_test(a.data_dir)
        write_submission(test, model.predict(test), a.out, a.k)
        return

    from src.score import load_valid

    val = load_inputs("valid")
    if a.mode == "validate":
        preds = model.predict(val)
        truth = load_valid().targets
        report(val.assign(hidden=val["playlist_id"].map(truth),
                          has_title=val["title"].ne("")), preds, a.k, a.n_cand).drop(
            columns=["tracks", "hidden"]
        ).to_csv("validation_details.csv", index=False)
    else:
        write_candidate_export(model.candidates(val), Path("candidates_val.parquet"), "valid", reference)
        val[["playlist_id", "title", "tracks"]].to_parquet("val_input.parquet", index=False)
        truth = load_valid().targets
        pd.DataFrame({"playlist_id": val["playlist_id"], "truth": val["playlist_id"].map(
            lambda pid: sorted(truth[pid])
        )}).to_parquet("val_truth.parquet", index=False)
        test = load_test(a.data_dir)
        write_candidate_export(model.candidates(test), Path("candidates_test.parquet"), "test", reference)


if __name__ == "__main__":
    main()
