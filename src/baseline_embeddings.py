"""
Baseline « embeddings collaboratifs » pour la complétion de playlists (Data challenge Deezer).

Pipeline
  1. Déquantification : vecteur = collaborative_embedding (int8) * collaborative_embedding_scale
  2. Normalisation L2 (produit scalaire = cosinus)
  3. Profil de playlist = moyenne pondérée des seeds, poids decay^(distance à la fin)
  4. Recherche des plus proches voisins avec FAISS (IndexFlatIP), seeds exclues
  5. Repli : morceaux les plus fréquents des playlists du train de même titre normalisé,
     puis popularité (fréquence dans le train) pour compléter jusqu'à K

Modes (validation commune de src.make_valid, train lu en streaming hors valid_ids.txt)
  validate   : Recall@500 et score@50 par scénario sur artifacts/valid_*.jsonl.
  submit     : prédit les 7 000 playlists du test, CSV vérifié par check_submission.
  candidates : écrit artifacts/candidates/embeddings_{valid,test}.parquet pour fuse.
  Le calcul principal (et la calibration de min_count) : python -m src.candidates.embeddings

Exemples
    python -m src.make_valid                       # une fois : validation commune
    python -m src.baseline_embeddings validate
    python -m src.baseline_embeddings candidates
    python -m src.baseline_embeddings submit

Dépendances : pip install numpy pandas pyarrow faiss-cpu
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import time
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from src.config import ARTIFACTS_DIR, CANDIDATES_DIR, DATASET_DIR, K, N_CANDIDATES, SEED, SUBMISSIONS_DIR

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


def load_train(data_dir: str) -> pd.DataFrame:
    t = read_parts(os.path.join(data_dir, "playlists/train/playlists_train-part-*.parquet"), #ajout de part
                   ["playlist_id", "title", "tracks"])
    df = t.to_pandas()
    df["playlist_id"] = df["playlist_id"].astype(str)
    df["tracks"] = df["tracks"].map(lambda x: [str(s) for s in x] if x is not None else [])
    return df


def load_test(data_dir: str) -> pd.DataFrame:
    t = read_parts(os.path.join(data_dir, "playlists/test-input/playlists_test_input-0*.parquet"),
                   ["playlist_id", "title", "tracks"])
    df = t.to_pandas()
    df["playlist_id"] = df["playlist_id"].astype(str)
    df["tracks"] = df["tracks"].map(lambda x: [str(s) for s in x] if x is not None else [])
    return df


def load_collab_embeddings(data_dir: str, keep_ids=None):
    """Renvoie (song_ids np.array[str], E float32 normalisé (n, d)).
    keep_ids : si fourni, ne garde que ces morceaux (filtrage fichier par fichier, mémoire bornée)."""
    files = sorted(glob.glob(os.path.join(str(data_dir), "tracks/tracks_metadata-*.parquet")))
    if not files:
        raise FileNotFoundError(f"Aucun fichier tracks_metadata dans {data_dir}")
    keep = None if keep_ids is None else pa.array([str(s) for s in keep_ids], pa.string())
    ids_parts, E_parts = [], []
    for f in files:
        t = pq.read_table(f, columns=["song_id", "collaborative_embedding",
                                      "collaborative_embedding_scale"])
        t = t.set_column(0, "song_id", pc.cast(t.column("song_id"), pa.string()))
        if keep is not None:
            t = t.filter(pc.is_in(t.column("song_id"), value_set=keep))
        if t.num_rows:
            ids, E = _embeddings_from_table(t)
            ids_parts.append(ids); E_parts.append(E)
    song_ids = np.concatenate(ids_parts)
    E = np.concatenate(E_parts) if len(E_parts) > 1 else E_parts[0]
    return song_ids, np.ascontiguousarray(E, dtype=np.float32)


def _embeddings_from_table(t: pa.Table):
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
    return song_ids, E.astype(np.float32, copy=False)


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
    #def __init__(self, song_ids, E, train: pd.DataFrame, k: int = N_CANDIDATES, decay: float = 0.9, #changement 1 : retirer les morceaux rares du catalogues => effet de bord
    #             catalog: str = "train", title_top: int = 1000):
    def __init__(self, song_ids, E, train: pd.DataFrame | None, k: int = N_CANDIDATES, decay: float = 0.9,
                 catalog: str = "train", title_top: int = 1000, min_count: int = 1, mode: str = "mean",
                 counts: pd.Series | None = None, title_source=None):
        """train=None : mode streaming (train complet). Il faut alors fournir counts
        (fréquences triées par ordre décroissant) et title_source(wanted, top) -> dict."""
        self.mode = mode

        self.k, self.decay, self.title_top = k, decay, title_top

        # popularité = fréquence dans les playlists du train (repli)
        if counts is None:
            flat = pd.Series([t for ts in train["tracks"] for t in ts], dtype=object)
            counts = flat.value_counts()
        self.popular = counts.index.to_numpy()[: max(5 * k, 5000)]
        self.train = train
        self.title_source = title_source

        # catalogue de recherche
        #if catalog == "train":
        #    in_train = pd.Index(counts.index)
        if catalog == "train":
            in_train = pd.Index(counts.index[counts.to_numpy() >= min_count])        
            mask = pd.Index(song_ids).isin(in_train)
            song_ids, E = song_ids[mask], E[mask]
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
        if self.train is None:
            if self.title_source is not None:
                self.title_lists.update(self.title_source(wanted - set(self.title_lists), self.title_top))
            log(f"Listes par titre : {len(self.title_lists):,} titres connus, {len(wanted):,} demandés")
            return
        tn = self.train["title"].map(norm_title)
        sub = self.train.loc[tn.isin(wanted), "tracks"]
        sub_t = tn[tn.isin(wanted)]
        acc: dict[str, dict] = defaultdict(lambda: defaultdict(int))
        for title, tracks in zip(sub_t, sub):
            d = acc[title]
            for tr in set(tracks):
                d[tr] += 1
        for title, d in acc.items():
            items = sorted(d.items(), key=lambda kv: -kv[1])[: self.title_top]
            self.title_lists[title] = np.array([i for i, _ in items], dtype=object)
        log(f"Listes par titre : {len(self.title_lists):,} titres sur {len(wanted):,} demandés")

    def _profile(self, seeds: list[str]):
        rows = [self.id2row[s] for s in seeds if s in self.id2row]
        if not rows:
            return None
        n = len(seeds)
        # poids selon la position dans la playlist (le dernier morceau pèse 1)
        pos = [i for i, s in enumerate(seeds) if s in self.id2row]
        #w = np.array([self.decay ** (n - 1 - p) for p in pos], dtype=np.float32) changement 2bis
        decay = 1.0 if n >= 25 else self.decay # 25 seeds = tirage aléatoire, ordre sans sens
        w = np.array([decay ** (n - 1 - p) for p in pos], dtype=np.float32)
        v = (self.E[rows] * w[:, None]).sum(0)
        nv = np.linalg.norm(v)
        return v / nv if nv > 0 else None

    def _search_multi(self, seeds_all, out, n_last: int = 10, k_per_seed: int = 200,
                      batch: int = 4096) -> None:
        """kNN pour chaque seed, puis score(t) = somme_s w_s * cos(s, t), w_s = decay^(distance à la fin)."""
        rows, owner, w = [], [], []
        for i, seeds in enumerate(seeds_all):
            n = len(seeds)
            known = [(p, self.id2row[s]) for p, s in enumerate(seeds) if s in self.id2row][-n_last:]
            for p, r in known:
                rows.append(r); owner.append(i); w.append(self.decay ** (n - 1 - p))
        log(f"{len(rows):,} requêtes FAISS (une par seed)")
        acc: dict[int, dict] = defaultdict(lambda: defaultdict(float))
        k_search = min(k_per_seed, self.index.ntotal)
        for b in range(0, len(rows), batch):
            D, I = self.index.search(self.E[rows[b:b + batch]], k_search)
            for o, wt, irow, drow in zip(owner[b:b + batch], w[b:b + batch], I, D):
                d = acc[o]
                for r, x in zip(irow, drow):
                    if r >= 0:
                        d[r] += wt * float(x)
        for i, d in acc.items():
            top = sorted(d.items(), key=lambda kv: -kv[1])[: self.k + 25]
            out[i] = [self.song_ids[r] for r, _ in top]
            if self._scores is not None:
                self._scores[i] = {self.song_ids[r]: s for r, s in top}

    def predict(self, df: pd.DataFrame, batch: int = 2048) -> list[list[str]]:
        self.prepare_titles(df["title"].tolist())
        n = len(df)
        out: list[list[str]] = [None] * n
        seeds_all = df["tracks"].tolist()
        titles = df["title"].map(norm_title).tolist()

        """ Changement 2
        profiles, qidx = [], []
        for i, seeds in enumerate(seeds_all):
            ...
                    self._scores[i] = {self.song_ids[r]: float(x) for r, x in zip(row, drow) if r >= 0}
        """
        if self.mode == "multi":
            self._search_multi(seeds_all, out)
        else:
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
# Scénarios du test (notebook officiel baseline.ipynb) : 0, 1, 5, 10 seeds (10 six fois plus
# fréquent), 25 seeds tirées au hasard ; sinon ce sont les premiers morceaux. Doublons retirés,
# au moins un morceau caché (nb seeds plafonné à len - 1).
SCENARIO_COUNTS = (0, 1, 5, 10, 10, 10, 10, 10, 10, 25)
NOMINAL = sorted(set(SCENARIO_COUNTS))


def nominal_of(n: int) -> int:
    """Scénario nominal d'une playlist du test-input (n peut être plafonné pour les courtes)."""
    for c in NOMINAL:
        if n <= c:
            return c
    return NOMINAL[-1]


def title_rates(test: pd.DataFrame) -> dict[int, float]:
    """P(titre fourni | scénario), estimée sur le test-input."""
    nom = test["tracks"].map(lambda t: nominal_of(len(dict.fromkeys(t))))
    has = test["title"].map(lambda x: norm_title(x) != "")
    rates = has.groupby(nom).mean().to_dict()
    log("Taux de titre par scénario (test-input) : "
        + ", ".join(f"{k} seeds {v:.0%}" for k, v in sorted(rates.items())))
    return {c: rates.get(c, 0.0) for c in NOMINAL}


def sample_scenarios(train: pd.DataFrame, test: pd.DataFrame, n_val: int,
                     rng: np.random.Generator):
    """Met de côté n_val playlists du train et leur applique les scénarios du test."""
    rates = title_rates(test)
    uniq = train["tracks"].map(lambda t: list(dict.fromkeys(x for x in t if x)))
    eligible = np.where(uniq.map(len).to_numpy() >= 2)[0]
    val_idx = rng.choice(eligible, size=min(n_val, len(eligible)), replace=False)

    rows = []
    for i in val_idx:
        tracks = uniq.iat[i]
        L = len(tracks)
        nominal = int(SCENARIO_COUNTS[rng.integers(len(SCENARIO_COUNTS))])
        n_seeds = min(nominal, L - 1)
        has_title = bool(rng.random() < rates[nominal])
        if nominal == 25 and n_seeds == 25:
            pos = set(rng.choice(L, size=25, replace=False).tolist())
            seeds = [t for j, t in enumerate(tracks) if j in pos]
            hidden = [t for j, t in enumerate(tracks) if j not in pos]
        else:
            seeds, hidden = tracks[:n_seeds], tracks[n_seeds:]
        rows.append({
            "playlist_id": train["playlist_id"].iat[i],
            "title": train["title"].iat[i] if has_title else None,
            "tracks": seeds, "hidden": hidden,
            "scenario": nominal, "n_seeds": n_seeds, "has_title": has_title,
        })
    val = pd.DataFrame(rows)
    rest = train.drop(train.index[val_idx]).reset_index(drop=True)
    return rest, val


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
    """Modes branchés sur la validation commune (artifacts/valid_*.jsonl, src.make_valid) :
    le train est lu en streaming, playlists de artifacts/valid_ids.txt exclues (règle 1)."""
    from src.candidates import embeddings as ec
    from src.data_io import load_inputs

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "submit", "candidates"],
                    help="candidates : écrit artifacts/candidates/embeddings_{valid,test}.parquet")
    ap.add_argument("--k", type=int, default=K, help="taille de la liste soumise (officiel : 50)")
    ap.add_argument("--decay", type=float, default=ec.DECAY)
    ap.add_argument("--min-count", type=int, default=ec.MIN_COUNT)
    ap.add_argument("--out", default=str(SUBMISSIONS_DIR / "embeddings_test.csv"))
    a = ap.parse_args()

    if faiss is None:
        raise SystemExit("pip install faiss-cpu")
    model = ec.fit(min_count=a.min_count, decay=a.decay, k=N_CANDIDATES)

    if a.mode == "validate":
        from src.score import candidates_recall, load_valid, score_by_scenario
        inputs, valid = load_inputs("valid"), load_valid()
        cands = model.candidates(inputs)
        print(candidates_recall(ec.to_contract(cands), valid, n=N_CANDIDATES).round(4).to_string())
        full = cands[cands["rank_final"] <= a.k].rename(columns={"song_id": "track_id", "rank_final": "rank"})
        print(score_by_scenario(full, valid, strict=False).round(5).to_string())
    elif a.mode == "submit":
        from src.submit import write_submission
        test = load_inputs("test")
        model.k = a.k
        preds = model.predict(test)
        sub = pd.DataFrame([(pid, r, t) for pid, p in zip(test["playlist_id"], preds)
                            for r, t in enumerate(p[: a.k], 1)], columns=["playlist_id", "rank", "track_id"])
        write_submission(sub, a.out, test)  # écrit + check_submission (règle 4)
        log(f"Soumission écrite et vérifiée : {a.out}")
    else:
        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        for split in ("valid", "test"):
            cand = ec.generate(load_inputs(split), N_CANDIDATES, model=model)
            cand.to_parquet(CANDIDATES_DIR / f"embeddings_{split}.parquet", index=False)
            log(f"embeddings_{split}.parquet : {len(cand):,} candidats")


if __name__ == "__main__":
    main()
