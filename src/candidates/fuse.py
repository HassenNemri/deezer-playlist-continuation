"""Fusion des sources de candidats par Reciprocal Rank Fusion (RRF) pondérée par scénario.

Usage (depuis la racine du repo) :
    python -m src.candidates.fuse            # valid : écrit artifacts/fusion_valid.csv et affiche le score
    python -m src.candidates.fuse test       # test  : écrit submissions/fusion_test.csv (check_submission)
    python -m src.candidates.fuse tune       # tune_weights sur la validation (à partir de 2 sources)

Étapes :
1. Lecture de artifacts/candidates/<source>_<split>.parquet [playlist_id, track_id, score].
2. Rang par source et par playlist : tri par score décroissant (ordre du fichier en cas
   d'égalité), rang 1 = meilleur. Doublons (playlist, morceau) d'une source : meilleur rang.
3. Score fusionné = somme sur les sources de poids[scénario][source] / (RRF_K + rang),
   poids lus dans config.FUSION_WEIGHTS (1 par défaut). Poids 0 = source ignorée.
4. Morceaux fournis retirés, tri par score fusionné décroissant (track_id en cas d'égalité),
   50 morceaux distincts par playlist, complétés par les plus populaires si besoin.
5. Écriture du CSV (playlist_id,rank,track_id) ; en valid, score_by_scenario.
"""
from __future__ import annotations

import itertools
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.config import ARTIFACTS_DIR, CANDIDATES_DIR, K, RRF_K, SUBMISSIONS_DIR


# ------------------------------------------------------------------ étapes 1 et 2
def load_sources(split: str = "valid", sources: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """{source: DataFrame[playlist_id, track_id, score]} pour tous les *_<split>.parquet."""
    from src.data_io import ReferencePlaylists, read_candidate_export

    reference = ReferencePlaylists()
    out = {}
    for path in sorted(CANDIDATES_DIR.glob(f"*_{split}.parquet")):
        name = path.name[: -len(f"_{split}.parquet")]
        if sources is None or name in sources:
            df = read_candidate_export(path, split, reference)
            out[name] = df.astype({"playlist_id": str, "track_id": str})
    if not out:
        raise FileNotFoundError(f"aucun fichier {CANDIDATES_DIR}/*_{split}.parquet")
    return out


def add_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la colonne rank (1 = meilleur score) par playlist ; une ligne par (playlist, morceau)."""
    df = df.reset_index(drop=True)
    df = df.sort_values(["playlist_id", "score"], ascending=[True, False], kind="stable")
    df = df.drop_duplicates(["playlist_id", "track_id"])  # garde la meilleure occurrence
    df["rank"] = df.groupby("playlist_id", sort=False).cumcount() + 1
    return df


def stack_sources(sources: dict[str, pd.DataFrame], inputs: pd.DataFrame) -> pd.DataFrame:
    """Format long : [playlist_id, track_id, source, rank, scenario], morceaux fournis retirés."""
    parts = [add_ranks(df)[["playlist_id", "track_id", "rank"]].assign(source=name)
             for name, df in sources.items()]
    long = pd.concat(parts, ignore_index=True)
    long = long[long["playlist_id"].isin(set(inputs["playlist_id"]))]
    seeds = inputs[["playlist_id", "tracks"]].explode("tracks").dropna()
    seeds = seeds.rename(columns={"tracks": "track_id"}).astype(str).assign(_seed=True)
    long = long.merge(seeds, on=["playlist_id", "track_id"], how="left")
    long = long[long["_seed"].isna()].drop(columns="_seed")
    return long.merge(inputs[["playlist_id", "scenario"]], on="playlist_id")


# ------------------------------------------------------------------ étapes 3 et 4
def weights_frame(sources: list[str], scenarios: list[str], weights: dict | None = None) -> pd.DataFrame:
    """Table [scenario, source, weight] ; weights = {scénario: {source: poids}}, défaut config."""
    get = (lambda s, src: weights.get(s, {}).get(src, 1.0)) if weights is not None else config.fusion_weight
    return pd.DataFrame([(s, src, float(get(s, src))) for s in scenarios for src in sources],
                        columns=["scenario", "source", "weight"])


def fuse(long: pd.DataFrame, inputs: pd.DataFrame, weights: dict | None = None,
         popular_tracks: list[str] | None = None, k: int = K) -> pd.DataFrame:
    """RRF pondérée -> DataFrame[playlist_id, rank, track_id], k morceaux par playlist."""
    from src.candidates.popularity import top_tracks
    from src.submit import fill_to_50

    w = weights_frame(sorted(long["source"].unique()), sorted(inputs["scenario"].unique()), weights)
    df = long.merge(w, on=["scenario", "source"])
    df = df[df["weight"] > 0]
    df["rrf"] = df["weight"] / (RRF_K + df["rank"])
    fused = df.groupby(["playlist_id", "track_id"], as_index=False, sort=False)["rrf"].sum()
    fused = fused.sort_values(["playlist_id", "rrf", "track_id"], ascending=[True, False, True], kind="stable")
    top = fused.groupby("playlist_id", sort=False).head(k).rename(columns={"rrf": "score"})
    if popular_tracks is None:
        popular_tracks = top_tracks()["track_id"].tolist()
    # fill_to_50 garde l'ordre (score décroissant), retire fournis/doublons, complète par popularité.
    return fill_to_50(top, inputs, popular_tracks, k=k)


# ------------------------------------------------------------------ étape 5
def run(split: str = "valid", weights: dict | None = None, sources: list[str] | None = None,
        out: Path | None = None):
    """Pipeline complet. Renvoie (soumission, score_by_scenario ou None en test)."""
    from src.data_io import load_inputs
    from src.score import load_valid, score_by_scenario
    from src.submit import write_submission

    t0 = time.time()
    inputs = load_inputs(split)
    srcs = load_sources(split, sources)
    print(f"sources {split} : {', '.join(f'{n} ({len(d):,} lignes)' for n, d in srcs.items())}")
    sub = fuse(stack_sources(srcs, inputs), inputs, weights)
    out = out or (ARTIFACTS_DIR / "fusion_valid.csv" if split == "valid" else SUBMISSIONS_DIR / "fusion_test.csv")
    write_submission(sub, out, inputs)  # écrit + check_submission
    print(f"{out} écrit, check_submission OK ({time.time() - t0:.1f}s)")
    if split != "valid":
        return sub, None
    table = score_by_scenario(out, load_valid())
    with pd.option_context("display.float_format", "{:.8f}".format, "display.width", 120):
        print(table)
    return sub, table


# ------------------------------------------------------------------ réglage des poids
def _eval_scenario(row_pair, row_src, row_inv, pair_pl, pair_order, pair_is_target,
                   pl_n_target, n_pl, wvec, k=K):
    """Score (moyenne harmonique) d'un scénario pour un vecteur de poids, en numpy.

    row_* : une entrée par (source, playlist, morceau) ; pair_* : une par (playlist, morceau).
    Approximation : ignore la complétion par popularité (playlists avec < k candidats).
    """
    from src.evaluate import harmonic_mean
    from src.score import IDCG, WEIGHTS

    fused = np.bincount(row_pair, weights=wvec[row_src] * row_inv, minlength=len(pair_pl))
    keep = fused > 0
    idx = np.flatnonzero(keep)
    # tri : playlist, score décroissant, track_id croissant (pair_order = rang de track_id)
    o = idx[np.lexsort((pair_order[idx], -fused[idx], pair_pl[idx]))]
    pl = pair_pl[o]
    starts = np.r_[0, np.flatnonzero(np.diff(pl)) + 1]
    pos = np.arange(len(o)) - np.repeat(starts, np.diff(np.r_[starts, len(o)]))
    sel = pos < k
    hit = pair_is_target[o[sel]]
    dcg = np.bincount(pl[sel], weights=hit * WEIGHTS[pos[sel]], minlength=n_pl)
    hits = np.bincount(pl[sel], weights=hit, minlength=n_pl)
    ndcg = (dcg / IDCG[np.minimum(pl_n_target, k)]).mean()
    recall = (hits / pl_n_target).mean()
    return harmonic_mean(ndcg, recall), ndcg, recall


def tune_weights(sources: list[str] | None = None, grid=config.FUSION_WEIGHT_GRID,
                 max_grid: int = 256, save: bool = True) -> dict[str, dict[str, float]]:
    """Cherche, par scénario, les poids de source (dans grid) qui maximisent le score de validation.

    Les scénarios sont indépendants (chaque poids n'affecte que ses playlists), donc on règle
    chacun séparément. Recherche exhaustive si len(grid)**n_sources <= max_grid, sinon descente
    par coordonnées (une source à la fois, jusqu'à stabilité). Le tout-à-zéro est exclu. Un
    changement n'est retenu que s'il améliore strictement le score (sinon on garde 1 partout).
    Le résultat est affiché, enregistré dans config.py (si save), puis vérifié avec run().
    """
    from src.data_io import load_inputs
    from src.score import load_valid

    inputs = load_inputs("valid")
    valid = load_valid()
    long = stack_sources(load_sources("valid", sources), inputs)
    names = sorted(long["source"].unique())
    if len(names) < 2:
        print(f"Attention : une seule source ({names}) ; les poids n'ont pas d'effet sur l'ordre.")
    long = long.merge(valid.target_pairs.assign(is_target=1.0), on=["playlist_id", "track_id"], how="left")
    long["is_target"] = long["is_target"].fillna(0.0)

    best: dict[str, dict[str, float]] = {}
    for scenario, g in long.groupby("scenario"):
        # Précalculs une fois par scénario ; chaque essai de poids n'est ensuite que du numpy.
        pl_codes, pl_uniques = pd.factorize(g["playlist_id"])
        row_pair, _ = pd.factorize(g["playlist_id"] + "\x1f" + g["track_id"])
        first = pd.Series(np.arange(len(g))).groupby(row_pair).first().to_numpy()
        pair_pl = pl_codes[first]
        pair_order = pd.factorize(g["track_id"].to_numpy()[first], sort=True)[0]
        pair_is_target = g["is_target"].to_numpy()[first]
        row_src = pd.Categorical(g["source"], categories=names).codes
        row_inv = 1.0 / (RRF_K + g["rank"].to_numpy(dtype=np.float64))
        pl_n_target = valid.n_target.reindex(pl_uniques).to_numpy()
        n_pl = len(pl_uniques)

        def ev(wd):
            wvec = np.array([wd[n] for n in names], dtype=np.float64)
            return _eval_scenario(row_pair, row_src, row_inv, pair_pl, pair_order,
                                  pair_is_target, pl_n_target, n_pl, wvec)[0]

        current = {n: 1.0 for n in names}
        cur_score = base = ev(current)
        if len(grid) ** len(names) <= max_grid:
            for combo in itertools.product(grid, repeat=len(names)):
                if not any(combo):
                    continue
                cand = dict(zip(names, map(float, combo)))
                s = ev(cand)
                if s > cur_score + 1e-12:
                    current, cur_score = cand, s
        else:
            improved = True
            while improved:
                improved = False
                for n in names:
                    for v in grid:
                        cand = {**current, n: float(v)}
                        if not any(cand.values()) or cand == current:
                            continue
                        s = ev(cand)
                        if s > cur_score + 1e-12:
                            current, cur_score, improved = cand, s, True
        best[scenario] = current
        print(f"{scenario:16s} {n_pl:5d} playlists  score {base:.6f} -> {cur_score:.6f}  "
              + ", ".join(f"{n}={v:g}" for n, v in current.items()))

    if save:
        save_weights(best)
        print(f"Poids enregistrés dans {Path(config.__file__).name} (FUSION_WEIGHTS).")
        run("valid", weights=best)  # score réel (avec complétion) des poids retenus
    return best


def save_weights(weights: dict[str, dict[str, float]], path: Path | None = None) -> None:
    """Réécrit le bloc FUSION_WEIGHTS de config.py (entre les marqueurs) et met à jour le module."""
    path = path or Path(config.__file__)
    lines = ["FUSION_WEIGHTS: dict[str, dict[str, float]] = {"]
    for s in sorted(weights):
        inner = ", ".join(f'"{src}": {w!r}' for src, w in sorted(weights[s].items()))
        lines.append(f'    "{s}": {{{inner}}},')
    lines.append("}")
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(r"(# >>> FUSION_WEIGHTS\n).*?(# <<< FUSION_WEIGHTS)",
                     lambda m: m.group(1) + "\n".join(lines) + "\n" + m.group(2), text, flags=re.S)
    if n != 1:
        raise RuntimeError("marqueurs FUSION_WEIGHTS introuvables dans config.py")
    path.write_text(new, encoding="utf-8", newline="\n")
    config.FUSION_WEIGHTS = weights


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "valid"
    tune_weights() if arg == "tune" else run(arg)
