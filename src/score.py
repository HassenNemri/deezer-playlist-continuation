"""Scoreur en mémoire, identique à src/evaluate.py, avec détail par scénario.

Usage (depuis la racine du repo) :
    python -m src.score submissions/valid_xxx.csv                 # score global + par scénario
    python -m src.score --candidates artifacts/cands.parquet --n 500   # recall@N des candidats

En Python :
    valid = load_valid()                       # chargé une fois, réutilisable
    score(preds_df_ou_csv, valid)              # {"score", "ndcg@50", "recall@50", "playlists"}
    score_by_scenario(preds_df_ou_csv, valid)  # DataFrame : une ligne par scénario + "ALL"
    candidates_recall(cands, valid, n=500)     # DataFrame : recall@N par scénario + "ALL"

Définition (celle d'evaluate.py) : par playlist, NDCG binaire@50 = somme des 1/log2(rang+1)
des hits / IDCG(min(|cachés|, 50)) et Recall@50 = hits / |cachés| ; moyenne sur les playlists
(macro), puis score = moyenne harmonique des deux moyennes. Les poids et la moyenne harmonique
sont importés d'evaluate.py ; le chargement de la validation passe par evaluation_data, et un
CSV est lu et contrôlé par evaluate.predictions : mêmes contrôles que l'officiel.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate
from src.config import K, SCENARIO_BY_KEY, SCENARIOS, VALID_INPUTS_PATH, VALID_TARGETS_PATH

WEIGHTS = np.array(evaluate.WEIGHTS)
IDCG = np.concatenate([[np.nan], np.cumsum(WEIGHTS)])  # IDCG[m] = somme des m premiers poids
SCENARIO_ORDER = list(SCENARIOS) + ["other"]


@dataclass
class ValidSet:
    seeds: dict[str, set[str]]
    targets: dict[str, set[str]]
    scenario: pd.Series        # index playlist_id -> nom de scénario
    target_pairs: pd.DataFrame  # (playlist_id, track_id) des morceaux cachés
    n_target: pd.Series        # index playlist_id -> nombre de morceaux cachés

    @property
    def inputs(self) -> pd.DataFrame:
        """inputs au format des sources : DataFrame[playlist_id, tracks] (sans titre)."""
        return pd.DataFrame({"playlist_id": list(self.seeds), "tracks": [list(s) for s in self.seeds.values()]})


def load_valid(inputs_path: Path = VALID_INPUTS_PATH, targets_path: Path = VALID_TARGETS_PATH) -> ValidSet:
    seeds, targets, keys = evaluate.evaluation_data(
        evaluate.local_rows(Path(inputs_path)), evaluate.local_rows(Path(targets_path))
    )
    scenario = pd.Series({pid: SCENARIO_BY_KEY.get(key, "other") for pid, key in keys.items()}, name="scenario")
    pairs = pd.DataFrame(
        [(pid, t) for pid, ts in targets.items() for t in ts], columns=["playlist_id", "track_id"]
    )
    n_target = pd.Series({pid: len(ts) for pid, ts in targets.items()}, name="n_target")
    return ValidSet(seeds, targets, scenario, pairs, n_target)


def _read_predictions(preds, valid: ValidSet, strict: bool) -> pd.DataFrame:
    """-> DataFrame[playlist_id, rank (int), track_id], contrôlé comme evaluate.py si strict."""
    if isinstance(preds, (str, Path)):
        if strict:  # lecture et contrôles officiels, à l'identique
            rows = evaluate.predictions(Path(preds), {k: (v,) for k, v in valid.seeds.items()})
            return pd.DataFrame(
                [(pid, r, t) for pid, ranks in rows.items() for r, t in ranks.items()],
                columns=["playlist_id", "rank", "track_id"],
            )
        preds = pd.read_csv(preds, dtype=str, keep_default_na=False)
    df = preds[["playlist_id", "rank", "track_id"]].astype({"playlist_id": str, "track_id": str})
    df["rank"] = df["rank"].astype(int)
    if strict:
        from src.submit import check_submission
        inputs = pd.DataFrame({"playlist_id": list(valid.seeds), "tracks": list(valid.seeds.values())})
        check_submission(df, inputs, n_playlists=len(valid.seeds))
    return df


def per_playlist(preds, valid: ValidSet, strict: bool = True) -> pd.DataFrame:
    """NDCG@50 et Recall@50 par playlist de validation (0 si aucune prédiction, en mode non strict)."""
    df = _read_predictions(preds, valid, strict)
    df = df[df["playlist_id"].isin(valid.seeds) & df["rank"].between(1, K)]
    hits = df.merge(valid.target_pairs, on=["playlist_id", "track_id"])
    hits = hits.assign(w=WEIGHTS[hits["rank"].to_numpy() - 1])
    agg = hits.groupby("playlist_id").agg(dcg=("w", "sum"), hits=("w", "size"))
    out = pd.DataFrame({"scenario": valid.scenario, "n_target": valid.n_target})
    out = out.join(agg).fillna({"dcg": 0.0, "hits": 0})
    out["ndcg"] = out["dcg"] / IDCG[np.minimum(out["n_target"].to_numpy(), K)]
    out["recall"] = out["hits"] / out["n_target"]
    out.index.name = "playlist_id"
    return out[["scenario", "n_target", "ndcg", "recall"]]


def _summary(pp: pd.DataFrame) -> dict:
    ndcg, recall = float(pp["ndcg"].mean()), float(pp["recall"].mean())
    return {"score": evaluate.harmonic_mean(ndcg, recall), "ndcg@50": ndcg,
            "recall@50": recall, "playlists": len(pp)}


def score(preds, valid: ValidSet, strict: bool = True) -> dict:
    """Score global, identique à evaluate.py (non arrondi)."""
    return _summary(per_playlist(preds, valid, strict))


def score_by_scenario(preds, valid: ValidSet, strict: bool = True) -> pd.DataFrame:
    """Score, NDCG@50 et Recall@50 par scénario, plus une ligne "ALL"."""
    pp = per_playlist(preds, valid, strict)
    rows = {s: _summary(g) for s, g in pp.groupby("scenario")}
    rows["ALL"] = _summary(pp)
    order = [s for s in SCENARIO_ORDER if s in rows] + ["ALL"]
    return pd.DataFrame.from_dict(rows, orient="index").loc[order]


def candidates_recall(cands, valid: ValidSet, n: int = 500) -> pd.DataFrame:
    """Recall@N d'un pool de candidats, par scénario et global ("ALL").

    cands : DataFrame ou fichier (.parquet / .csv) avec playlist_id, track_id et une colonne
    score (plus grand = meilleur) ou rank (plus petit = meilleur). On garde les N meilleurs
    par playlist ; les doublons (playlist_id, track_id) sont comptés une seule fois.
    Colonnes : recall@N, n_cands moyen, part de playlists sans candidat.
    """
    if isinstance(cands, (str, Path)):
        p = Path(cands)
        cands = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype={"playlist_id": str, "track_id": str})
    df = cands.astype({"playlist_id": str, "track_id": str})
    df = df[df["playlist_id"].isin(valid.seeds)]
    if "score" in df.columns:
        df = df.sort_values(["playlist_id", "score"], ascending=[True, False], kind="stable")
    elif "rank" in df.columns:
        df = df.sort_values(["playlist_id", "rank"], kind="stable")
    df = df.drop_duplicates(["playlist_id", "track_id"]).groupby("playlist_id", sort=False).head(n)
    hits = df.merge(valid.target_pairs, on=["playlist_id", "track_id"]).groupby("playlist_id").size()
    out = pd.DataFrame({"scenario": valid.scenario, "n_target": valid.n_target})
    out["hits"] = hits.reindex(out.index, fill_value=0)
    out["n_cands"] = df.groupby("playlist_id").size().reindex(out.index, fill_value=0)
    out["recall"] = out["hits"] / out["n_target"]

    def summ(g):
        return {f"recall@{n}": g["recall"].mean(), "n_cands": g["n_cands"].mean(),
                "no_cands": (g["n_cands"] == 0).mean(), "playlists": len(g)}

    rows = {s: summ(g) for s, g in out.groupby("scenario")}
    rows["ALL"] = summ(out)
    order = [s for s in SCENARIO_ORDER if s in rows] + ["ALL"]
    return pd.DataFrame.from_dict(rows, orient="index").loc[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", nargs="?", type=Path, help="CSV playlist_id,rank,track_id")
    parser.add_argument("--candidates", type=Path, help="Fichier de candidats (.parquet/.csv)")
    parser.add_argument("--n", type=int, default=500, help="N pour le recall@N des candidats")
    parser.add_argument("--inputs", type=Path, default=VALID_INPUTS_PATH)
    parser.add_argument("--targets", type=Path, default=VALID_TARGETS_PATH)
    args = parser.parse_args()
    valid = load_valid(args.inputs, args.targets)
    with pd.option_context("display.float_format", "{:.6f}".format, "display.width", 120):
        if args.predictions:
            print(json.dumps({k: round(v, 8) if isinstance(v, float) else v
                              for k, v in score(args.predictions, valid).items()}, indent=2))
            print(score_by_scenario(args.predictions, valid))
        if args.candidates:
            print(candidates_recall(args.candidates, valid, args.n))
    if not (args.predictions or args.candidates):
        parser.error("donner un CSV de prédictions et/ou --candidates")


if __name__ == "__main__":
    main()
