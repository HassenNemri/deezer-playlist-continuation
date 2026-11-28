"""Écriture du CSV de soumission et contrôles de format.

Format attendu : une ligne par (playlist, rang), en-tête exact SUBMISSION_HEADER.
Toujours lancer check_submission avant de soumettre (CLAUDE.md, règle 4).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from src.config import K, N_TEST_PLAYLISTS

# En-tête exact exigé par src/evaluate.py.
SUBMISSION_HEADER = ["playlist_id", "rank", "track_id"]


def _provided_tracks(inputs: pd.DataFrame) -> dict[str, set[str]]:
    return {str(pid): {str(t) for t in tracks} for pid, tracks in zip(inputs["playlist_id"], inputs["tracks"])}


def fill_to_50(
    preds: pd.DataFrame, inputs: pd.DataFrame, popular_tracks: Sequence[str], k: int = K
) -> pd.DataFrame:
    """Complète chaque playlist à k morceaux avec les plus populaires.

    preds : DataFrame[playlist_id, track_id, score] (score plus élevé = meilleur).
    inputs : DataFrame[playlist_id, title, tracks].
    popular_tracks : track_id triés par popularité décroissante (calculée hors validation).
    Retire les morceaux fournis et les doublons, garde l'ordre des preds, puis complète.
    Renvoie DataFrame[playlist_id, rank, track_id] avec rank de 1 à k.
    Toutes les playlists de inputs sont présentes, même sans prédiction.
    """
    provided = _provided_tracks(inputs)
    popular = [str(t) for t in popular_tracks]
    preds = preds.astype({"playlist_id": str, "track_id": str})
    if "score" in preds.columns:
        preds = preds.sort_values(["playlist_id", "score"], ascending=[True, False], kind="stable")
    by_pl = preds.groupby("playlist_id", sort=False)["track_id"].agg(list).to_dict()

    rows = []
    for pid in inputs["playlist_id"].astype(str):
        seen = set(provided.get(pid, ()))
        chosen: list[str] = []
        for source in (by_pl.get(pid, []), popular):
            for t in source:
                if len(chosen) == k:
                    break
                if t not in seen:
                    seen.add(t)
                    chosen.append(t)
        if len(chosen) < k:
            raise ValueError(f"popular_tracks trop court pour compléter la playlist {pid}")
        rows.extend((pid, r, t) for r, t in enumerate(chosen, start=1))
    return pd.DataFrame(rows, columns=SUBMISSION_HEADER)


def check_submission(
    csv: str | Path | pd.DataFrame,
    test_inputs: pd.DataFrame,
    k: int = K,
    n_playlists: int = N_TEST_PLAYLISTS,
) -> None:
    """Vérifie le format d'une soumission ; lève AssertionError avec la liste des problèmes.

    Contrôles : en-tête exact, n_playlists playlists (celles de test_inputs, ni plus ni moins),
    exactement k morceaux distincts et rangs 1..k par playlist, aucun morceau fourni reproposé,
    ids lus en str sans perte (pas de float/notation scientifique, pas de valeurs manquantes).
    """
    errors: list[str] = []
    if isinstance(csv, pd.DataFrame):
        df = csv.astype(str)
        header = list(csv.columns)
    else:
        with open(csv, encoding="utf-8") as f:
            header = f.readline().rstrip("\r\n").split(",")
        df = pd.read_csv(csv, dtype=str, keep_default_na=False)

    if header != SUBMISSION_HEADER:
        errors.append(f"en-tête {header} != {SUBMISSION_HEADER}")
        raise AssertionError("\n".join(errors))

    for c in ("playlist_id", "track_id"):
        bad = df[c].eq("") | df[c].str.contains(r"^[\d.]+[eE][+-]?\d+$|^\d+\.0$|^(?:nan|None)$", regex=True)
        if bad.any():
            errors.append(f"{c} : {bad.sum()} valeurs vides ou mal formées (ex. {df.loc[bad, c].iloc[0]!r})")

    expected = set(test_inputs["playlist_id"].astype(str))
    got = set(df["playlist_id"])
    if len(expected) != n_playlists:
        errors.append(f"test_inputs contient {len(expected)} playlists, attendu {n_playlists}")
    if missing := expected - got:
        errors.append(f"{len(missing)} playlists manquantes (ex. {next(iter(missing))})")
    if extra := got - expected:
        errors.append(f"{len(extra)} playlists inconnues (ex. {next(iter(extra))})")

    ranks = pd.to_numeric(df["rank"], errors="coerce")
    if ranks.isna().any():
        errors.append("rang non numérique")
    g = df.assign(rank=ranks).groupby("playlist_id")
    stats = g.agg(n=("track_id", "size"), n_uniq=("track_id", "nunique"))
    if (bad := stats.index[stats["n"] != k]).size:
        errors.append(f"{bad.size} playlists sans exactement {k} lignes (ex. {bad[0]})")
    if (bad := stats.index[stats["n_uniq"] != stats["n"]]).size:
        errors.append(f"{bad.size} playlists avec morceaux en double (ex. {bad[0]})")
    rank_ok = g["rank"].agg(lambda r: sorted(r.tolist()) == list(range(1, k + 1)))
    if (bad := rank_ok.index[~rank_ok]).size:
        errors.append(f"{bad.size} playlists sans rangs 1..{k} (ex. {bad[0]})")

    provided = _provided_tracks(test_inputs)
    leaked = [pid for pid, t in zip(df["playlist_id"], df["track_id"]) if t in provided.get(pid, ())]
    if leaked:
        errors.append(f"{len(leaked)} morceaux fournis reproposés (ex. playlist {leaked[0]})")

    if errors:
        raise AssertionError("Soumission invalide :\n- " + "\n- ".join(errors))


def write_submission(
    sub: pd.DataFrame, path: str | Path, test_inputs: pd.DataFrame, n_playlists: int | None = None
) -> Path:
    """Écrit le CSV (ids en str, sans index, UTF-8, fins de ligne \\n) puis le vérifie avec
    check_submission. n_playlists : défaut = len(test_inputs) (5000 en validation, 7000 en test)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = sub[SUBMISSION_HEADER].astype({"playlist_id": str, "track_id": str})
    sub.sort_values(["playlist_id", "rank"]).to_csv(path, index=False, lineterminator="\n")
    check_submission(path, test_inputs, n_playlists=n_playlists or test_inputs["playlist_id"].nunique())
    return path
