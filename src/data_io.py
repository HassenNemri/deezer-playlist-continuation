"""Lecture des données Parquet sans tout charger en mémoire.

- DuckDB pour les requêtes (projection de colonnes, filtres, échantillonnage).
- PyArrow pour lire par batchs.
- Les ids (playlist_id, track_id, ...) sont TOUJOURS convertis en str.
- Les embeddings quantifiés sont déquantifiés : float = codes * scale.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import DATASET_DIR, SEED

ID_COLUMNS = ("playlist_id", "track_id", "artist_id", "album_id")


def _path(name: str | Path) -> Path:
    p = Path(name)
    return p if p.is_absolute() or p.exists() else DATASET_DIR / p


def schema(name: str | Path) -> pa.Schema:
    """Schéma d'un fichier Parquet, sans lire les données."""
    return pq.read_schema(_path(name))


def ids_to_str(df: pd.DataFrame, id_cols: Iterable[str] = ID_COLUMNS) -> pd.DataFrame:
    """Convertit les colonnes d'ids en str (y compris les listes d'ids, ex. `tracks`)."""
    for c in list(id_cols) + ["tracks"]:
        if c not in df.columns:
            continue
        if c == "tracks":
            df[c] = df[c].map(lambda xs: [str(x) for x in xs] if xs is not None else [])
        elif df[c].dtype != object:
            df[c] = df[c].astype(str)
    return df


def query(sql: str, id_cols: Iterable[str] = ID_COLUMNS) -> pd.DataFrame:
    """Exécute une requête DuckDB (ex. sur read_parquet('...')) -> DataFrame, ids en str.
    Mettre filtres et projections dans le SQL pour limiter la mémoire."""
    con = duckdb.connect()
    try:
        df = con.execute(sql).df()
    finally:
        con.close()
    return ids_to_str(df, id_cols)


def read_columns(
    name: str | Path,
    columns: Sequence[str] | None = None,
    where: str | None = None,
    sample_frac: float | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Lit seulement certaines colonnes / lignes d'un Parquet via DuckDB.

    sample_frac : échantillon aléatoire reproductible (ex. 0.1 pour 10 %).
    """
    cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    sql = f"SELECT {cols} FROM read_parquet('{_path(name).as_posix()}')"
    if where:
        sql += f" WHERE {where}"
    if sample_frac:
        sql += f" USING SAMPLE {sample_frac * 100:.4f} PERCENT (bernoulli, {seed})"
    return query(sql)


def iter_batches(
    name: str | Path, columns: Sequence[str] | None = None, batch_size: int = 100_000
) -> Iterator[pd.DataFrame]:
    """Itère sur un Parquet par batchs PyArrow (mémoire bornée)."""
    pf = pq.ParquetFile(_path(name))
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield ids_to_str(batch.to_pandas())


def dequantize(codes, scale) -> np.ndarray:
    """Déquantifie des embeddings : codes (int8/uint8, shape [n, d], ou colonne de listes)
    x scale (scalaire, [d] ou [n, 1]). Renvoie du float32."""
    codes = np.asarray(codes)
    if codes.dtype == object:  # colonne de listes / arrays -> matrice
        codes = np.stack(codes)
    scale = np.asarray(scale, dtype=np.float32)
    if scale.ndim == 1 and scale.shape[0] == codes.shape[0] != codes.shape[-1]:
        scale = scale[:, None]  # un scale par ligne
    return codes.astype(np.float32) * scale


def load_valid_ids(path: str | Path | None = None) -> set[str]:
    """Ids des playlists de validation, à exclure de toute construction de source (règle 1)."""
    from src.config import VALID_IDS_PATH
    with open(path or VALID_IDS_PATH, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def load_inputs(split: str) -> pd.DataFrame:
    """Playlists à compléter : DataFrame[playlist_id, title, tracks (list[str]), scenario].

    split = "valid" (artifacts/valid_inputs.jsonl) ou "test" (dataset/playlists/test-input).
    title vide = "" ; scenario déduit de (titre non vide, nombre de seeds) comme evaluate.py.
    """
    import json
    from src.config import TEST_GLOB, VALID_INPUTS_PATH, scenario_of

    if split == "valid":
        with open(VALID_INPUTS_PATH, encoding="utf-8") as f:
            df = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    elif split == "test":
        df = query(f"SELECT playlist_id, title, tracks FROM read_parquet('{TEST_GLOB.as_posix()}')")
    else:
        raise ValueError(f"split inconnu : {split!r}")
    df = ids_to_str(df)
    df["title"] = df["title"].fillna("").astype(str)
    df["scenario"] = [scenario_of(t, len(tr)) for t, tr in zip(df["title"], df["tracks"])]
    return df[["playlist_id", "title", "tracks", "scenario"]]
