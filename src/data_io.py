"""Lecture des données Parquet sans tout charger en mémoire.

- DuckDB pour les requêtes (projection de colonnes, filtres, échantillonnage).
- PyArrow pour lire par batchs.
- Les ids (playlist_id, track_id, ...) sont TOUJOURS convertis en str.
- Les embeddings quantifiés sont déquantifiés : float = codes * scale.
"""
from __future__ import annotations

from functools import cached_property
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import ARTIFACTS_DIR, DATASET_DIR, SEED, TRAIN_GLOB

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


def load_excluded_ids() -> set[str]:
    """Ids à exclure de TOUTE construction de source : validation ∪ rank (règle 1).

    Lit artifacts/excluded_ids.txt s'il existe, et y ajoute toujours valid_ids et rank_ids.
    """
    excluded = load_valid_ids()
    for name in ("rank_ids.txt", "excluded_ids.txt"):
        path = ARTIFACTS_DIR / name
        if path.is_file():
            excluded.update(load_valid_ids(path))
    return excluded


def parquet_parts(pattern: Path) -> list[Path]:
    paths = sorted(pattern.parent.glob(pattern.name))
    if not paths and pattern.parent.parent.name == "playlists":
        directory = pattern.parent.parent.with_name("Playlists") / pattern.parent.name
        paths = sorted(directory.glob(pattern.name))
    if not paths:
        raise FileNotFoundError(pattern)
    return paths


class ReferencePlaylists:
    """Le train après les exclusions communes, avec un échantillon optionnel par ID."""

    def __init__(self, fraction: float = 1.0, *, train_glob: Path = TRAIN_GLOB,
                 exclude_ids: Iterable[str] = ()):
        if not 0 < fraction <= 1:
            raise ValueError("La fraction de référence doit appartenir à ]0, 1].")
        self.paths = tuple(parquet_parts(train_glob))
        # Exclusions communes (valid ∪ rank) + exclusions supplémentaires éventuelles.
        excluded = load_excluded_ids()
        excluded.update(map(str, exclude_ids))
        self.excluded = frozenset(excluded)
        self.fraction = fraction

    @cached_property
    def signature(self) -> bytes:
        digest = sha256(f"reference-v1:{SEED}:{self.fraction:.17g}\n".encode())
        for path in self.paths:
            stat = path.stat()
            digest.update(f"{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
        for pid in sorted(self.excluded):
            digest.update(pid.encode() + b"\0")
        return digest.hexdigest().encode()

    def register(self, connection) -> None:
        """Expose la vue filtrée reference_playlists sur une connexion DuckDB."""
        connection.read_parquet([str(path) for path in self.paths]).create_view("train_source")
        connection.register("reference_excluded", pa.table({
            "playlist_id": pa.array(sorted(self.excluded), type=pa.string()),
        }))
        relation = connection.sql("""
            SELECT p.* FROM train_source p ANTI JOIN reference_excluded USING (playlist_id)
        """)
        if self.fraction < 1:
            # Hachage par ID : la sélection ne dépend ni de l'ordre des lots ni de la source.
            threshold = int(self.fraction * 1_000_000_000)
            relation = relation.filter(
                f"md5_number_lower(playlist_id || ':{SEED}') % 1000000000 < {threshold}"
            )
        relation.create_view("reference_playlists")

    def batches(self, columns: Sequence[str], batch_size: int = 8192) -> Iterator[pd.DataFrame]:
        with duckdb.connect() as connection:
            # Cooc départage certaines égalités par ordre d'insertion des morceaux.
            connection.execute("SET threads = 1")
            self.register(connection)
            relation = connection.table("reference_playlists").select(*columns)
            for batch in relation.fetch_record_batch(batch_size):
                yield ids_to_str(batch.to_pandas())


def write_candidate_export(frame: pd.DataFrame, path: Path, split: str,
                           reference: ReferencePlaylists) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table.replace_schema_metadata({
        **(table.schema.metadata or {}),
        b"reference": reference.signature,
        b"candidate_split": split.encode(),
    }), path)


def read_candidate_export(path: Path, split: str, reference: ReferencePlaylists) -> pd.DataFrame:
    with pq.ParquetFile(path) as parquet:
        metadata = parquet.metadata.metadata or {}
        if (metadata.get(b"reference") != reference.signature
                or metadata.get(b"candidate_split") != split.encode()):
            raise ValueError(f"Export de candidats incompatible avec le split {split} : {path}. Régénérer cet export.")
        return parquet.read(columns=["playlist_id", "track_id", "score"]).to_pandas()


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
        ids = df["playlist_id"].astype(str)
        if not ids.is_unique or set(ids) != load_valid_ids():
            raise ValueError("valid_inputs.jsonl et valid_ids.txt doivent représenter le même split.")
    elif split == "rank":
        from src.config import RANK_IDS_PATH, RANK_INPUTS_PATH
        with open(RANK_INPUTS_PATH, encoding="utf-8") as f:
            df = pd.DataFrame([json.loads(line) for line in f if line.strip()])
        ids = df["playlist_id"].astype(str)
        if not ids.is_unique or set(ids) != load_valid_ids(RANK_IDS_PATH):
            raise ValueError("rank_inputs.jsonl et rank_ids.txt doivent représenter le même split.")
    elif split == "test":
        with duckdb.connect() as connection:
            df = connection.read_parquet([str(path) for path in parquet_parts(TEST_GLOB)]).project(
                "playlist_id, title, tracks"
            ).df()
    else:
        raise ValueError(f"split inconnu : {split!r}")
    df = ids_to_str(df)
    df["title"] = df["title"].fillna("").astype(str)
    df["scenario"] = [scenario_of(t, len(tr)) for t, tr in zip(df["title"], df["tracks"])]
    return df[["playlist_id", "title", "tracks", "scenario"]]
