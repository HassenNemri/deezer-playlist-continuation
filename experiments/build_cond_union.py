"""7ᵉ source « cond » (moyenne sur les seeds de P(candidat | seed)) + union à 7 sources isolée.

    python -m experiments.build_cond_union      # candidats cond_{split}_1000 puis artifacts/rrf_c7/union_{split}
"""
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import ARTIFACTS_DIR
from experiments.cond_source import generate
from src.ranking.pool_features import log

OUT = ARTIFACTS_DIR / "rrf_c7"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("valid", "test", "rank"):
        t0 = time.time()
        pl_ids, universe, res = generate(split, n_jobs=8)
        uni = universe.to_numpy(zero_copy_only=False)
        cand = pa.table({"playlist_id": np.repeat(pl_ids, [len(c) for c, _ in res]).astype(str),
                         "track_id": np.concatenate([uni[c] for c, _ in res]).astype(str),
                         "rank": np.concatenate([np.arange(1, len(c) + 1) for c, _ in res]).astype(np.int32),
                         "score": np.concatenate([v for _, v in res]).astype(np.float64)})
        pq.write_table(cand, OUT / f"cond_{split}_1000.parquet")
        old = pq.ParquetFile(ARTIFACTS_DIR / "rrf" / f"union_{split}.parquet")
        meta = old.schema_arrow.metadata
        with duckdb.connect(config={"threads": 6, "memory_limit": "6GB",
                                    "temp_directory": str(OUT / "spill")}) as db:
            db.execute(f"CREATE VIEW u AS SELECT * FROM read_parquet('{(ARTIFACTS_DIR / 'rrf' / f'union_{split}.parquet').as_posix()}')")
            db.register("c", cand)
            rel = db.sql("""
                SELECT coalesce(u.playlist_id, c.playlist_id) AS playlist_id,
                       coalesce(u.track_id, c.track_id) AS track_id,
                       CASE WHEN c.track_id IS NULL THEN u.contributions
                            ELSE list_concat(coalesce(u.contributions, []),
                                 [{'source': 'cond', 'rank': c.rank, 'score': c.score}]) END AS contributions
                FROM u FULL OUTER JOIN c ON u.playlist_id = c.playlist_id AND u.track_id = c.track_id
                ORDER BY 1
            """)
            reader = rel.to_arrow_reader(500_000)
            schema = reader.schema.with_metadata(meta)
            n = 0
            with pq.ParquetWriter(OUT / f"union_{split}.parquet", schema) as w:
                for b in reader:
                    w.write_batch(b.cast(schema) if b.schema != schema else pa.RecordBatch.from_arrays(b.columns, schema=schema))
                    n += b.num_rows
        log(f"union_c7_{split} : {n:,} lignes (+cond {cand.num_rows:,}) ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
