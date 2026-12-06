"""Parquet and DuckDB output, plus the processing manifest (lineage).

Parquet files are written with fixed options so identical data gives identical bytes. The
DuckDB file is rebuilt from the Parquet files each run. Because a DuckDB file is not
byte-reproducible, reproducibility is checked through the Parquet hashes and through a
content hash of every table.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from capitallens.ingestion.store import RawStore

DB_NAME = "capitallens.duckdb"
MANIFEST_REL = Path("manifests") / "processed" / "processing_manifest.json"


def write_parquet(df: pd.DataFrame, path: Path) -> str:
    """Write deterministically, return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    pq.write_table(
        table,
        tmp,
        compression="zstd",
        compression_level=3,
        use_dictionary=True,
        write_statistics=True,
        version="2.6",
        data_page_version="2.0",
    )
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lineage_table(store: RawStore) -> pd.DataFrame:
    """One row per stored raw version: where it came from and whether it validated."""
    rows = []
    for path in store.iter_manifest_files():
        manifest = store.load_manifest(path.parent.name, path.stem, "")
        for v in manifest.versions:
            rows.append(
                {
                    "provider": manifest.provider,
                    "source_id": manifest.source_id,
                    "description": manifest.description,
                    "sha256": v.sha256,
                    "raw_path": v.raw_path,
                    "size_bytes": v.size_bytes,
                    "url": v.retrieval.url,
                    "retrieved_at_utc": pd.Timestamp(v.retrieval.retrieved_at_utc).tz_localize(
                        None
                    ),
                    "validation_passed": v.validation.passed,
                    "vintages_sampled": bool(v.extra.get("vintages_sampled", False)),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["provider", "source_id", "retrieved_at_utc"], ignore_index=True
    )


@dataclass(frozen=True)
class WrittenOutputs:
    parquet_sha256: dict[str, str]
    rows: dict[str, int]
    columns: dict[str, int]


def write_all(tables: dict[str, pd.DataFrame], processed_dir: Path) -> WrittenOutputs:
    sha, rows, cols = {}, {}, {}
    for name in sorted(tables):
        df = tables[name]
        sha[name] = write_parquet(df, processed_dir / f"{name}.parquet")
        rows[name], cols[name] = len(df), df.shape[1]
    return WrittenOutputs(sha, rows, cols)


def build_duckdb(
    processed_dir: Path, sql_dir: Path, tables: list[str], extra_sql: list[str] | None = None
) -> Path:
    """Create ``capitallens.duckdb`` from the Parquet files and apply the SQL views."""
    db_path = processed_dir / DB_NAME
    tmp = processed_dir / f".{DB_NAME}.tmp-{os.getpid()}"
    for stale in (tmp, Path(str(tmp) + ".wal")):
        stale.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    try:
        for name in tables:
            parquet = (processed_dir / f"{name}.parquet").as_posix()
            con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM read_parquet(?)', [parquet])
        for statement in extra_sql or []:
            con.execute(statement)
        views = sql_dir / "views.sql"
        if views.exists():
            con.execute(views.read_text(encoding="utf-8"))
        con.execute("CHECKPOINT")
    finally:
        con.close()
    for stale in (db_path, Path(str(db_path) + ".wal")):
        stale.unlink(missing_ok=True)
    os.replace(tmp, db_path)
    return db_path


def table_content_hashes(db_path: Path, tables: list[str]) -> dict[str, str]:
    """Order-independent content hash per table, for reproducibility checks."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        out = {}
        for name in tables:
            cols = [r[0] for r in con.execute(f'DESCRIBE "{name}"').fetchall()]
            order = ", ".join(f'"{c}"' for c in cols)
            rows = con.execute(f'SELECT * FROM "{name}" ORDER BY {order}').fetchall()
            out[name] = hashlib.sha256(repr(rows).encode()).hexdigest()
        return out
    finally:
        con.close()


def write_processing_manifest(
    data_dir: Path,
    outputs: WrittenOutputs,
    inputs_sha256: dict[str, object],
    parameters: dict[str, object],
    db_table_hashes: dict[str, str],
) -> Path:
    path = data_dir / MANIFEST_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "note": (
            "Lineage for derived data. Contains no timestamps: identical inputs and code give "
            "an identical manifest. Raw inputs are identified by SHA-256."
        ),
        "parameters": parameters,
        "inputs_sha256": inputs_sha256,
        "outputs": {
            name: {
                "parquet_sha256": outputs.parquet_sha256[name],
                "rows": outputs.rows[name],
                "columns": outputs.columns[name],
                "duckdb_table_sha256": db_table_hashes.get(name),
            }
            for name in sorted(outputs.parquet_sha256)
        },
    }
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return path
