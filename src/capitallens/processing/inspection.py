"""Read-only helpers for inspecting the analytical database (used by the notebook).

All processing logic lives in the pipeline. These functions only query and reshape
tables that already exist, so the notebook stays a verification tool.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from capitallens.config.settings import Settings
from capitallens.features.definitions import FEATURE_NAMES
from capitallens.processing.storage import DB_NAME

QUERY_DIR = Path(__file__).resolve().parents[3] / "sql" / "queries"


def connect(settings: Settings | None = None) -> duckdb.DuckDBPyConnection:
    settings = settings or Settings()
    db = settings.processed_dir / DB_NAME
    if not db.exists():
        raise FileNotFoundError(f"{db} not found. Run `uv run capitallens-process build`.")
    return duckdb.connect(str(db), read_only=True)


def run_query_file(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    """Run ``sql/queries/<name>.sql``."""
    path = QUERY_DIR / (name if name.endswith(".sql") else f"{name}.sql")
    return con.execute(path.read_text(encoding="utf-8")).fetchdf()


def raw_vs_transformed(
    con: duckdb.DuckDBPyConnection, series_id: str, start: str, end: str
) -> pd.DataFrame:
    """Native observations beside the quarterly value built from them."""
    return con.execute(
        """
        SELECT o.observation_date, o.value AS native_value, o.is_blank, o.blank_class,
               q.quarter, q.aggregation, q.status AS quarter_status, q.value AS quarterly_value
        FROM fed_observations o
        JOIN fed_quarterly q
          ON q.series_id = o.series_id
         AND q.quarter = CAST(YEAR(o.observation_date) AS VARCHAR) || 'Q'
                         || CAST(QUARTER(o.observation_date) AS VARCHAR)
        WHERE o.series_id = ? AND o.observation_date BETWEEN ? AND ?
        ORDER BY o.observation_date
        """,
        [series_id, start, end],
    ).fetchdf()


DATASETS = ("retrospective_latest_revised", "estimated_availability")


def availability_matrix(con: duckdb.DuckDBPyConnection, dataset: str) -> pd.DataFrame:
    """Rows = origins, columns = features, values 1 if the feature has a value."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; available: {DATASETS}")
    df = con.execute(
        "SELECT origin_quarter, feature, value IS NOT NULL AS available "
        "FROM v_feature_values WHERE dataset = ?",
        [dataset],
    ).fetchdf()
    wide = df.pivot(index="origin_quarter", columns="feature", values="available").astype(int)
    return wide.reindex(columns=FEATURE_NAMES).sort_index()


def usable_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return run_query_file(con, "08_usable_samples")
