from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from capitallens.processing import storage


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "quarter": ["2024Q1", "2024Q2", "2024Q3"],
            "value": [1.5, np.nan, 3.25],
            "when": pd.to_datetime(["2024-03-31", "2024-06-30", "2024-09-30"]),
            "flag": [True, False, True],
        }
    )


def test_parquet_is_deterministic_and_preserves_nan_and_types(tmp_path):
    a = storage.write_parquet(frame(), tmp_path / "a.parquet")
    b = storage.write_parquet(frame(), tmp_path / "b.parquet")
    assert a == b
    back = pd.read_parquet(tmp_path / "a.parquet")
    assert back["value"].isna().tolist() == [False, True, False]  # missing stays missing
    assert str(back["value"].dtype) == "float64" and str(back["when"].dtype).startswith(
        "datetime64"
    )
    changed = frame().assign(value=[1.5, np.nan, 3.26])
    assert storage.write_parquet(changed, tmp_path / "c.parquet") != a


def test_duckdb_is_built_from_parquet_with_views_and_hashes_are_stable(tmp_path):
    storage.write_all({"t": frame()}, tmp_path)
    sql = tmp_path / "sql"
    sql.mkdir()
    (sql / "views.sql").write_text("CREATE VIEW v_t AS SELECT quarter FROM t WHERE value IS NULL;")
    db = storage.build_duckdb(
        tmp_path, sql, ["t"], extra_sql=["CREATE VIEW v_all AS SELECT * FROM t"]
    )
    con = duckdb.connect(str(db), read_only=True)
    assert con.execute("SELECT quarter FROM v_t").fetchall() == [("2024Q2",)]
    assert con.execute("SELECT COUNT(*) FROM v_all").fetchone() == (3,)
    con.close()
    h1 = storage.table_content_hashes(db, ["t"])
    db2 = storage.build_duckdb(tmp_path, sql, ["t"])
    assert storage.table_content_hashes(db2, ["t"]) == h1
    assert not list(tmp_path.glob(".*tmp*"))  # no temp files left behind
