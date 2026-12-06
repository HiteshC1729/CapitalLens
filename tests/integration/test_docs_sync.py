"""Documentation that is generated from code must match the code and the database."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import duckdb
import pytest

from capitallens.config.settings import Settings
from capitallens.features.definitions import FEATURE_NAMES, SCENARIO_CORE
from capitallens.processing.dictionary import FEATURE_TABLES, TABLES
from capitallens.processing.storage import DB_NAME

REPO = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location("make_docs", REPO / "scripts" / "make_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generated_docs_are_up_to_date():
    mod = load_script()
    assert (REPO / "docs/DATA_DICTIONARY.md").read_text() == mod.data_dictionary()
    assert (REPO / "docs/FEATURE_CATALOG.md").read_text() == mod.feature_catalog()


@pytest.mark.realdata
@pytest.mark.skipif(
    not (Settings().processed_dir / DB_NAME).exists(), reason="run capitallens-process build"
)
def test_dictionary_documents_every_column_and_nothing_else():
    con = duckdb.connect(str(Settings().processed_dir / DB_NAME), read_only=True)
    actual_tables = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'"
        ).fetchall()
    }
    assert actual_tables == set(TABLES), (
        f"undocumented/obsolete tables: {actual_tables ^ set(TABLES)}"
    )
    for table, (_purpose, columns) in TABLES.items():
        actual = [r[0] for r in con.execute(f'DESCRIBE "{table}"').fetchall()]
        extra = {"all": FEATURE_NAMES, "scenario_core": SCENARIO_CORE}.get(
            FEATURE_TABLES.get(table), []
        )
        documented = set(columns) | set(extra)
        assert set(actual) == documented, (
            f"{table}: undocumented={sorted(set(actual) - documented)} "
            f"invented={sorted(documented - set(actual))}"
        )


@pytest.mark.realdata
@pytest.mark.skipif(
    not (Settings().processed_dir / DB_NAME).exists(), reason="run capitallens-process build"
)
def test_schema_doc_mentions_every_table_view_and_query_file():
    text = (REPO / "docs" / "DATABASE_SCHEMA.md").read_text()
    con = duckdb.connect(str(Settings().processed_dir / DB_NAME), read_only=True)
    tables = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE schema_name='main'"
        ).fetchall()
    ]
    views = [
        r[0]
        for r in con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()
    ]
    missing = [n for n in tables + views if f"`{n}`" not in text]
    assert not missing, f"DATABASE_SCHEMA.md does not mention: {missing}"
    for q in sorted((REPO / "sql" / "queries").glob("*.sql")):
        assert q.name in text, f"{q.name} not listed in DATABASE_SCHEMA.md"
