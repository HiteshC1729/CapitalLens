"""End-to-end build on a copy of the real raw store (Fed sources only). Skipped if absent."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from capitallens.config.settings import Settings
from capitallens.features.definitions import FEATURE_NAMES
from capitallens.processing import cli, dfast, pipeline, storage
from capitallens.processing import validation as val

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
needed = ["fed_data", "fed_dfast"]
pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not all((RAW / d).exists() for d in needed), reason="run capitallens-ingest first"
    ),
]


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("data")
    for sub in needed:
        shutil.copytree(RAW / sub, d / "raw" / sub)
        shutil.copytree(REPO / "data" / "manifests" / sub, d / "manifests" / sub)
    return d


@pytest.fixture(scope="module")
def built(data_dir):
    settings = Settings(data_dir=data_dir)
    return settings, pipeline.build(settings)


def con_for(settings: Settings):
    return duckdb.connect(str(settings.processed_dir / storage.DB_NAME), read_only=True)


# ----- reproducibility -----
def test_second_build_is_byte_identical_and_raw_data_untouched(data_dir, built):
    settings, first = built
    raw_before = tree_hash(data_dir / "raw")
    manifest_before = (data_dir / storage.MANIFEST_REL).read_bytes()
    second = pipeline.build(settings)
    assert second.parquet_sha256 == first.parquet_sha256
    assert (data_dir / storage.MANIFEST_REL).read_bytes() == manifest_before
    assert tree_hash(data_dir / "raw") == raw_before
    names = sorted(first.tables)
    assert storage.table_content_hashes(first.db_path, names) == storage.table_content_hashes(
        second.db_path, names
    )


def test_processing_manifest_lineage_and_no_timestamps(data_dir, built):
    m = json.loads((data_dir / storage.MANIFEST_REL).read_text())
    assert set(m["inputs_sha256"]) == {"fed_packages", "dfast"}
    assert set(m["inputs_sha256"]["fed_packages"]) == {"fed_chgdel", "fed_h15"}
    assert all(len(v["parquet_sha256"]) == 64 for v in m["outputs"].values())
    assert "FRED" not in json.dumps(m) and "ALFRED" not in json.dumps(m)
    assert m["parameters"]["point_in_time"].startswith("not built")


def test_cli_build_verify_summary(data_dir, monkeypatch, capsys):
    monkeypatch.setenv("CAPITALLENS_DATA_DIR", str(data_dir))
    assert cli.main(["build"]) == 0
    assert cli.main(["verify"]) == 0
    assert cli.main(["summary"]) == 0
    assert "rows (origins)" in capsys.readouterr().out
    victim = data_dir / "processed" / "feature_catalog.parquet"
    victim.write_bytes(victim.read_bytes() + b"x")
    assert cli.main(["verify"]) == 1
    assert cli.main(["build"]) == 0  # rebuilding repairs it


# ----- licensing: nothing restricted in the output -----
def test_no_fred_alfred_or_third_party_data_in_any_processed_table(built):
    _, res = built
    restricted = set(dfast.RESTRICTED_VARIABLES)
    for name, df in res.tables.items():
        assert restricted.isdisjoint(df.columns), f"{name} has a restricted column"
        text = " ".join(map(str, df.columns))
        assert "fred_" not in text.lower().replace("fed_", "")
    assert "alfred_realtime" not in res.tables and "features_point_in_time" not in res.tables
    lineage = res.tables["raw_file_lineage"]
    assert set(lineage["provider"]) == {"fed_data", "fed_dfast"}
    assert not lineage["url"].str.contains("stlouisfed").any()
    assert lineage["url"].str.startswith("https://www.federalreserve.gov/").all()


def test_raw_store_has_no_restricted_provider_directories():
    assert not (RAW / "fred").exists() and not (RAW / "alfred").exists()
    assert not (REPO / "data" / "manifests" / "fred").exists()
    assert not (REPO / "data" / "manifests" / "alfred").exists()


# ----- content of the real tables -----
def test_standardized_observations_keep_every_source_row_and_the_sentinel_never_loads(built):
    _, res = built
    obs = res.tables["fed_observations"]
    assert obs.groupby("series_id").size().to_dict() == {
        "FRB_CC_CHARGEOFF_RATE": 167, "FRB_CC_DELINQUENCY_RATE": 143, "FRB_PRIME_RATE": 18611,
    }  # fmt: skip
    assert obs["value"].min() > -100  # the Fed's -9999 'no data' sentinel is never a value
    assert obs["is_blank"].sum() == obs["value"].isna().sum() == 428
    prime_blank = obs[obs["is_blank"]]
    assert set(prime_blank["series_id"]) == {"FRB_PRIME_RATE"}
    assert (prime_blank["blank_class"] == "federal_holiday").sum() == 406
    assert (prime_blank["blank_class"] == "other_non_publication").sum() == 22
    assert obs["source_sha256"].str.len().eq(64).all()


def test_panel_is_complete_for_fed_series_and_macro_stops_at_the_fed_history(built):
    _, res = built
    panel = res.tables["quarterly_economic_panel"].set_index("quarter")
    assert panel.index[0] == "1985Q1" and panel.index[-1] == "2026Q3" and len(panel) == 167
    assert (
        panel.loc["1991Q1":, ["cc_nco_rate", "cc_delinquency_rate", "prime_rate"]]
        .notna()
        .all()
        .all()
    )
    macro = ["unemployment_rate", "real_gdp_growth", "real_dpi_growth", "cpi_inflation"]
    assert panel.loc[:"2025Q4", macro].notna().all().all()
    assert panel.loc["2026Q1":, macro].isna().all().all()  # not published in the file: left missing
    assert panel.loc["2025Q4", "unemployment_rate"] == 4.5  # the Fed's own figure, not estimated


def test_prime_rate_aggregation_matches_the_fed_quarterly_series(built):
    _, res = built
    c = res.tables["source_consistency"].iloc[0]
    assert c["variable"] == "prime_rate" and c["n_compared"] >= 160
    assert c["max_abs_diff"] <= 0.06 and c["share_within_rounding"] > 0.99


def test_dataset_sizes_and_labels(built):
    _, res = built
    retro, est, sf = (
        res.tables[k]
        for k in ("features_retrospective", "features_estimated_availability", "scenario_features")
    )
    assert len(retro) == len(est) == 143 and retro["origin_quarter"].iloc[0] == "1991Q1"
    assert retro["origin_quarter"].iloc[-1] == "2026Q3" and not retro["has_label"].iloc[-1]
    assert retro["dataset"].eq("retrospective_latest_revised").all()
    assert est["dataset"].eq("estimated_availability").all()
    assert int(retro["has_label"].sum()) == 142
    complete = retro[retro["has_label"] & retro[FEATURE_NAMES].notna().all(axis=1)]
    assert len(complete) == 139 and complete["origin_quarter"].iloc[0] == "1991Q2"
    assert complete["origin_quarter"].iloc[-1] == "2025Q4"
    pd.testing.assert_frame_equal(retro[FEATURE_NAMES], est[FEATURE_NAMES])
    assert len(sf) == 26 and sf["scenario_id"].value_counts().to_dict() == {
        "baseline": 13,
        "severely_adverse": 13,
    }


def test_estimated_timing_is_labelled_unverified(built):
    _, res = built
    a = res.tables["availability_assumptions"]
    assert not a["verified_release_dates"].any()
    assert (a["basis"].str.len() > 20).all()
    est = res.tables["features_estimated_availability"]
    assert est["timing_note"].str.contains("ESTIMATED").all()
    val.check_estimated_timing(est)


def test_purged_training_rows_use_estimated_label_dates(built):
    _, res = built
    est = res.tables["features_estimated_availability"]
    rows = val.usable_training_rows(
        est, "2024Q1", "origin_date_estimated", "label_available_date_estimated"
    )
    assert rows["origin_quarter"].max() == "2023Q4" and rows["origin_quarter"].min() == "1991Q1"
    origin = est.loc[est["origin_quarter"] == "2024Q1", "origin_date_estimated"].iloc[0]
    assert (rows["label_available_date_estimated"] <= origin).all()


def test_build_causality_and_alignment_hold_on_real_data(built):
    _, res = built
    panel = res.tables["quarterly_economic_panel"].set_index("quarter")
    val.check_feature_causality(panel, quarters=list(panel.index)[40::7])


# ----- SQL -----
QUERIES = sorted((REPO / "sql" / "queries").glob("*.sql"))


@pytest.mark.parametrize("path", QUERIES, ids=lambda p: p.name)
def test_every_sql_query_runs_and_returns_rows(built, path):
    settings, _ = built
    df = con_for(settings).execute(path.read_text()).fetchdf()
    assert len(df) > 0, f"{path.name} returned no rows"


def test_sql_results_match_the_dataframes(built):
    settings, _ = built
    con = con_for(settings)
    cov = (
        con.execute((REPO / "sql/queries/01_historical_observations.sql").read_text())
        .fetchdf()
        .set_index("series_id")
    )
    assert (
        cov.loc["FRB_CC_CHARGEOFF_RATE", "rows"] == 167
        and cov.loc["FRB_PRIME_RATE", "blank_rows"] == 428
    )
    perm = con.execute((REPO / "sql/queries/10_variable_permissions.sql").read_text()).fetchdf()
    assert set(perm.loc[~perm["permitted"], "standard_name"]) == set(dfast.RESTRICTED_VARIABLES)
    assert con.execute("SELECT COUNT(*) FROM v_feature_values").fetchone()[0] == 13 * 143 * 2


def test_database_has_expected_tables_and_lineage_resolves(built):
    settings, res = built
    con = con_for(settings)
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert set(res.tables) <= tables and {"v_feature_values", "v_variable_permissions"} <= tables
    assert not any("alfred" in t or "point_in_time" in t for t in tables)
    orphans = con.execute(
        "SELECT COUNT(*) FROM fed_observations o "
        "LEFT JOIN raw_file_lineage l ON l.sha256 = o.source_sha256 WHERE l.sha256 IS NULL"
    ).fetchone()[0]
    assert orphans == 0
