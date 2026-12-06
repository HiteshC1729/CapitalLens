"""Build: permitted raw files -> standardized tables -> datasets -> Parquet -> DuckDB.

Sources are the Federal Reserve Board only (CHGDEL, H.15, stress-test files). Every step is
deterministic. The build refuses to write outputs if a leakage or alignment check fails. Raw
data is only read.

Datasets (kept distinct on purpose):
* ``features_retrospective``: latest-revised values, no timing. Hindsight bias.
* ``features_estimated_availability``: the same rows plus ASSUMED timing for purged splits.
  Not verified release dates. Revision bias is not removed.
* point in time: NOT built. No permitted source of historical vintages. The builder
  (``pointintime.py``) is kept as infrastructure and tested on synthetic data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from capitallens.config.settings import Settings
from capitallens.config.sources import SourcesConfig, load_sources
from capitallens.features.definitions import SCENARIO_CORE, SCENARIO_UNAVAILABLE
from capitallens.ingestion.store import RawStore
from capitallens.processing import (
    availability,
    datasets,
    dfast,
    direct,
    storage,
    validation,
)
from capitallens.processing.calendar import quarter_range

log = logging.getLogger(__name__)

PANEL_FIRST = "1985Q1"
PARAMETERS = {
    "panel_first_quarter": PANEL_FIRST,
    "retrospective_first_origin": datasets.RETRO_FIRST_ORIGIN,
    "scenario_first_origin": datasets.SCENARIO_ORIGIN_START,
    "daily_to_quarterly": "mean of monthly means of business-day values (blanks excluded)",
    "macro_source": "Federal Reserve stress-test historical file (actual), as published",
    "estimated_origin_offset_days": availability.ORIGIN_OFFSET_DAYS,
    "point_in_time": "not built (no permitted vintage source)",
}


@dataclass
class BuildResult:
    tables: dict[str, pd.DataFrame]
    db_path: Path
    parquet_sha256: dict[str, str]
    manifest_path: Path


def _last_quarter_with_target(qlong: pd.DataFrame) -> str:
    t = qlong[(qlong["series_id"] == "FRB_CC_CHARGEOFF_RATE") & qlong["value"].notna()]
    return str(t["quarter"].max())


def _feature_view_sql() -> list[str]:
    from capitallens.features.definitions import FEATURE_NAMES

    parts = []
    for table, label in (
        ("features_retrospective", datasets.RETRO_LABEL),
        ("features_estimated_availability", datasets.EST_LABEL),
    ):
        selects = " UNION ALL ".join(
            f"SELECT '{label}' AS dataset, origin_quarter, '{f}' AS feature, "
            f"{f} AS value FROM {table}"
            for f in FEATURE_NAMES
        )
        parts.append(selects)
    return ["CREATE VIEW v_feature_values AS " + " UNION ALL ".join(parts)]


def build(settings: Settings | None = None, config: SourcesConfig | None = None) -> BuildResult:
    settings = settings or Settings()
    config = config or load_sources(settings.sources_path)
    store = RawStore(settings.data_path)

    # ---- standardize Fed package series and aggregate to quarters ----
    obs = direct.load_observations(store, config)
    qlong = direct.quarterly_long(obs)
    last_target = _last_quarter_with_target(qlong)

    # ---- Fed historical macro and scenarios (restricted columns already dropped) ----
    scen = dfast.load_scenarios(store, config)
    actual = scen.table[scen.table["scenario_id"] == "actual"]

    panel = direct.build_panel(qlong, actual, PANEL_FIRST, last_target)
    log.info("panel %s..%s (%d rows)", PANEL_FIRST, last_target, len(panel))
    consistency = dfast.compatibility_report(actual, panel, variables=["prime_rate"])

    # ---- dataset A, then estimated availability ----
    retro = datasets.build_retrospective(panel, last_target)
    validation.check_feature_causality(panel, quarters=quarter_range("1992Q1", last_target)[::3])
    validation.check_target_alignment(retro, panel["cc_nco_rate"], "target_latest", "target")
    est = datasets.build_estimated_availability(retro)
    validation.check_estimated_timing(est)

    # ---- scenario features ----
    scenario_features = datasets.build_scenario_features(scen.table)
    validation.check_scenario_features(scenario_features, SCENARIO_CORE, SCENARIO_UNAVAILABLE)

    tables: dict[str, pd.DataFrame] = {
        "raw_file_lineage": storage.lineage_table(store),
        "fed_observations": obs,
        "fed_quarterly": qlong,
        "quarterly_economic_panel": panel.reset_index(),
        "dfast_variables": dfast.VARIABLE_DICTIONARY,
        "dfast_scenarios": scen.table,
        "source_consistency": consistency,
        "availability_assumptions": availability.assumptions_table(),
        "feature_catalog": datasets.feature_catalog(),
        "features_retrospective": retro,
        "features_estimated_availability": est,
        "scenario_features": scenario_features,
        "dataset_summary": datasets.dataset_summary(retro, est, scenario_features),
    }
    return _write(settings, store, config, tables, scen, settings.processed_dir)


def _write(
    settings: Settings,
    store: RawStore,
    config: SourcesConfig,
    tables: dict[str, pd.DataFrame],
    scen: dfast.ScenarioData,
    processed: Path,
) -> BuildResult:
    outputs = storage.write_all(tables, processed)
    names = sorted(tables)
    db_path = storage.build_duckdb(
        processed, settings.project_root / "sql", names, extra_sql=_feature_view_sql()
    )
    hashes = storage.table_content_hashes(db_path, names)
    inputs_sha: dict[str, object] = {
        "fed_packages": {
            p.id: store.load_manifest("fed_data", p.id, "").latest_passed().sha256  # type: ignore[union-attr]
            for p in config.fed_packages
        },
        "dfast": scen.source_sha256,
    }
    manifest = storage.write_processing_manifest(
        settings.data_path, outputs, inputs_sha, PARAMETERS, hashes
    )
    return BuildResult(tables, db_path, outputs.parquet_sha256, manifest)
