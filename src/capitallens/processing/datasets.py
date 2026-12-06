"""Analytical datasets: retrospective (A), scenario features, and compatibility checks.

Dataset A uses the latest-revised Federal Reserve values over the longest compatible period. It is
labelled retrospective because every historical value is shown as revised *today*, which
no forecaster could have known at the time (hindsight bias). Dataset B (point in time)
lives in ``pointintime.py``.
"""

from __future__ import annotations

import pandas as pd

from capitallens.features.definitions import (
    FEATURE_NAMES,
    FEATURES,
    SCENARIO_CORE,
    SCENARIO_RECURSIVE,
    SCENARIO_UNAVAILABLE,
    build_features,
)
from capitallens.processing.availability import ORIGIN_OFFSET_DAYS, assumptions_table
from capitallens.processing.calendar import add_quarters, quarter_end, quarter_range
from capitallens.processing.dfast import SCENARIO_VARIABLES

RETRO_FIRST_ORIGIN = "1991Q1"
RETRO_LABEL = "retrospective_latest_revised"
RETRO_WARNING = (
    "All values are the latest revision as of retrieval. Revised history (seasonal factors, "
    "benchmark revisions) was not known at the time, so back-tests on this dataset are "
    "optimistic. Use the point-in-time dataset for honest evaluation."
)
SCENARIO_ORIGIN_START = "2025Q4"


def build_retrospective(panel: pd.DataFrame, last_labeled_quarter: str) -> pd.DataFrame:
    """One row per origin quarter from 1991Q1 to the last quarter with a published target.

    ``target_latest`` is next quarter's CORCCACBS. The final origin has no label yet and is
    kept as an unlabeled forecast row (``has_label`` False).
    """
    feats = build_features(panel)
    origins = quarter_range(RETRO_FIRST_ORIGIN, last_labeled_quarter)
    df = pd.DataFrame({"origin_quarter": origins})
    df["target_quarter"] = df["origin_quarter"].map(lambda q: add_quarters(q, 1))
    df["target_latest"] = df["target_quarter"].map(panel["cc_nco_rate"])
    df["has_label"] = df["target_latest"].notna()
    df = df.merge(
        feats.reset_index().rename(columns={"quarter": "origin_quarter"}),
        on="origin_quarter",
        how="left",
    )
    df["features_complete_ordinary"] = df[FEATURE_NAMES].notna().all(axis=1)
    df["features_complete_scenario_core"] = df[SCENARIO_CORE].notna().all(axis=1)
    df["dataset"] = RETRO_LABEL
    df["bias_warning"] = RETRO_WARNING
    return df


EST_LABEL = "estimated_availability"
EST_NOTE = (
    "Origin and label dates are ESTIMATED from assumed lags (availability_assumptions), not "
    "verified release dates. Values are still latest-revised, so revision bias is NOT removed."
)


def build_estimated_availability(retro: pd.DataFrame) -> pd.DataFrame:
    """Dataset A plus assumed timing, for purged (label-aware) back-test splits.

    Features are identical to the retrospective rows. The additions are an estimated origin
    date (quarter end + ``ORIGIN_OFFSET_DAYS``), an estimated date the label becomes
    available, and a flag that every input's assumed lag fits before the origin. Rows whose
    inputs do not fit are kept and flagged, never dropped.
    """
    ok = bool(assumptions_table()["fits_before_origin_offset"].all())
    df = retro.drop(columns=["dataset", "bias_warning"]).copy()
    offset = pd.Timedelta(days=ORIGIN_OFFSET_DAYS)
    origin = [pd.Timestamp(quarter_end(q)) + offset for q in df["origin_quarter"]]
    label = [pd.Timestamp(quarter_end(q)) + offset for q in df["target_quarter"]]
    df.insert(1, "origin_date_estimated", origin)
    df.insert(3, "label_available_date_estimated", label)
    df["all_assumed_lags_fit_origin"] = ok
    df["dataset"] = EST_LABEL
    df["timing_note"] = EST_NOTE
    return df


def scenario_panel(scenarios: pd.DataFrame, scenario_id: str) -> pd.DataFrame:
    """Fed actual history followed by one scenario, indexed by quarter label."""
    actual = scenarios[scenarios["scenario_id"] == "actual"]
    future = scenarios[scenarios["scenario_id"] == scenario_id]
    both = pd.concat([actual, future]).set_index("quarter")
    panel = both[SCENARIO_VARIABLES].copy()
    panel.index.name = "quarter"
    return panel


def build_scenario_features(scenarios: pd.DataFrame) -> pd.DataFrame:
    """Scenario-compatible features for each scenario from 2025Q4 to the last origin.

    Only features whose status is ``direct`` or ``derived`` are produced. Charge-off lags
    need recursive model forecasts and delinquency needs extra assumptions, so they are
    absent by design.
    """
    specs = [f for f in FEATURES if f.name in SCENARIO_CORE]
    parts = []
    for sid in ("baseline", "severely_adverse"):
        panel = scenario_panel(scenarios, sid)
        feats = build_features(panel, specs)
        last = panel.index[-1]
        origins = quarter_range(SCENARIO_ORIGIN_START, add_quarters(last, -1))
        out = feats.loc[origins].reset_index().rename(columns={"quarter": "origin_quarter"})
        out.insert(0, "scenario_id", sid)
        out.insert(2, "target_quarter", out["origin_quarter"].map(lambda q: add_quarters(q, 1)))
        out.insert(3, "origin_is_actual_history", out["origin_quarter"] <= SCENARIO_ORIGIN_START)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def dataset_summary(
    retro: pd.DataFrame, est: pd.DataFrame, scenario_features: pd.DataFrame
) -> pd.DataFrame:
    """Row and usable-sample counts for each analytical dataset (``value`` or ``text``)."""

    def block(name: str, df: pd.DataFrame) -> list[dict]:
        labeled = df[df["has_label"]]
        ordinary = labeled[FEATURE_NAMES].notna().all(axis=1)
        core = labeled[SCENARIO_CORE].notna().all(axis=1)
        complete = labeled.loc[ordinary, "origin_quarter"]
        rows: list[tuple[str, float | None, str | None]] = [
            ("rows (origins)", float(len(df)), None),
            ("labeled rows (target published)", float(len(labeled)), None),
            ("labeled rows with all ordinary features", float(ordinary.sum()), None),
            ("labeled rows with all scenario-core features", float(core.sum()), None),
            ("unlabeled forecast rows", float((~df["has_label"]).sum()), None),
            ("first origin", None, str(df["origin_quarter"].iloc[0])),
            ("last origin", None, str(df["origin_quarter"].iloc[-1])),
            ("first complete origin", None, str(complete.iloc[0]) if len(complete) else None),
            ("last complete origin", None, str(complete.iloc[-1]) if len(complete) else None),
        ]  # fmt: skip
        return [{"dataset": name, "metric": m, "value": v, "text": s} for m, v, s in rows]

    rows = block(RETRO_LABEL, retro) + block(EST_LABEL, est)
    rows.append(
        {
            "dataset": "point_in_time",
            "metric": "status",
            "value": None,
            "text": "not built: no permitted vintage source",
        }
    )
    extra = [
        ("scenario_features", "rows", float(len(scenario_features)), None),
        ("features", "candidate features", float(len(FEATURE_NAMES)), None),
        ("features", "scenario-core features", float(len(SCENARIO_CORE)), None),
        ("features", "scenario recursive-only features", float(len(SCENARIO_RECURSIVE)), None),
        ("features", "scenario-unavailable features", float(len(SCENARIO_UNAVAILABLE)), None),
    ]
    rows += [{"dataset": d, "metric": m, "value": v, "text": s} for d, m, v, s in extra]
    return pd.DataFrame(rows)


def feature_catalog() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "feature": f.name,
                "description": f.description,
                "formula": f.formula,
                "unit": f.unit,
                "source_series": ",".join(f.source_series),
                "quarters_of_history_needed": max(f.needs.values()),
                "scenario_status": f.scenario_status,
                "in_ordinary_set": True,
                "in_scenario_core_set": f.in_scenario_core,
                "rationale": f.rationale,
            }
            for f in FEATURES
        ]
    )
