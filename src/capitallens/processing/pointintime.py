"""Point-in-time (strict real-time) dataset builder. REUSABLE INFRASTRUCTURE.

No permitted vintage source is connected for the MVP, so the production build does not
call this module. It is tested with synthetic histories (tests/pit_sim.py). Series ids
below are labels used by the synthetic tests and by the level-based panel in
``economics.py``; they are not an endorsement of a data source.

Original description:

Definitions (also in docs/METHODOLOGY.md):

* **Origin quarter** ``q``: a quarter whose charge-off rate (CORCCACBS) has a
  first-publication date.
* **Origin date** ``O_q``: the later of the first-publication dates of CORCCACBS and
  DRCCLACBS for quarter ``q`` (they are published together). Data published *on* the
  origin date count as available.
* **Information set**: for each series, the values a vintage source shows as valid on ``O_q``
  (``values_as_of``). Revised history is used as it stood on that date, not as it is now.
* **Target** ``y_{q+1}``: CORCCACBS for the next quarter. First release and latest-revised
  values are both stored. The label becomes known on the first-publication date of
  quarter ``q+1``.
* The strict dataset starts at the first quarter with a real first-publication date.
  Earlier quarters have no real-time record and are not fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from capitallens.features.definitions import FEATURE_NAMES, FeatureSpec, build_features
from capitallens.ingestion.realtime import RealtimeHistory, initial_releases
from capitallens.ingestion.vintages import rows_as_of
from capitallens.processing.aggregate import ObservationFrame, aggregate_quarterly
from capitallens.processing.calendar import add_quarters, quarter_end, quarter_range
from capitallens.processing.economics import VARIABLES, add_growth

TARGET_ID = "CORCCACBS"
PAIRED_ID = "DRCCLACBS"
PANEL_START = "1989Q4"
MISSING = {"", "."}


@dataclass(frozen=True)
class PointInTimeInputs:
    histories: dict[str, RealtimeHistory]
    frequencies: dict[str, str]

    def source_sha256(self) -> dict[str, list[str]]:
        return {sid: list(h.source_sha256) for sid, h in self.histories.items()}


def forecast_origins(inputs: PointInTimeInputs) -> pd.DataFrame:
    """One row per origin quarter with its origin date and next-quarter label timing."""
    nco = initial_releases(inputs.histories[TARGET_ID])
    dq = initial_releases(inputs.histories[PAIRED_ID])
    rows = []
    for period in sorted(nco):
        label = f"{period.year}Q{(period.month - 1) // 3 + 1}"
        value, released = nco[period]
        paired = dq.get(period)
        origin = max(released, paired[1]) if paired else released
        rows.append(
            {
                "origin_quarter": label,
                "origin_date": pd.Timestamp(origin),
                "nco_first_release_date": pd.Timestamp(released),
                "dq_first_release_date": pd.Timestamp(paired[1]) if paired else pd.NaT,
                "nco_first_release_value": float(value),
            }
        )
    df = pd.DataFrame(rows)
    df["target_quarter"] = df["origin_quarter"].map(lambda q: add_quarters(q, 1))
    df["target_first_release_date"] = df["target_quarter"].map(
        {r.origin_quarter: r.nco_first_release_date for r in df.itertuples()}
    )
    df["target_first_release_value"] = df["target_quarter"].map(
        dict(zip(df["origin_quarter"], df["nco_first_release_value"], strict=True))
    )
    df["label_available_date"] = df["target_first_release_date"]
    return df.drop(columns=["nco_first_release_value"])


def snapshot_observations(
    history: RealtimeHistory, frequency: str, as_of: date
) -> tuple[pd.DataFrame, date | None]:
    """Observations of one series as they stood on ``as_of``.

    Returns the frame and the latest ``realtime_start`` among rows used (the newest
    publication that influences the snapshot), so callers can prove nothing is newer
    than ``as_of``.
    """
    # Values and provenance come from the SAME selected rows, so the "newest vintage used"
    # reported to the validator cannot disagree with the data that was actually used.
    used = rows_as_of(history.rows, as_of)
    if not used:
        return pd.DataFrame(columns=["observation_date", "value"]), None
    latest_start = max(start for _p, _v, start, _e in used)
    df = pd.DataFrame(
        {
            "observation_date": pd.to_datetime([p for p, _v, _s, _e in used]),
            "value": [np.nan if v in MISSING else float(v) for _p, v, _s, _e in used],
        }
    ).sort_values("observation_date", ignore_index=True)
    return df, latest_start


def snapshot_panel(
    inputs: PointInTimeInputs, as_of: date, last_quarter: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quarterly panel (levels + growth) from the snapshot on ``as_of``, up to ``last_quarter``.

    Also returns a per-series availability table for the last quarter.
    """
    labels = quarter_range(PANEL_START, last_quarter)
    start_ts = pd.Timestamp(quarter_end(add_quarters(PANEL_START, -1)))
    frames: dict[str, pd.Series] = {}
    avail = []
    for sid, var in VARIABLES.items():
        obs, latest_start = snapshot_observations(
            inputs.histories[sid], inputs.frequencies[sid], as_of
        )
        obs = obs[obs["observation_date"] > start_ts]
        agg = aggregate_quarterly(ObservationFrame(sid, inputs.frequencies[sid], obs))
        if agg.empty:
            series = pd.Series(np.nan, index=labels)
            status, n_obs = "absent", 0
        else:
            series = agg.set_index("quarter")["value"].reindex(labels)
            row = agg[agg["quarter"] == last_quarter]
            status = row["status"].iloc[0] if len(row) else "absent"
            n_obs = int(row["n_observed"].iloc[0]) if len(row) else 0
        frames[var.name] = series.astype("float64")
        avail.append(
            {
                "series_id": sid,
                "variable": var.name,
                "quarter_status_at_origin": status,
                "n_observed_in_origin_quarter": n_obs,
                "latest_vintage_used": pd.Timestamp(latest_start) if latest_start else pd.NaT,
            }
        )
    panel = add_growth(pd.DataFrame(frames, index=labels))
    panel.index.name = "quarter"
    return panel, pd.DataFrame(avail)


def build_point_in_time(
    inputs: PointInTimeInputs,
    latest_target: pd.Series,
    specs: list[FeatureSpec] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The strict dataset (one row per origin) and its availability matrix."""
    origins = forecast_origins(inputs)
    rows, avails = [], []
    for o in origins.itertuples():
        as_of = o.origin_date.date()
        panel, avail = snapshot_panel(inputs, as_of, o.origin_quarter)
        feats = build_features(panel, specs).loc[o.origin_quarter]
        row = {"origin_quarter": o.origin_quarter, **feats.to_dict()}
        row["max_vintage_date_used"] = avail["latest_vintage_used"].max()
        rows.append(row)
        avail.insert(0, "origin_quarter", o.origin_quarter)
        avail.insert(1, "origin_date", o.origin_date)
        avails.append(avail)
    feats_df = pd.DataFrame(rows)
    out = origins.merge(feats_df, on="origin_quarter", how="left", validate="one_to_one")
    out["target_latest_revised"] = out["target_quarter"].map(latest_target)
    out["has_label"] = out["target_first_release_value"].notna()
    out["dataset"] = "point_in_time"
    return out, pd.concat(avails, ignore_index=True)


FEATURE_COLUMNS = FEATURE_NAMES
