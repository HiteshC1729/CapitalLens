"""Convert observations of any frequency to quarterly values, with explicit completeness.

Policy (one rule per native frequency, no interpolation, no forward-fill):

* quarterly   -> the value itself.
* monthly     -> mean of the three monthly values (the Federal Reserve's convention for
                 unemployment and for the CPI and income levels behind its growth rates).
                 All three months must be present. A quarter with a blank month is NOT
                 averaged over the remaining months; ``value`` stays missing and the
                 mean of what exists is kept separately in ``value_if_partial``.
* daily       -> mean of daily values within each month, then mean of the three monthly
                 means (the Fed describes its prime rate as a quarterly average of a
                 monthly series). Blank weekdays are classified, not filled: a blank on a
                 federal holiday is a non-business day, any other blank weekday is a
                 non-publication. Neither makes a month incomplete; a month with no
                 numeric day does.

Status of each quarter: ``complete``, ``partial_missing`` (an expected observation is
blank or absent although later data exist) or ``in_progress`` (the data end inside the
quarter, so the remainder is not yet published).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from capitallens.processing.calendar import (
    classify_blank_weekday,
    federal_holidays,
    quarter_end,
    quarter_labels,
    quarter_start,
)

COMPLETE = "complete"
PARTIAL = "partial_missing"
IN_PROGRESS = "in_progress"
UNPUBLISHED = "unpublished"  # used by callers for quarters with no source row at all

QUARTER_COLUMNS = [
    "series_id",
    "quarter",
    "quarter_start",
    "quarter_end",
    "aggregation",
    "value",
    "value_if_partial",
    "status",
    "n_observed",
    "n_expected",
    "n_blank_in_source",
    "n_blank_federal_holiday",
    "n_blank_other_non_publication",
]


@dataclass(frozen=True)
class ObservationFrame:
    """Observations of one series: ``observation_date`` and ``value`` (NaN means blank)."""

    series_id: str
    frequency: str
    data: pd.DataFrame

    def __post_init__(self) -> None:
        cols = set(self.data.columns)
        if not {"observation_date", "value"} <= cols:
            raise ValueError("data needs observation_date and value columns")
        if self.frequency not in ("quarterly", "monthly", "daily"):
            raise ValueError(f"unsupported frequency: {self.frequency}")
        if self.data["observation_date"].duplicated().any():
            raise ValueError(f"{self.series_id}: duplicate observation dates")


def _row(series_id: str, label: str, aggregation: str, **kw: object) -> dict:
    base: dict = {
        "series_id": series_id,
        "quarter": label,
        "quarter_start": pd.Timestamp(quarter_start(label)),
        "quarter_end": pd.Timestamp(quarter_end(label)),
        "aggregation": aggregation,
        "value": np.nan,
        "value_if_partial": np.nan,
        "status": COMPLETE,
        "n_observed": 0,
        "n_expected": 0,
        "n_blank_in_source": 0,
        "n_blank_federal_holiday": 0,
        "n_blank_other_non_publication": 0,
    }
    base.update(kw)
    return base


def aggregate_quarterly(obs: ObservationFrame) -> pd.DataFrame:
    """Quarterly table for one series. Only quarters that have at least one source row."""
    if obs.data.empty:
        return pd.DataFrame(columns=QUARTER_COLUMNS)
    df = obs.data.sort_values("observation_date").reset_index(drop=True)
    if obs.frequency == "quarterly":
        rows = _native(obs.series_id, df)
    elif obs.frequency == "monthly":
        rows = _monthly(obs.series_id, df)
    else:
        rows = _daily(obs.series_id, df)
    out = pd.DataFrame(rows, columns=QUARTER_COLUMNS)
    return out.sort_values("quarter").reset_index(drop=True)


def _native(series_id: str, df: pd.DataFrame) -> list[dict]:
    rows = []
    labels = quarter_labels(df["observation_date"])
    for label, value in zip(labels, df["value"], strict=True):
        blank = bool(pd.isna(value))
        rows.append(
            _row(
                series_id,
                label,
                "native_quarterly",
                value=np.nan if blank else float(value),
                status=PARTIAL if blank else COMPLETE,
                n_observed=0 if blank else 1,
                n_expected=1,
                n_blank_in_source=int(blank),
            )
        )
    return rows


def _monthly(series_id: str, df: pd.DataFrame) -> list[dict]:
    last_date = df["observation_date"].max()
    last_month = (last_date.year, last_date.month)
    df = df.assign(quarter=quarter_labels(df["observation_date"]))
    rows = []
    for label, grp in df.groupby("quarter", sort=True):
        numeric = grp["value"].dropna()
        n_blank = int(grp["value"].isna().sum())
        q_last_month = (int(label[:4]), 3 * int(label[-1]))
        data_ends_before_quarter_does = last_month < q_last_month
        if len(numeric) == 3:
            status = COMPLETE
        elif data_ends_before_quarter_does and n_blank == 0:
            status = IN_PROGRESS
        else:
            status = PARTIAL
        rows.append(
            _row(
                series_id,
                label,
                "mean_of_3_months",
                value=float(numeric.mean()) if status == COMPLETE else np.nan,
                value_if_partial=float(numeric.mean())
                if status != COMPLETE and len(numeric)
                else np.nan,
                status=status,
                n_observed=len(numeric),
                n_expected=3,
                n_blank_in_source=n_blank,
            )
        )
    return rows


def _daily(series_id: str, df: pd.DataFrame) -> list[dict]:
    holidays = federal_holidays(
        str(df["observation_date"].min().date()), str(df["observation_date"].max().date())
    )
    last_date = df["observation_date"].max()
    df = df.assign(
        month=df["observation_date"].dt.to_period("M"),
        blank=df["value"].isna(),
    )
    blank_class = [
        classify_blank_weekday(d, holidays) if b and d.weekday() < 5 else ""
        for d, b in zip(df["observation_date"], df["blank"], strict=True)
    ]
    df["blank_class"] = blank_class
    monthly = []
    for month, grp in df.groupby("month", sort=True):
        numeric = grp["value"].dropna()
        month_end = month.to_timestamp(how="end").normalize()
        # data stop within the last 4 calendar days of the month still cover its last
        # business day (weekend and holiday gaps are at most 4 days).
        covered = last_date >= month_end - pd.Timedelta(days=4)
        monthly.append(
            {
                "month": month,
                "quarter": f"{month.year}Q{(month.month - 1) // 3 + 1}",
                "mean": float(numeric.mean()) if len(numeric) else np.nan,
                "n_numeric": len(numeric),
                "covered": covered,
                "n_holiday": int((grp["blank_class"] == "federal_holiday").sum()),
                "n_other": int((grp["blank_class"] == "other_non_publication").sum()),
                "n_weekdays": int(len(grp)),
            }
        )
    mdf = pd.DataFrame(monthly)
    rows = []
    for label, grp in mdf.groupby("quarter", sort=True):
        months_present = int(grp["mean"].notna().sum())
        all_covered = bool(grp["covered"].all()) and len(grp) == 3
        if months_present == 3 and all_covered:
            status = COMPLETE
        elif len(grp) < 3 or not bool(grp["covered"].all()):
            status = IN_PROGRESS if _data_ends_in_or_before(last_date, label) else PARTIAL
        else:
            status = PARTIAL
        monthly_means = grp["mean"].dropna()
        rows.append(
            _row(
                series_id,
                label,
                "mean_of_monthly_means_of_daily",
                value=float(monthly_means.mean()) if status == COMPLETE else np.nan,
                value_if_partial=float(monthly_means.mean())
                if status != COMPLETE and len(monthly_means)
                else np.nan,
                status=status,
                n_observed=int(grp["n_numeric"].sum()),
                n_expected=int(grp["n_weekdays"].sum()),
                n_blank_in_source=int(grp["n_holiday"].sum() + grp["n_other"].sum()),
                n_blank_federal_holiday=int(grp["n_holiday"].sum()),
                n_blank_other_non_publication=int(grp["n_other"].sum()),
            )
        )
    return rows


def _data_ends_in_or_before(last_date: pd.Timestamp, label: str) -> bool:
    return last_date.date() <= quarter_end(label)


def wide_values(quarterly: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Strict quarterly values, one column per series, aligned to ``labels``."""
    wide = quarterly.pivot(index="quarter", columns="series_id", values="value")
    return wide.reindex(labels)
