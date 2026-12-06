"""Leakage and alignment checks. Each raises ``ValidationError`` listing every violation.

These run inside the pipeline (a build fails if any check fails) and are also exercised
by negative tests that inject future information on purpose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from capitallens.features.definitions import FeatureSpec, build_features
from capitallens.processing.calendar import add_quarters, quarter_end


class ValidationError(AssertionError):
    """A dataset violates a methodological rule."""


def _raise(problems: list[str]) -> None:
    if problems:
        shown = "\n  - ".join(problems[:15])
        more = f"\n  ... and {len(problems) - 15} more" if len(problems) > 15 else ""
        raise ValidationError(f"{len(problems)} violation(s):\n  - {shown}{more}")


def _same(a: pd.Series, b: pd.Series, tol: float = 1e-9) -> pd.Series:
    both_nan = a.isna() & b.isna()
    close = (a - b).abs() <= tol
    return both_nan | close.fillna(False)


# ----- feature causality -----
def check_feature_causality(
    panel: pd.DataFrame,
    specs: list[FeatureSpec] | None = None,
    quarters: list[str] | None = None,
) -> None:
    """Features at quarter q must not change if every later quarter is deleted.

    Any feature that peeks forward (``shift(-1)``, a centred window, a full-sample
    mean or standardization) fails this test.
    """
    full = build_features(panel, specs)
    quarters = quarters or list(panel.index)[8:]
    problems = []
    for q in quarters:
        truncated = build_features(panel.loc[:q], specs)
        ok = _same(truncated.loc[q], full.loc[q])
        for name in ok.index[~ok]:
            problems.append(
                f"{name} at {q} changes when later quarters are removed "
                f"({full.loc[q, name]!r} vs {truncated.loc[q, name]!r})"
            )
    _raise(problems)


# ----- label alignment -----
def check_target_alignment(
    df: pd.DataFrame, series_by_quarter: pd.Series, value_column: str, label: str
) -> None:
    """``target_quarter`` is exactly origin + 1 and ``value_column`` matches the source."""
    problems = []
    for r in df.itertuples():
        if r.target_quarter != add_quarters(r.origin_quarter, 1):
            problems.append(f"{r.origin_quarter}: target_quarter {r.target_quarter} != origin+1")
        expected = series_by_quarter.get(r.target_quarter, np.nan)
        got = getattr(r, value_column)
        if not (pd.isna(expected) and pd.isna(got)) and not np.isclose(expected, got, atol=1e-9):
            problems.append(
                f"{r.origin_quarter}: {label} {got} != source {expected} at {r.target_quarter}"
            )
    _raise(problems)


# ----- point-in-time rules -----
def check_point_in_time(df: pd.DataFrame, availability: pd.DataFrame) -> None:
    """Strict real-time rules. Violations mean information from the future was used."""
    problems: list[str] = []
    if not df["origin_date"].is_monotonic_increasing:
        problems.append("origin dates are not increasing with origin quarter")
    for r in df.itertuples():
        origin_end = pd.Timestamp(quarter_end(r.origin_quarter))
        if r.origin_date <= origin_end:
            problems.append(
                f"{r.origin_quarter}: origin date {r.origin_date.date()} is not after quarter end"
            )
        if pd.notna(r.max_vintage_date_used) and r.max_vintage_date_used > r.origin_date:
            problems.append(
                f"{r.origin_quarter}: uses vintage {r.max_vintage_date_used.date()} "
                f"newer than origin {r.origin_date.date()}"
            )
        if r.has_label:
            if r.label_available_date <= r.origin_date:
                problems.append(
                    f"{r.origin_quarter}: label published {r.label_available_date.date()} "
                    f"is not after origin {r.origin_date.date()}"
                )
            if r.target_quarter != add_quarters(r.origin_quarter, 1):
                problems.append(f"{r.origin_quarter}: target is not the next quarter")
    late = availability[availability["latest_vintage_used"] > availability["origin_date"]]
    for r in late.itertuples():
        problems.append(
            f"{r.origin_quarter}/{r.series_id}: vintage {r.latest_vintage_used.date()} "
            f"newer than origin {r.origin_date.date()}"
        )
    _raise(problems)


def check_training_label_availability(
    df: pd.DataFrame, train_origin: str, last_train_row: str
) -> None:
    """At ``train_origin`` a row may be trained on only if its label was already published."""
    origin_date = df.loc[df["origin_quarter"] == train_origin, "origin_date"].iloc[0]
    row = df.loc[df["origin_quarter"] == last_train_row].iloc[0]
    if not row["has_label"] or row["label_available_date"] > origin_date:
        raise ValidationError(
            f"row {last_train_row} has no label published by {origin_date.date()} "
            f"(label date {row['label_available_date']})"
        )


def usable_training_rows(
    df: pd.DataFrame,
    origin_quarter: str,
    origin_col: str = "origin_date",
    label_col: str = "label_available_date",
) -> pd.DataFrame:
    """Rows whose label was available on or before the origin date of ``origin_quarter``.

    Works for the point-in-time table (real dates) and the estimated-availability table
    (``origin_date_estimated`` / ``label_available_date_estimated``).
    """
    origin_date = df.loc[df["origin_quarter"] == origin_quarter, origin_col].iloc[0]
    known = df["has_label"] & (df[label_col] <= origin_date)
    return df[known & (df["origin_quarter"] < origin_quarter)]


# ----- estimated availability -----
def check_estimated_timing(df: pd.DataFrame) -> None:
    """Estimated dates must be ordered and a label must never precede its row's origin."""
    problems: list[str] = []
    if not df["origin_date_estimated"].is_monotonic_increasing:
        problems.append("estimated origin dates are not increasing")
    by_q = dict(zip(df["origin_quarter"], df["origin_date_estimated"], strict=True))
    for r in df.itertuples():
        if r.label_available_date_estimated <= r.origin_date_estimated:
            problems.append(f"{r.origin_quarter}: label date not after origin date")
        nxt = by_q.get(r.target_quarter)
        if nxt is not None and nxt != r.label_available_date_estimated:
            problems.append(f"{r.origin_quarter}: label date differs from next origin date")
        origin_end = pd.Timestamp(quarter_end(r.origin_quarter))
        if r.origin_date_estimated <= origin_end:
            problems.append(f"{r.origin_quarter}: estimated origin not after quarter end")
    _raise(problems)


# ----- scenario compatibility -----
def check_scenario_features(
    scenario_features: pd.DataFrame, allowed_columns: list[str], forbidden: list[str]
) -> None:
    problems = []
    cols = set(scenario_features.columns)
    for name in forbidden:
        if name in cols:
            problems.append(
                f"scenario feature table contains {name}, which a scenario cannot supply"
            )
    for name in allowed_columns:
        if name not in cols:
            problems.append(f"scenario feature table lacks {name}")
    _raise(problems)
