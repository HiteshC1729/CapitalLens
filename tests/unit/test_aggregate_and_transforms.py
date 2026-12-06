from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from capitallens.processing import transforms as tf
from capitallens.processing.aggregate import (
    COMPLETE,
    IN_PROGRESS,
    PARTIAL,
    ObservationFrame,
    aggregate_quarterly,
)
from capitallens.processing.calendar import (
    add_quarters,
    classify_blank_weekday,
    dfast_to_label,
    federal_holidays,
    quarter_end,
    quarter_label,
    quarter_range,
    quarter_start,
)


def obs(sid, freq, pairs):
    df = pd.DataFrame(pairs, columns=["observation_date", "value"])
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    return ObservationFrame(sid, freq, df)


def q(frame):
    return aggregate_quarterly(frame).set_index("quarter")


# ----- calendar -----
def test_quarter_labels_and_bounds():
    assert quarter_label(pd.Timestamp("2026-07-01")) == "2026Q3"
    assert quarter_start("2026Q3").isoformat() == "2026-07-01"
    assert quarter_end("2026Q4").isoformat() == "2026-12-31"
    assert quarter_end("2024Q1").isoformat() == "2024-03-31"
    assert quarter_end("2023Q1").isoformat() == "2023-03-31"
    assert add_quarters("2025Q4", 1) == "2026Q1" and add_quarters("2026Q1", -1) == "2025Q4"
    assert quarter_range("2024Q3", "2025Q2") == ["2024Q3", "2024Q4", "2025Q1", "2025Q2"]
    assert dfast_to_label("2026 Q1") == "2026Q1"
    with pytest.raises(ValueError):
        dfast_to_label("2026Q1")
    with pytest.raises(ValueError):
        quarter_start("2026Q5")


def test_blank_weekday_classification():
    hol = federal_holidays("2024-01-01", "2024-12-31")
    assert classify_blank_weekday(pd.Timestamp("2024-07-04"), hol) == "federal_holiday"
    assert classify_blank_weekday(pd.Timestamp("2024-03-29"), hol) == "other_non_publication"


# ----- monthly aggregation -----
def test_monthly_complete_quarter_is_the_mean_of_three_months():
    r = q(obs("U", "monthly", [("2024-01-01", 3.0), ("2024-02-01", 4.0), ("2024-03-01", 8.0)]))
    assert r.loc["2024Q1", "value"] == pytest.approx(5.0)
    assert r.loc["2024Q1", "status"] == COMPLETE and r.loc["2024Q1", "n_observed"] == 3


def test_monthly_blank_month_is_not_averaged_over_the_rest():
    pairs = [
        ("2025-07-01", 4.0), ("2025-08-01", 4.0), ("2025-09-01", 4.0),
        ("2025-10-01", np.nan), ("2025-11-01", 4.4), ("2025-12-01", 4.5),
        ("2026-01-01", 4.3),
    ]  # fmt: skip
    r = q(obs("U", "monthly", pairs))
    assert math.isnan(r.loc["2025Q4", "value"])  # strict: not filled
    assert r.loc["2025Q4", "status"] == PARTIAL
    assert r.loc["2025Q4", "n_blank_in_source"] == 1 and r.loc["2025Q4", "n_observed"] == 2
    assert r.loc["2025Q4", "value_if_partial"] == pytest.approx(4.45)  # diagnostic only
    assert r.loc["2025Q3", "status"] == COMPLETE


def test_monthly_quarter_still_in_progress_when_data_end_inside_it():
    r = q(obs("U", "monthly", [("2026-10-01", 4.0), ("2026-11-01", 4.1)]))
    assert r.loc["2026Q4", "status"] == IN_PROGRESS
    assert math.isnan(r.loc["2026Q4", "value"])


def test_monthly_absent_row_inside_data_is_partial_not_in_progress():
    r = q(obs("U", "monthly", [("2024-01-01", 1.0), ("2024-03-01", 3.0), ("2024-04-01", 2.0)]))
    assert r.loc["2024Q1", "status"] == PARTIAL and r.loc["2024Q1", "n_observed"] == 2


def test_quarterly_series_passes_through_and_blank_is_partial():
    r = q(obs("G", "quarterly", [("2024-01-01", 10.0), ("2024-04-01", np.nan)]))
    assert r.loc["2024Q1", "value"] == 10.0 and r.loc["2024Q1", "status"] == COMPLETE
    assert math.isnan(r.loc["2024Q2", "value"]) and r.loc["2024Q2", "status"] == PARTIAL


# ----- daily aggregation -----
def _daily(rows, last="2024-06-28"):
    df = pd.DataFrame(rows, columns=["observation_date", "value"])
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    del last
    return ObservationFrame("P", "daily", df)


def test_daily_uses_mean_of_monthly_means_not_mean_of_days():
    # Q2 2024: April has 2 numeric days (value 1), May 4 days (value 7), June 1 day (value 4)
    rows = (
        [("2024-04-01", 1.0), ("2024-04-02", 1.0), ("2024-04-30", 1.0)]
        + [("2024-05-01", 7.0), ("2024-05-02", 7.0), ("2024-05-03", 7.0), ("2024-05-31", 7.0)]
        + [("2024-06-28", 4.0)]
    )
    r = q(_daily(rows))
    # mean of monthly means = (1 + 7 + 4) / 3 = 4.0 ; plain mean of days would be 4.0*... differ
    plain = np.mean([v for _, v in rows])
    assert r.loc["2024Q2", "value"] == pytest.approx(4.0)
    assert plain != pytest.approx(4.0)
    assert r.loc["2024Q2", "status"] == COMPLETE


def test_daily_holiday_blanks_are_classified_and_do_not_break_completeness():
    rows = [
        ("2024-05-27", np.nan),  # Memorial Day (federal holiday)
        ("2024-05-28", 8.5),
        ("2024-04-01", 8.5),
        ("2024-03-29", np.nan),  # Good Friday (not federal)
        ("2024-06-28", 8.5),
    ]
    r = q(_daily(rows))
    assert r.loc["2024Q2", "n_blank_federal_holiday"] == 1
    assert r.loc["2024Q2", "status"] == COMPLETE and r.loc["2024Q2", "value"] == pytest.approx(8.5)
    assert r.loc["2024Q1", "n_blank_other_non_publication"] == 1


def test_daily_quarter_beyond_data_end_is_in_progress_not_missing():
    rows = [("2026-10-01", 7.0), ("2026-11-02", 7.0), ("2026-12-03", 7.0)]
    r = q(_daily(rows))
    assert r.loc["2026Q4", "status"] == IN_PROGRESS and math.isnan(r.loc["2026Q4", "value"])


def test_daily_month_with_no_numeric_day_makes_quarter_partial():
    rows = [
        ("2024-04-01", 5.0),
        ("2024-05-01", np.nan),
        ("2024-05-31", np.nan),
        ("2024-06-28", 5.0),
    ]
    r = q(_daily(rows))
    assert r.loc["2024Q2", "status"] == PARTIAL and math.isnan(r.loc["2024Q2", "value"])


def test_duplicate_dates_rejected():
    df = pd.DataFrame({"observation_date": pd.to_datetime(["2024-01-01"] * 2), "value": [1.0, 2.0]})
    with pytest.raises(ValueError, match="duplicate"):
        ObservationFrame("X", "monthly", df)


# ----- transforms -----
def series(vals, start="2024Q1"):
    idx = quarter_range(start, add_quarters(start, len(vals) - 1))
    return pd.Series(vals, index=idx, dtype="float64")


def test_annualized_growth_known_value_and_compounding():
    g = tf.annualized_growth_pct(series([100.0, 101.0, 102.01]))
    assert math.isnan(g.iloc[0])
    assert g.iloc[1] == pytest.approx(100 * (1.01**4 - 1))  # 4.0604..., not 4.0
    assert g.iloc[1] != pytest.approx(4.0)
    assert g.iloc[2] == pytest.approx(g.iloc[1])


def test_annualized_growth_negative_and_missing_propagate():
    g = tf.annualized_growth_pct(series([100.0, 99.0, np.nan, 101.0, 102.0]))
    assert g.iloc[1] == pytest.approx(100 * (0.99**4 - 1)) and g.iloc[1] < 0
    assert math.isnan(g.iloc[2]) and math.isnan(g.iloc[3])  # neighbours of a gap are missing
    assert g.iloc[4] == pytest.approx(100 * ((102 / 101) ** 4 - 1))


def test_growth_matches_published_real_gdp_example():
    # BEA 2020Q2: 19,034.8 -> 17,302.5 ... annualized about -29%: formula sanity on big drops
    g = tf.annualized_growth_pct(series([19000.0, 17300.0]))
    assert g.iloc[1] == pytest.approx(100 * ((17300 / 19000) ** 4 - 1))
    assert -33 < g.iloc[1] < -30


def test_change_lag_and_trailing_mean():
    s = series([1.0, 2.0, 4.0, 7.0, 11.0])
    assert tf.change(s).tolist()[1:] == [1.0, 2.0, 3.0, 4.0]
    assert tf.lag(s, 2).iloc[3] == 2.0
    m = tf.trailing_mean(s, 3)
    assert (
        math.isnan(m.iloc[1])
        and m.iloc[2] == pytest.approx(7 / 3)
        and m.iloc[4] == pytest.approx(22 / 3)
    )


def test_trailing_mean_needs_full_window():
    s = series([1.0, np.nan, 3.0, 4.0, 5.0])
    m = tf.trailing_mean(s, 3)
    assert math.isnan(m.iloc[2]) and math.isnan(m.iloc[3]) and m.iloc[4] == pytest.approx(4.0)


def test_negative_lag_and_gapped_index_rejected():
    with pytest.raises(ValueError, match="future"):
        tf.lag(series([1.0, 2.0]), -1)
    gapped = pd.Series([1.0, 2.0], index=["2024Q1", "2024Q3"])
    with pytest.raises(ValueError, match="gap"):
        tf.annualized_growth_pct(gapped)
    with pytest.raises(ValueError, match="sorted"):
        tf.change(pd.Series([1.0, 2.0], index=["2024Q2", "2024Q1"]))
