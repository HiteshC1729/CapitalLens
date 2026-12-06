from __future__ import annotations

import pandas as pd
import pytest

from capitallens.features.definitions import SCENARIO_CORE
from capitallens.processing import datasets, dfast
from tests.synthetic import SENTINEL_COLUMNS, dfast_csv
from tests.unit.test_features_and_leakage import synthetic_panel

ACTUAL = dfast_csv("Actual", "2022Q1", "2025Q4", seed=1)
BASELINE = dfast_csv("Supervisory Baseline", "2026Q1", "2029Q1", seed=2)
ADVERSE = dfast_csv("Supervisory Severely Adverse", "2026Q1", "2029Q1", seed=3)
RESTRICTED_RAW = {
    "BBB corporate yield", "Mortgage rate", "Dow Jones Total Stock Market Index (Level)",
    "Market Volatility Index (Level)", "House Price Index (Level)",
    "Commercial Real Estate Price Index (Level)",
}  # fmt: skip


def table() -> pd.DataFrame:
    parts = [
        dfast.normalize_scenario_csv(ACTUAL, "actual", "Actual"),
        dfast.normalize_scenario_csv(BASELINE, "baseline", "Supervisory Baseline"),
        dfast.normalize_scenario_csv(ADVERSE, "severely_adverse", "Supervisory Severely Adverse"),
    ]
    return pd.concat(parts, ignore_index=True)


# ----- permitted-variable policy -----
def test_restricted_columns_are_dropped_and_never_reach_the_output():
    df = dfast.normalize_scenario_csv(BASELINE, "baseline", "Supervisory Baseline")
    assert set(df.columns).isdisjoint(dfast.RESTRICTED_VARIABLES)
    assert set(dfast.SCENARIO_VARIABLES) <= set(df.columns)
    text = df.to_csv()
    assert not any(s in text for s in SENTINEL_COLUMNS.values())  # sentinel values: none leaked


def test_policy_matches_the_fed_stated_sources():
    d = dfast.VARIABLE_DICTIONARY.set_index("original_name")
    assert set(d.index[~d["permitted"]]) == RESTRICTED_RAW
    kept = d[d["permitted"]]
    assert len(kept) == 10 and set(kept["standard_name"]) == set(dfast.SCENARIO_VARIABLES)
    # every excluded variable has a stated source; every kept one names BEA, BLS or the Board
    for name in RESTRICTED_RAW:
        assert d.loc[name, "fed_stated_source"]
    for src in kept["fed_stated_source"]:
        assert any(
            k in src for k in ("Bureau of", "Federal Reserve", "FRB/U.S.", "Federal Reserve staff")
        )
    third_party = ("ICE Data", "Bloomberg", "Freddie", "Federal Home Loan", "Chicago Board")
    assert not any(any(k in s for k in third_party) for s in kept["fed_stated_source"])


def test_the_five_modelling_variables_are_all_permitted():
    needed = {
        "unemployment_rate",
        "real_gdp_growth",
        "real_dpi_growth",
        "cpi_inflation",
        "prime_rate",
    }
    assert needed <= set(dfast.SCENARIO_VARIABLES)


def test_schema_check_still_requires_the_restricted_columns_to_exist():
    """A silent upstream rename must fail loudly, even for columns we then drop."""
    missing = ACTUAL.replace(b"Mortgage rate", b"Mortgage rate (new)")
    with pytest.raises(ValueError, match="schema differs"):
        dfast.normalize_scenario_csv(missing, "actual", "Actual")


# ----- normalization -----
def test_normalization_renames_columns_and_quarters_without_changing_kept_values():
    df = dfast.normalize_scenario_csv(BASELINE, "baseline", "Supervisory Baseline")
    assert df["quarter"].iloc[0] == "2026Q1" and df["quarter"].iloc[-1] == "2029Q1"
    raw = pd.read_csv(pd.io.common.BytesIO(BASELINE))
    assert raw["Unemployment rate"].tolist() == df["unemployment_rate"].tolist()
    assert (df.dtypes[dfast.SCENARIO_VARIABLES] == "float64").all()


def test_original_definitions_preserved_in_dictionary():
    d = dfast.VARIABLE_DICTIONARY.set_index("original_name")
    assert "H.15" in d.loc["Prime rate", "fed_stated_source"]
    assert "annualized" in d.loc["Real GDP growth", "unit"]
    assert d.loc["Unemployment rate", "our_counterpart"] == "unemployment_rate"
    assert len(d) == 16 and d["standard_name"].is_unique


def test_wrong_scenario_name_rejected():
    with pytest.raises(ValueError, match="unexpected scenario"):
        dfast.normalize_scenario_csv(BASELINE, "baseline", "Supervisory Severely Adverse")


def test_scenarios_must_continue_history_by_exactly_one_quarter():
    t = table()
    dfast.check_scenario_structure(t)
    gap = t[~((t["scenario_id"] == "baseline") & (t["quarter"] == "2026Q1"))]
    with pytest.raises(ValueError, match="starts at"):
        dfast.check_scenario_structure(gap)
    hole = t[~((t["scenario_id"] == "severely_adverse") & (t["quarter"] == "2027Q2"))]
    with pytest.raises(ValueError, match="gap"):
        dfast.check_scenario_structure(hole)


def test_compatibility_report_measures_differences_against_rounding():
    t = table()
    actual = t[t["scenario_id"] == "actual"]
    cols = [
        "unemployment_rate",
        "real_gdp_growth",
        "real_dpi_growth",
        "cpi_inflation",
        "prime_rate",
    ]
    panel = actual.set_index("quarter")[cols].copy()
    exact = dfast.compatibility_report(actual, panel)
    assert (exact["max_abs_diff"] == 0).all() and (exact["share_within_rounding"] == 1).all()
    shifted = panel.copy()
    shifted["prime_rate"] += 0.3
    r = dfast.compatibility_report(actual, shifted, variables=["prime_rate"]).set_index("variable")
    assert list(r.index) == ["prime_rate"]
    assert r.loc["prime_rate", "share_within_rounding"] == 0
    assert r.loc["prime_rate", "mean_abs_diff"] == pytest.approx(0.3)


# ----- scenario features -----
def test_scenario_features_cover_only_core_features_and_both_scenarios():
    f = datasets.build_scenario_features(table())
    assert set(f["scenario_id"]) == {"baseline", "severely_adverse"}
    assert [c for c in f.columns if c in SCENARIO_CORE] == SCENARIO_CORE
    assert not {"nco_rate", "nco_change_1q", "nco_mean_4q", "dq_rate", "dq_change_1q"} & set(
        f.columns
    )
    assert (f["target_quarter"] > f["origin_quarter"]).all()
    assert f.groupby("scenario_id")["target_quarter"].max().eq("2029Q1").all()


def test_scenario_features_equal_manual_computation():
    t = table()
    f = datasets.build_scenario_features(t)
    sa = t[t["scenario_id"].isin(["actual", "severely_adverse"])].set_index("quarter")
    row = f[(f["scenario_id"] == "severely_adverse") & (f["origin_quarter"] == "2026Q2")].iloc[0]
    ur = sa["unemployment_rate"]
    assert row.unemployment_rate == ur["2026Q2"]
    assert row.unemployment_change_1q == pytest.approx(ur["2026Q2"] - ur["2026Q1"])
    g = sa["real_gdp_growth"]
    assert row.real_gdp_growth_mean_4q == pytest.approx(
        g[["2025Q3", "2025Q4", "2026Q1", "2026Q2"]].mean()
    )
    assert row.prime_change_1q == pytest.approx(
        sa["prime_rate"]["2026Q2"] - sa["prime_rate"]["2026Q1"]
    )


def test_scenario_origin_actual_flag_and_shared_history():
    f = datasets.build_scenario_features(table())
    first = f[f["origin_quarter"] == "2025Q4"]
    assert first["origin_is_actual_history"].all() and len(first) == 2
    a, b = first.iloc[0][SCENARIO_CORE], first.iloc[1][SCENARIO_CORE]
    pd.testing.assert_series_equal(a.astype(float), b.astype(float), check_names=False)


# ----- the three dataset kinds are kept apart -----
def test_retrospective_dataset_is_labeled_and_aligned():
    panel = synthetic_panel(60, start="1990Q1")
    df = datasets.build_retrospective(panel, "2004Q4")
    assert df["dataset"].eq(datasets.RETRO_LABEL).all()
    assert df["bias_warning"].str.contains("hindsight|optimistic").all()
    assert df["origin_quarter"].iloc[0] == "1991Q1"
    last = df.iloc[-1]
    assert last.origin_quarter == "2004Q4" and last.target_quarter == "2005Q1"
    assert df["target_latest"].iloc[0] == panel.loc["1991Q2", "cc_nco_rate"]
    assert df["has_label"].eq(df["target_latest"].notna()).all()


def test_estimated_availability_has_same_features_plus_clearly_estimated_dates():
    panel = synthetic_panel(60, start="1990Q1")
    retro = datasets.build_retrospective(panel, "2004Q4")
    est = datasets.build_estimated_availability(retro)
    assert est["dataset"].eq("estimated_availability").all()
    from capitallens.features.definitions import FEATURE_NAMES

    pd.testing.assert_frame_equal(est[FEATURE_NAMES], retro[FEATURE_NAMES])  # identical features
    assert est["timing_note"].str.contains("ESTIMATED").all()
    assert est["timing_note"].str.contains("revision bias is NOT removed").all()
    r = est[est["origin_quarter"] == "2000Q1"].iloc[0]
    assert r.origin_date_estimated == pd.Timestamp("2000-03-31") + pd.Timedelta(days=60)
    assert r.label_available_date_estimated == pd.Timestamp("2000-06-30") + pd.Timedelta(days=60)
    assert "point_in_time" not in est.columns.tolist()
