from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from capitallens.features.definitions import (
    FEATURE_NAMES,
    FEATURES,
    SCENARIO_CORE,
    SCENARIO_RECURSIVE,
    SCENARIO_UNAVAILABLE,
    FeatureSpec,
    build_features,
)
from capitallens.processing import transforms as tf
from capitallens.processing import validation as val
from capitallens.processing.calendar import add_quarters, quarter_range


def synthetic_panel(n: int = 40, start: str = "2010Q1", seed: int = 0) -> pd.DataFrame:
    """Panel with the columns the production build uses (growth rates given directly)."""
    rng = np.random.default_rng(seed)
    idx = quarter_range(start, add_quarters(start, n - 1))
    panel = pd.DataFrame(
        {
            "cc_nco_rate": 4 + rng.normal(0, 0.3, n).cumsum() * 0.1,
            "cc_delinquency_rate": 2.5 + rng.normal(0, 0.2, n).cumsum() * 0.1,
            "unemployment_rate": 5 + rng.normal(0, 0.2, n).cumsum() * 0.1,
            "real_gdp_growth": rng.normal(2.0, 1.5, n),
            "real_dpi_growth": rng.normal(2.0, 1.5, n),
            "cpi_inflation": rng.normal(2.5, 0.8, n),
            "prime_rate": 3.25 + rng.normal(0, 0.1, n).cumsum() * 0.05,
        },
        index=idx,
    )
    panel.index.name = "quarter"
    return panel


# ----- catalogue invariants -----
def test_catalogue_is_small_unique_and_consistent():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 13
    assert len(FEATURES) <= 15  # small by design for ~100-140 quarterly rows
    assert set(SCENARIO_CORE).isdisjoint(SCENARIO_RECURSIVE + SCENARIO_UNAVAILABLE)
    assert set(SCENARIO_CORE) | set(SCENARIO_RECURSIVE) | set(SCENARIO_UNAVAILABLE) == set(
        FEATURE_NAMES
    )
    assert all(f.rationale and f.formula and f.unit for f in FEATURES)


def test_scenario_core_uses_only_variables_a_scenario_supplies():
    from capitallens.processing.dfast import SCENARIO_VARIABLES

    supplied = {
        "unemployment_rate",
        "real_gdp_growth",
        "real_dpi_growth",
        "cpi_inflation",
        "prime_rate",
    }
    assert supplied <= set(SCENARIO_VARIABLES)
    for f in FEATURES:
        if f.name in SCENARIO_CORE:
            built_from = set(f.needs)
            assert built_from <= supplied, f"{f.name} needs {built_from - supplied}"
    assert {"nco_rate", "nco_change_1q", "nco_mean_4q"} == set(SCENARIO_RECURSIVE)
    assert {"dq_rate", "dq_change_1q"} == set(SCENARIO_UNAVAILABLE)


@pytest.mark.parametrize("spec", FEATURES, ids=lambda s: s.name)
def test_each_feature_is_available_exactly_when_its_declared_history_exists(spec):
    panel = synthetic_panel(12)
    need = max(spec.needs.values())
    values = build_features(panel, [spec])[spec.name]
    assert values.iloc[: need - 1].isna().all()
    assert values.iloc[need - 1 :].notna().all()


def test_feature_values_match_hand_computation():
    panel = synthetic_panel(10)
    f = build_features(panel)
    q = panel.index[7]
    assert f.loc[q, "nco_rate"] == panel.loc[q, "cc_nco_rate"]
    assert f.loc[q, "nco_change_1q"] == pytest.approx(
        panel["cc_nco_rate"].iloc[7] - panel["cc_nco_rate"].iloc[6]
    )
    assert f.loc[q, "nco_mean_4q"] == pytest.approx(panel["cc_nco_rate"].iloc[4:8].mean())
    assert f.loc[q, "real_gdp_growth"] == panel.loc[q, "real_gdp_growth"]
    assert f.loc[q, "real_gdp_growth_mean_4q"] == pytest.approx(
        panel["real_gdp_growth"].iloc[4:8].mean()
    )


# ----- causality / look-ahead -----
def test_real_features_are_causal():
    val.check_feature_causality(synthetic_panel(50))


def test_changing_future_data_never_changes_past_features():
    panel = synthetic_panel(30)
    base = build_features(panel)
    tampered = panel.copy()
    tampered.iloc[20:] = tampered.iloc[20:] * 3.0  # wild future values
    after = build_features(tampered)
    pd.testing.assert_frame_equal(base.iloc[:20], after.iloc[:20])


def lookahead_spec(name: str, builder) -> FeatureSpec:
    return FeatureSpec(name, "bad", "bad", "x", builder, {"cc_nco_rate": 1}, ("CORCCACBS",))


def test_negative_lead_feature_is_rejected():
    bad = lookahead_spec("peeks_next_quarter", lambda p: p["cc_nco_rate"].shift(-1))
    with pytest.raises(val.ValidationError, match="peeks_next_quarter"):
        val.check_feature_causality(synthetic_panel(30), [bad])


def test_centered_window_feature_is_rejected():
    bad = lookahead_spec(
        "centered_mean", lambda p: p["cc_nco_rate"].rolling(3, center=True, min_periods=3).mean()
    )
    with pytest.raises(val.ValidationError, match="centered_mean"):
        val.check_feature_causality(synthetic_panel(30), [bad])


def test_full_sample_standardization_is_rejected():
    bad = lookahead_spec(
        "zscore_full_sample",
        lambda p: (p["cc_nco_rate"] - p["cc_nco_rate"].mean()) / p["cc_nco_rate"].std(),
    )
    with pytest.raises(val.ValidationError, match="zscore_full_sample"):
        val.check_feature_causality(synthetic_panel(30), [bad])


def test_expanding_standardization_is_accepted():
    ok = lookahead_spec(
        "zscore_expanding",
        lambda p: (
            (p["cc_nco_rate"] - p["cc_nco_rate"].expanding().mean())
            / p["cc_nco_rate"].expanding().std()
        ),
    )
    val.check_feature_causality(synthetic_panel(30), [ok])


def test_trailing_helpers_refuse_gapped_indexes():
    s = pd.Series([1.0, 2.0, 3.0], index=["2020Q1", "2020Q2", "2020Q4"])
    with pytest.raises(ValueError):
        tf.trailing_mean(s, 2)


# ----- alignment of target and features -----
def _frame(origin: list[str], targets: list[str], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"origin_quarter": origin, "target_quarter": targets, "target_latest": values}
    )


def test_target_alignment_accepts_next_quarter_value():
    src = pd.Series({"2020Q2": 4.0, "2020Q3": 5.0})
    df = _frame(["2020Q1", "2020Q2"], ["2020Q2", "2020Q3"], [4.0, 5.0])
    val.check_target_alignment(df, src, "target_latest", "target")


def test_target_alignment_rejects_same_quarter_or_shifted_target():
    src = pd.Series({"2020Q1": 3.0, "2020Q2": 4.0, "2020Q3": 5.0})
    same_quarter = _frame(["2020Q1"], ["2020Q1"], [3.0])
    with pytest.raises(val.ValidationError, match="origin\\+1"):
        val.check_target_alignment(same_quarter, src, "target_latest", "target")
    wrong_value = _frame(["2020Q1"], ["2020Q2"], [5.0])
    with pytest.raises(val.ValidationError, match="source"):
        val.check_target_alignment(wrong_value, src, "target_latest", "target")


# ----- scenario compatibility -----
def test_scenario_table_must_not_contain_recursive_or_unavailable_features():
    cols = {c: [1.0] for c in SCENARIO_CORE}
    val.check_scenario_features(pd.DataFrame(cols), SCENARIO_CORE, SCENARIO_UNAVAILABLE)
    leaky = pd.DataFrame({**cols, "dq_rate": [2.0]})
    with pytest.raises(val.ValidationError, match="dq_rate"):
        val.check_scenario_features(leaky, SCENARIO_CORE, SCENARIO_UNAVAILABLE)
    missing = pd.DataFrame({c: [1.0] for c in SCENARIO_CORE[1:]})
    with pytest.raises(val.ValidationError, match="lacks"):
        val.check_scenario_features(missing, SCENARIO_CORE, SCENARIO_UNAVAILABLE)
