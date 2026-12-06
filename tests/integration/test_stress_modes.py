"""Modes on real artifacts. Skipped until the model is trained and Fed files are ingested."""

from __future__ import annotations

from pathlib import Path

import pytest

from capitallens.stress import api, modes

REPO = Path(__file__).resolve().parents[2]
pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (REPO / "models" / "registry.json").exists(), reason="run capitallens-model train"
    ),
]


def test_baseline_uses_one_quarter_only_and_has_no_capital_impact():
    r = api.run_baseline()
    f = api.get_forecast("reduced")
    assert r["summary"]["horizon_quarters"] == 1 and r["summary"]["impact_end_bps"] == 0
    assert r["start_quarter"] == f["target_quarter"]
    assert r["summary"]["baseline_loss_bn"] == pytest.approx(
        100.0 * f["forecast"] / 4 / 100, rel=1e-9
    )


def test_multi_quarter_baseline_is_labelled_as_an_assumption():
    r = api.run_user_scenario([6.0, 6.0, 6.0])
    assert any("ASSUMPTION" in a and "constant" in a for a in r["assumptions"])


def test_fed_benchmark_uses_published_path_with_explicit_conversion():
    pub = modes.fed_published_card_path()
    assert len(pub["quarterly_loss_rate_pct"]) == 9 and pub[
        "cumulative_loss_rate_pct"
    ] == pytest.approx(17.1, abs=0.05)
    r = api.run_fed_benchmark()
    assert [q["stressed_rate_annualized_pct"] for q in r["quarters"]] == pytest.approx(
        [x * 4 for x in pub["quarterly_loss_rate_pct"]]
    )
    # with fixed exposure the cumulative stressed loss rate reproduces the Fed's cumulative rate
    assert r["summary"]["stressed_cumulative_loss_rate_pct"] == pytest.approx(
        pub["cumulative_loss_rate_pct"], abs=0.05
    )
    ref = r["fed_published_reference"]
    assert (
        "PUBLISHED BY THE FEDERAL RESERVE" in ref["label"]
        and "Not comparable" in ref["comparability"]
    )
    assert ref["cet1_ratio_min_pct"] == 11.2


def test_rejected_scenario_model_is_never_used():
    with pytest.raises(ValueError, match="rejected"):
        api.get_forecast("scenario")
    for r in api.run_example_scenarios().values():
        assert not any("scenario model" in s.lower() for s in r["sources"])


def test_fed_mode_is_labelled_benchmark_inspired_and_not_a_forecast():
    r = api.run_fed_benchmark()
    assert r["label"].startswith("BENCHMARK-INSPIRED ILLUSTRATIVE SENSITIVITY")
    assert "not verified as comparable" in r["label"]
    assert "NOT a forecast" in r["result_type"]
    assert any("NOT verified as comparable" in a for a in r["assumptions"])
    assert any("not a forecast" in lim for lim in r["limitations"])
