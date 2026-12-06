"""Hand-calculated checks of the capital sensitivity engine."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from capitallens.stress import engine as eng

BANK = eng.BankInputs(
    name="Test", hypothetical=True, card_exposure_bn=100.0, cet1_bn=60.0, rwa_bn=500.0
)


def path(rates, kind="user_assumption", assumption="test"):
    return eng.LossPath(annualized_rates_pct=rates, kind=kind, source="test", assumption=assumption)


def test_rate_conversions_and_quarterly_loss():
    assert eng.quarterly_rate(4.0) == 1.0 and eng.annualized_rate(1.8) == pytest.approx(7.2)
    # $100bn at 4% annualized loses $1bn in one quarter, not $4bn
    assert eng.quarterly_loss(100.0, 4.0) == pytest.approx(1.0)
    assert eng.cet1_ratio(60.0, 500.0) == pytest.approx(12.0)


def test_hand_calculated_two_quarter_scenario():
    """Baseline 4%, stress 8% then 12% annualized, $100bn, CET1 60, RWA 500.

    Q1: baseline 1.0, stressed 2.0, incremental 1.0 -> CET1 59.0 -> 11.80%
    Q2: baseline 1.0, stressed 3.0, incremental 2.0 -> CET1 57.0 -> 11.40%
    Impact = (11.40 - 12.00) x 100 = -60 bps. Cumulative stressed loss rate = 2 + 3 = 5%.
    """
    r = eng.run(BANK, path([4.0, 4.0]), path([8.0, 12.0]), "2026Q4", "t", ["test"])
    q1, q2 = r.quarters
    assert (q1.baseline_loss_bn, q1.stressed_loss_bn, q1.incremental_loss_bn) == pytest.approx(
        (1.0, 2.0, 1.0)
    )
    assert q1.cet1_bn == pytest.approx(59.0) and q1.cet1_ratio_pct == pytest.approx(11.8)
    assert q2.cet1_bn == pytest.approx(57.0) and q2.cet1_ratio_pct == pytest.approx(11.4)
    assert q2.quarter == "2027Q1"
    s = r.summary
    assert s["baseline_loss_bn"] == pytest.approx(2.0) and s["stressed_loss_bn"] == pytest.approx(
        5.0
    )
    assert s["incremental_loss_bn"] == pytest.approx(3.0)
    assert s["impact_end_bps"] == pytest.approx(-60.0) and s["impact_max_bps"] == pytest.approx(
        -60.0
    )
    assert s["stressed_cumulative_loss_rate_pct"] == pytest.approx(5.0)


def test_baseline_losses_are_not_double_counted():
    """Stressed == baseline: large expected losses, but zero capital impact."""
    r = eng.run(BANK, path([10.0] * 4), path([10.0] * 4), "2026Q1", "t", ["test"])
    assert r.summary["baseline_loss_bn"] == pytest.approx(10.0)
    assert r.summary["incremental_loss_bn"] == 0 and r.summary["impact_end_bps"] == 0


def test_below_baseline_path_adds_capital_back_and_pass_through_scales():
    better = eng.run(BANK, path([4.0]), path([2.0]), "2026Q1", "t", ["t"])
    assert better.summary["impact_end_bps"] == pytest.approx(+10.0)  # 0.5bn / 500 = 0.10pp
    taxed = BANK.model_copy(update={"capital_pass_through": 0.79})
    r = eng.run(taxed, path([4.0]), path([8.0]), "2026Q1", "t", ["t"])
    assert r.summary["cet1_end_bn"] == pytest.approx(60.0 - 1.0 * 0.79)


def test_min_ratio_can_occur_before_horizon_end():
    r = eng.run(BANK, path([4.0] * 3), path([12.0, 4.0, 0.0]), "2026Q1", "t", ["t"])
    assert r.summary["impact_max_bps"] < r.summary["impact_end_bps"]


def test_input_validation():
    with pytest.raises(ValidationError):
        eng.BankInputs(name="Real", hypothetical=False, card_exposure_bn=1, cet1_bn=1, rwa_bn=10)
    with pytest.raises(ValidationError):
        eng.BankInputs(name="x", hypothetical=True, card_exposure_bn=-1, cet1_bn=1, rwa_bn=10)
    with pytest.raises(ValidationError):
        eng.BankInputs(name="x", hypothetical=True, card_exposure_bn=1, cet1_bn=20, rwa_bn=10)
    with pytest.raises(ValidationError):
        path([150.0])
    with pytest.raises(ValidationError):
        path([])
    with pytest.raises(
        ValidationError
    ):  # a one-quarter forecast stretched over 4 quarters must say so
        eng.LossPath(
            annualized_rates_pct=[3.6] * 4, kind="model_forecast", source="m", assumption=None
        )
    with pytest.raises(ValueError, match="same horizon"):
        eng.run(BANK, path([4.0]), path([4.0, 5.0]), "2026Q1", "t", ["t"])


def test_results_carry_labels_assumptions_units_and_limitations():
    r = eng.run(
        BANK,
        path([4.0], assumption="base assumption"),
        path([6.0], assumption="stress assumption"),
        "2026Q1",
        "t",
        ["src"],
    )
    assert "NOT A REGULATORY STRESS TEST" in r.label
    assert "base assumption" in r.assumptions and "stress assumption" in r.assumptions
    assert any("double" in a or "Only incremental" in a for a in r.assumptions)
    assert r.units["money"] == "USD billions" and r.sources == ["src"]
    assert any("not a regulatory stress test" in lim.lower() for lim in r.limitations)
    assert r.model_dump()["summary"]["horizon_quarters"] == 1.0  # JSON-serializable dict
