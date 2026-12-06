"""Typed, JSON-serializable entry points for the future agent and dashboard.

Every function returns a dict with inputs, assumptions, outputs, units, sources and limitations.
No function here makes network calls or reads restricted data.
"""

from __future__ import annotations

from dataclasses import asdict

from capitallens.models import train
from capitallens.stress import engine as eng
from capitallens.stress import modes


def get_forecast(config: str = "reduced") -> dict:
    """Next-quarter charge-off forecast from the selected validated model."""
    reg = train.load_registry()["configs"][config]
    if reg["status"] != "usable":
        raise ValueError(f"config {config!r} is {reg['status']}; no forecast is provided")
    return {**asdict(train.forecast(config)), "selected_estimator": reg["selected_estimator"],
            "backtest_metrics": reg["common_window_metrics"]}  # fmt: skip


def make_bank(card_exposure_bn: float, cet1_bn: float, rwa_bn: float, name: str = "Hypothetical bank",
              capital_pass_through: float = 1.0) -> eng.BankInputs:  # fmt: skip
    return eng.BankInputs(name=name, hypothetical=True, card_exposure_bn=card_exposure_bn,
                          cet1_bn=cet1_bn, rwa_bn=rwa_bn, capital_pass_through=capital_pass_through)  # fmt: skip


def run_baseline(bank: eng.BankInputs | None = None) -> dict:
    return modes.forecast_baseline(bank or modes.EXAMPLE_BANK).model_dump()


def run_user_scenario(stressed_annualized_pct: list[float], bank: eng.BankInputs | None = None,
                      description: str = "User-defined stressed charge-off path",
                      baseline_annualized_pct: list[float] | None = None) -> dict:  # fmt: skip
    return modes.user_scenario(stressed_annualized_pct, bank or modes.EXAMPLE_BANK, description,
                               baseline_annualized_pct).model_dump()  # fmt: skip


def run_fed_benchmark(bank: eng.BankInputs | None = None) -> dict:
    result, published = modes.fed_benchmark(bank or modes.EXAMPLE_BANK)
    return {**result.model_dump(), "fed_published_reference": published}


def run_example_scenarios(bank: eng.BankInputs | None = None) -> dict:
    out = {k: run_user_scenario(p, bank, d) for k, (d, p) in modes.EXAMPLE_SCENARIOS.items()}
    out["fed_severely_adverse_2026"] = run_fed_benchmark(bank)
    return out
