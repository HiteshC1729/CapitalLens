"""The candidate feature set and its catalogue.

These are *candidates*, chosen on economic grounds before looking at any evaluation data.
They are not selected by fit. With roughly 100 to 140 quarterly observations the set is
kept small. Every feature uses only values at the forecast origin quarter ``q`` and before.

Scenario status (how a feature can be produced under a Federal Reserve scenario):

* ``direct``      the scenario file supplies the variable itself.
* ``derived``     a transformation of scenario variables plus Fed historical values.
* ``recursive``   needs the model's own earlier forecasts of the target.
* ``unavailable`` needs a variable the scenarios do not provide (extra assumption needed).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from capitallens.processing import transforms as tf

Builder = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    description: str
    formula: str
    unit: str
    builder: Builder = field(repr=False, compare=False)
    # level variable -> number of consecutive quarters (including origin) the feature needs
    needs: dict[str, int] = field(default_factory=dict)
    source_series: tuple[str, ...] = ()
    scenario_status: str = "unavailable"
    rationale: str = ""

    @property
    def in_ordinary(self) -> bool:
        return True

    @property
    def in_scenario_core(self) -> bool:
        return self.scenario_status in ("direct", "derived")

    @property
    def in_scenario_recursive_extension(self) -> bool:
        return self.scenario_status == "recursive"


def _specs() -> list[FeatureSpec]:
    return [
        FeatureSpec(
            "nco_rate",
            "Credit card net charge-off rate in the origin quarter",
            "charge_off_rate(q)",
            "percent",
            lambda p: p["cc_nco_rate"],
            {"cc_nco_rate": 1},
            ("FRB_CC_CHARGEOFF_RATE",),
            "recursive",
            "Charge-offs are highly persistent; the latest value is the natural baseline.",
        ),
        FeatureSpec(
            "nco_change_1q",
            "One-quarter change in the charge-off rate",
            "charge_off_rate(q) - charge_off_rate(q-1)",
            "percentage points",
            lambda p: tf.change(p["cc_nco_rate"], 1),
            {"cc_nco_rate": 2},
            ("FRB_CC_CHARGEOFF_RATE",),
            "recursive",
            "Captures momentum: whether losses are accelerating or easing.",
        ),
        FeatureSpec(
            "nco_mean_4q",
            "Mean charge-off rate over the last four quarters",
            "mean(charge_off_rate(q-3..q))",
            "percent",
            lambda p: tf.trailing_mean(p["cc_nco_rate"], 4),
            {"cc_nco_rate": 4},
            ("FRB_CC_CHARGEOFF_RATE",),
            "recursive",
            "A smoothed level that reduces noise in a single quarter.",
        ),
        FeatureSpec(
            "dq_rate",
            "Credit card delinquency rate in the origin quarter",
            "delinquency_rate(q)",
            "percent",
            lambda p: p["cc_delinquency_rate"],
            {"cc_delinquency_rate": 1},
            ("FRB_CC_DELINQUENCY_RATE",),
            "unavailable",
            "Delinquent balances roll into charge-off, so delinquency leads losses.",
        ),
        FeatureSpec(
            "dq_change_1q",
            "One-quarter change in the delinquency rate",
            "delinquency_rate(q) - delinquency_rate(q-1)",
            "percentage points",
            lambda p: tf.change(p["cc_delinquency_rate"], 1),
            {"cc_delinquency_rate": 2},
            ("FRB_CC_DELINQUENCY_RATE",),
            "unavailable",
            "Rising delinquency signals future charge-offs before they are booked.",
        ),
        FeatureSpec(
            "unemployment_rate",
            "Unemployment rate, quarterly mean of monthly values",
            "unemployment_rate(q), Fed quarterly mean of monthly rates",
            "percent",
            lambda p: p["unemployment_rate"],
            {"unemployment_rate": 1},
            ("DFAST:unemployment_rate",),
            "direct",
            "Job loss is the main driver of household default.",
        ),
        FeatureSpec(
            "unemployment_change_1q",
            "One-quarter change in the unemployment rate",
            "UR(q) - UR(q-1)",
            "percentage points",
            lambda p: tf.change(p["unemployment_rate"], 1),
            {"unemployment_rate": 2},
            ("DFAST:unemployment_rate",),
            "derived",
            "Direction of the labour market matters beyond its level.",
        ),
        FeatureSpec(
            "real_gdp_growth",
            "Real GDP growth, annualized quarter-on-quarter",
            "real GDP growth(q), annualized, as published by the Fed",
            "percent, annualized",
            lambda p: p["real_gdp_growth"],
            {"real_gdp_growth": 1},
            ("DFAST:real_gdp_growth",),
            "direct",
            "Broad activity; the Fed scenarios supply this variable.",
        ),
        FeatureSpec(
            "real_gdp_growth_mean_4q",
            "Mean real GDP growth over the last four quarters",
            "mean(real_gdp_growth(q-3..q))",
            "percent, annualized",
            lambda p: tf.trailing_mean(p["real_gdp_growth"], 4),
            {"real_gdp_growth": 4},
            ("DFAST:real_gdp_growth",),
            "derived",
            "Smooths single-quarter volatility to describe the recent cycle.",
        ),
        FeatureSpec(
            "real_dpi_growth",
            "Real disposable income growth, annualized quarter-on-quarter",
            "real disposable income growth(q), annualized, as published by the Fed",
            "percent, annualized",
            lambda p: p["real_dpi_growth"],
            {"real_dpi_growth": 1},
            ("DFAST:real_dpi_growth",),
            "direct",
            "Households repay from income; falling real income raises default risk.",
        ),
        FeatureSpec(
            "cpi_inflation",
            "CPI inflation, annualized quarter-on-quarter",
            "CPI inflation(q), annualized, as published by the Fed",
            "percent, annualized",
            lambda p: p["cpi_inflation"],
            {"cpi_inflation": 1},
            ("DFAST:cpi_inflation",),
            "direct",
            "Price pressure squeezes real budgets; also a driver of nominal balances.",
        ),
        FeatureSpec(
            "prime_rate",
            "Bank prime rate, quarterly mean",
            "mean over months of mean(H.15 prime rate, business days)",
            "percent",
            lambda p: p["prime_rate"],
            {"prime_rate": 1},
            ("FRB_PRIME_RATE",),
            "direct",
            "Most card rates float on prime, so it sets the cost of carrying a balance.",
        ),
        FeatureSpec(
            "prime_change_1q",
            "One-quarter change in the prime rate",
            "prime(q) - prime(q-1)",
            "percentage points",
            lambda p: tf.change(p["prime_rate"], 1),
            {"prime_rate": 2},
            ("FRB_PRIME_RATE",),
            "derived",
            "Rate increases raise payments on floating-rate balances with a lag.",
        ),
    ]


FEATURES: list[FeatureSpec] = _specs()
FEATURE_NAMES = [f.name for f in FEATURES]
SCENARIO_CORE = [f.name for f in FEATURES if f.in_scenario_core]
SCENARIO_RECURSIVE = [f.name for f in FEATURES if f.in_scenario_recursive_extension]
SCENARIO_UNAVAILABLE = [f.name for f in FEATURES if f.scenario_status == "unavailable"]


def build_features(panel: pd.DataFrame, specs: list[FeatureSpec] | None = None) -> pd.DataFrame:
    """Compute features for every quarter of ``panel`` (indexed by quarter label).

    Each feature at quarter ``q`` is a function of panel values at ``q`` and earlier. This
    is verified by ``validation.check_feature_causality``.
    """
    specs = FEATURES if specs is None else specs
    out = pd.DataFrame(index=panel.index)
    for spec in specs:
        out[spec.name] = spec.builder(panel).astype("float64")
    out.index.name = "quarter"
    return out
