"""Feature configurations and model definitions. Chosen before any backtest was run.

Target: next quarter's credit card net charge-off rate (``target_latest``, latest-revised).

``target_transform``:
* ``change``: models learn ``y_{q+1} - nco_q`` and the forecast adds ``nco_q`` back. Used when the
  origin charge-off rate is a feature. Persistence is the natural baseline, and tree models
  cannot extrapolate beyond the training range of levels (the 2009 peak of 10.5% was a new high).
* ``level``: models learn ``y_{q+1}`` directly. Used for the scenario configuration, which by
  design has no charge-off inputs (they would need recursive forecasts).
"""

from __future__ import annotations

from dataclasses import dataclass

from capitallens.features.definitions import FEATURE_NAMES, SCENARIO_CORE

CREDIT_AND_RATES = [
    "nco_rate",
    "nco_change_1q",
    "nco_mean_4q",
    "dq_rate",
    "dq_change_1q",
    "prime_rate",
    "prime_change_1q",
]


@dataclass(frozen=True)
class FeatureConfig:
    name: str
    description: str
    features: tuple[str, ...]
    target_transform: str  # "change" or "level"


CONFIGS: dict[str, FeatureConfig] = {
    c.name: c
    for c in [
        FeatureConfig(
            "full",
            "All 13 candidate features: credit, prime rate and Fed-published macro variables. "
            "Macro data end at 2025Q4, so the latest usable origin is 2025Q4.",
            tuple(FEATURE_NAMES),
            "change",
        ),
        FeatureConfig(
            "reduced",
            "Credit and prime-rate features only (7). Available up to the latest quarter (2026Q3).",
            tuple(CREDIT_AND_RATES),
            "change",
        ),
        FeatureConfig(
            "scenario",
            "The 8 scenario-compatible features (macro variables and prime rate the Fed scenarios "
            "supply). No charge-off or delinquency inputs, so no recursion is needed.",
            tuple(SCENARIO_CORE),
            "level",
        ),
    ]
}

# Learned models evaluated in every backtest, in this order. Fixed here, never inferred from
# installed packages: a listed model that cannot load is an error, not a silent omission.
MODELS = ("ridge", "gbt", "xgboost")

# Backtest design (fixed a priori)
EVAL_START = "2003Q1"  # first forecast origin; leaves 47 training quarters (1991Q2 to 2002Q4)
COMMON_EVAL_END = "2025Q4"  # last origin where every configuration can be evaluated
RIDGE_ALPHAS = (0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
RIDGE_INNER_SPLITS = 5
GBT_PARAMS = {
    "max_depth": 2,
    "max_iter": 200,
    "learning_rate": 0.05,
    "min_samples_leaf": 10,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "n_jobs": 1,
    "random_state": 0,
}

# Evaluation periods by TARGET quarter (windows fixed a priori)
PERIODS = {
    "all": (None, None),
    "global_financial_crisis": ("2007Q3", "2011Q4"),
    "covid": ("2020Q1", "2021Q4"),
    "excluding_covid": ("EXCLUDE", ("2020Q1", "2021Q4")),
    "monetary_tightening": ("2022Q1", "2024Q4"),
}
