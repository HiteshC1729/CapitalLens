"""Model factories. Each returns an unfitted scikit-learn estimator; preprocessing is inside it.

Because scaling is a pipeline step, ``fit`` sees only training rows: the scaler cannot learn
from evaluation data. Ridge's penalty is chosen by time-ordered inner cross-validation on the
training rows only.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from capitallens.models.configs import (
    GBT_PARAMS,
    MODELS,
    RIDGE_ALPHAS,
    RIDGE_INNER_SPLITS,
    XGB_PARAMS,
)


class Persistence(BaseEstimator, RegressorMixin):
    """Naive benchmark: next quarter equals this quarter. Predicts 0 change (or the level)."""

    def __init__(self, transform: str = "change") -> None:
        self.transform = transform

    def fit(self, X, y):  # noqa: N803
        return self

    def predict(self, X):  # noqa: N803
        return np.zeros(len(X))  # in change space; level handled by the caller


def ridge() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "ridge",
                RidgeCV(alphas=RIDGE_ALPHAS, cv=TimeSeriesSplit(n_splits=RIDGE_INNER_SPLITS)),
            ),
        ]
    )


def gbt() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**GBT_PARAMS)


def xgb():
    import xgboost  # raises if the OpenMP runtime is missing: never skipped silently

    return xgboost.XGBRegressor(**XGB_PARAMS)


FACTORIES = {"ridge": ridge, "gbt": gbt, "xgboost": xgb}


def model_factories(names: tuple[str, ...] = MODELS) -> dict:
    """Learned models named in ``configs.MODELS``. Persistence is handled as the benchmark."""
    unknown = set(names) - set(FACTORIES)
    if unknown:
        raise KeyError(f"unknown models: {sorted(unknown)}")
    return {n: FACTORIES[n] for n in names}


def estimator_identity(name: str) -> dict:
    """Library, class, version and parameters of a model, recorded with every result."""
    import sklearn

    if name == "naive":
        return {"library": "capitallens", "class": "persistence", "version": None, "params": {}}
    if name == "xgboost":
        import xgboost

        return {
            "library": "xgboost",
            "class": "XGBRegressor",
            "version": xgboost.__version__,
            "params": XGB_PARAMS,
        }
    if name == "gbt":
        return {
            "library": "scikit-learn",
            "class": "HistGradientBoostingRegressor",
            "version": sklearn.__version__,
            "params": GBT_PARAMS,
        }
    return {
        "library": "scikit-learn",
        "class": "StandardScaler + RidgeCV",
        "version": sklearn.__version__,
        "params": {
            "alphas": list(RIDGE_ALPHAS),
            "inner_cv": f"TimeSeriesSplit({RIDGE_INNER_SPLITS})",
        },
    }
