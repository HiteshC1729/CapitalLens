"""Shared data preparation, expanding-window backtest, metrics, final fit and prediction.

Leakage controls:
* Rows come from ``features_estimated_availability``. At origin ``q`` the model trains only on
  rows whose (estimated) label date is not later than the origin date of ``q``. Under the
  60-day convention that is every origin up to ``q-1``.
* Preprocessing (scaling) and Ridge's penalty selection happen inside ``fit`` on those rows.
* Features use only quarter ``q`` and earlier (verified by the Phase 3 truncation test).

All results are RETROSPECTIVE: inputs are latest-revised, so revision bias remains.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from capitallens.models.configs import COMMON_EVAL_END, CONFIGS, EVAL_START, PERIODS, FeatureConfig
from capitallens.models.estimators import model_factories
from capitallens.processing.inspection import connect

TARGET = "target_latest"
LABEL = "RETROSPECTIVE: latest-revised Federal Reserve data; revision bias not removed"


def load_dataset() -> pd.DataFrame:
    con = connect()
    df = con.execute(
        "SELECT * FROM features_estimated_availability ORDER BY origin_quarter"
    ).fetchdf()
    return df.reset_index(drop=True)


def usable(df: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    """Rows with every feature of the configuration present (labels checked separately)."""
    return df[list(cfg.features)].notna().all(axis=1)


def to_model_target(df: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    return df[TARGET] - df["nco_rate"] if cfg.target_transform == "change" else df[TARGET]


def from_model_prediction(pred: np.ndarray, rows: pd.DataFrame, cfg: FeatureConfig) -> np.ndarray:
    return pred + rows["nco_rate"].to_numpy() if cfg.target_transform == "change" else pred


def training_rows(df: pd.DataFrame, origin_idx: int, cfg: FeatureConfig) -> pd.DataFrame:
    """Rows usable for training at origin ``origin_idx``: labeled, complete, label known."""
    origin_date = df.loc[origin_idx, "origin_date_estimated"]
    ok = (
        df["has_label"]
        & usable(df, cfg)
        & (df["label_available_date_estimated"] <= origin_date)
        & (df.index < origin_idx)
    )
    return df[ok]


@dataclass
class BacktestResult:
    config: str
    predictions: pd.DataFrame  # one row per origin and model


def backtest(df: pd.DataFrame, cfg: FeatureConfig, eval_end: str | None = None) -> BacktestResult:
    """Expanding-window, one-step-ahead backtest from ``EVAL_START``. Models refit each origin."""
    factories = model_factories()
    rows = []
    for i in df.index:
        q = df.loc[i, "origin_quarter"]
        if q < EVAL_START or (eval_end and q > eval_end):
            continue
        if not (df.loc[i, "has_label"] and usable(df, cfg).loc[i]):
            continue
        train = training_rows(df, i, cfg)
        test = df.loc[[i]]
        x_tr, y_tr = train[list(cfg.features)].to_numpy(), to_model_target(train, cfg).to_numpy()
        x_te = test[list(cfg.features)].to_numpy()
        actual = float(test[TARGET].iloc[0])
        base = {
            "config": cfg.name,
            "origin_quarter": q,
            "target_quarter": test["target_quarter"].iloc[0],
            "n_train": len(train),
            "train_last_origin": train["origin_quarter"].iloc[-1],
            "actual": actual,
        }
        naive = float(test["nco_rate"].iloc[0])
        rows.append({**base, "model": "naive", "prediction": naive})
        for name, make in factories.items():
            est = make().fit(x_tr, y_tr)
            pred = float(from_model_prediction(est.predict(x_te), test, cfg)[0])
            rows.append({**base, "model": name, "prediction": pred})
    out = pd.DataFrame(rows)
    out["error"] = out["prediction"] - out["actual"]
    return BacktestResult(cfg.name, out)


def _in_period(target_quarter: pd.Series, period: str) -> pd.Series:
    a, b = PERIODS[period]
    if a == "EXCLUDE":
        lo, hi = b
        return ~((target_quarter >= lo) & (target_quarter <= hi))
    m = pd.Series(True, index=target_quarter.index)
    if a:
        m &= target_quarter >= a
    if b:
        m &= target_quarter <= b
    return m


def metrics(pred: pd.DataFrame, origin_end: str | None = None) -> pd.DataFrame:
    """MAE, RMSE and ratio to the naive benchmark, per model and period, on identical rows."""
    p = pred if origin_end is None else pred[pred["origin_quarter"] <= origin_end]
    rows = []
    for period in PERIODS:
        sub = p[_in_period(p["target_quarter"], period)]
        if sub.empty:
            continue
        naive = sub[sub["model"] == "naive"].set_index("origin_quarter")["error"]
        for model, g in sub.groupby("model", sort=False):
            e = g.set_index("origin_quarter")["error"]
            assert e.index.equals(naive.index), "models must be evaluated on identical origins"
            mae, rmse = e.abs().mean(), float(np.sqrt((e**2).mean()))
            n_mae, n_rmse = naive.abs().mean(), float(np.sqrt((naive**2).mean()))
            rows.append(
                {
                    "config": g["config"].iloc[0],
                    "period": period,
                    "model": model,
                    "n": len(e),
                    "first_target": g["target_quarter"].min(),
                    "last_target": g["target_quarter"].max(),
                    "mae": mae,
                    "rmse": rmse,
                    "mae_vs_naive": mae / n_mae,
                    "rmse_vs_naive": rmse / n_rmse,
                    "dm_stat_vs_naive": diebold_mariano(e.to_numpy(), naive.to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def diebold_mariano(e_model: np.ndarray, e_naive: np.ndarray) -> float:
    """DM statistic on squared-error loss (h=1, no HAC lags). Negative: model better.

    With about 90 one-step forecasts it is a rough guide only; |stat| > 2 is suggestive.
    """
    d = e_model**2 - e_naive**2
    if len(d) < 5 or np.allclose(d, 0):
        return float("nan")
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def select_model(m: pd.DataFrame) -> str:
    """Lowest RMSE over the full evaluation period. Ties and non-improvements go to naive."""
    allp = m[m["period"] == "all"].set_index("model")
    best = allp["rmse"].idxmin()
    return best if allp.loc[best, "rmse"] < allp.loc["naive", "rmse"] else "naive"


def run_all() -> dict[str, BacktestResult]:
    df = load_dataset()
    return {name: backtest(df, cfg) for name, cfg in CONFIGS.items()}


__all__ = [
    "COMMON_EVAL_END",
    "LABEL",
    "backtest",
    "load_dataset",
    "metrics",
    "run_all",
    "select_model",
]
