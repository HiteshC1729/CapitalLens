"""Run backtests, select models, fit final models, save artifacts and produce forecasts.

Integration points (for the stress engine, agent and Streamlit):
* ``load_registry()``: selected model per configuration, metrics and status.
* ``forecast(config)``: next-quarter forecast from the latest usable origin, with an
  empirical error band from the backtest.
* ``predict_from_features(config, frame)``: apply a saved model to caller-supplied features.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from capitallens.config.settings import Settings
from capitallens.models import backtest as bt
from capitallens.models.configs import COMMON_EVAL_END, CONFIGS, EVAL_START, MODELS, FeatureConfig
from capitallens.models.estimators import estimator_identity, model_factories

ARTIFACT_DIR = "models"
EVAL_DIR = Path("reports") / "model_evaluation"


def _root() -> Path:
    return Settings().project_root


@dataclass
class Forecast:
    config: str
    model: str
    origin_quarter: str
    target_quarter: str
    forecast: float
    naive_forecast: float
    band_low: float
    band_high: float
    band_note: str
    actual_if_published: float | None
    label: str = bt.LABEL


def _fit_final(df: pd.DataFrame, cfg: FeatureConfig, model: str):
    rows = df[df["has_label"] & bt.usable(df, cfg)]
    if model == "naive":
        return None, rows
    est = model_factories()[model]().fit(
        rows[list(cfg.features)].to_numpy(), bt.to_model_target(rows, cfg).to_numpy()
    )
    return est, rows


def train_all() -> dict:
    """Backtest every configuration, select, refit on all labeled rows and save everything."""
    root = _root()
    df = bt.load_dataset()
    eval_dir = root / EVAL_DIR
    eval_dir.mkdir(parents=True, exist_ok=True)
    registry: dict = {
        "label": bt.LABEL,
        "eval_start_origin": EVAL_START,
        "common_eval_end_origin": COMMON_EVAL_END,
        "models_evaluated": ["naive", *MODELS],
        "estimators": {m: estimator_identity(m) for m in ["naive", *MODELS]},
        "configs": {},
    }
    all_preds, all_metrics = [], []
    for name, cfg in CONFIGS.items():
        res = bt.backtest(df, cfg)
        m_common = bt.metrics(res.predictions, COMMON_EVAL_END)
        m_full = bt.metrics(res.predictions)
        chosen = bt.select_model(m_common)
        est, rows = _fit_final(df, cfg, chosen)
        cdir = root / ARTIFACT_DIR / name
        cdir.mkdir(parents=True, exist_ok=True)
        for old in cdir.glob("*.joblib"):
            old.unlink()
        if est is not None:
            joblib.dump(est, cdir / f"{chosen}.joblib")
        errors = res.predictions[res.predictions["model"] == chosen]["error"]
        allm = m_common[m_common["period"] == "all"].set_index("model")
        status = (
            "usable"
            if chosen != "naive"
            else (
                "benchmark only"
                if cfg.target_transform == "change"
                else "rejected: no model beats naive"
            )
        )
        meta = {
            "config": asdict(cfg),
            "selected_model": chosen,
            "selected_estimator": estimator_identity(chosen),
            "status": status,
            "train_rows": len(rows),
            "train_first_origin": rows["origin_quarter"].iloc[0],
            "train_last_origin": rows["origin_quarter"].iloc[-1],
            "error_quantiles_10_90": [float(errors.quantile(0.1)), float(errors.quantile(0.9))],
            "common_window_metrics": allm[["n", "mae", "rmse", "rmse_vs_naive", "dm_stat_vs_naive"]]
            .round(4)
            .reset_index()
            .to_dict(orient="records"),
        }
        (cdir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
        registry["configs"][name] = meta
        all_preds.append(res.predictions)
        all_metrics += [m_common.assign(window="common"), m_full.assign(window="all_available")]
    preds = pd.concat(all_preds, ignore_index=True)
    mets = pd.concat(all_metrics, ignore_index=True)
    preds.to_parquet(eval_dir / "backtest_predictions.parquet", index=False)
    mets.to_csv(eval_dir / "metrics.csv", index=False)
    (root / ARTIFACT_DIR / "registry.json").write_text(
        json.dumps(registry, indent=2, default=str) + "\n"
    )
    return registry


def load_registry() -> dict:
    return json.loads((_root() / ARTIFACT_DIR / "registry.json").read_text())


def _load_model(config: str, model: str):
    return (
        None
        if model == "naive"
        else joblib.load(_root() / ARTIFACT_DIR / config / f"{model}.joblib")
    )


def predict_from_features(config: str, frame: pd.DataFrame, model: str | None = None) -> np.ndarray:
    """Predict next-quarter charge-off rates for rows of ``frame`` (needs the config's features)."""
    cfg = CONFIGS[config]
    model = model or load_registry()["configs"][config]["selected_model"]
    missing = [f for f in cfg.features if f not in frame.columns]
    if missing:
        raise KeyError(f"frame lacks features {missing}")
    if frame[list(cfg.features)].isna().any().any():
        raise ValueError("features contain missing values; no imputation is performed")
    if model == "naive":
        if "nco_rate" not in frame:
            raise ValueError("naive forecast needs nco_rate")
        return frame["nco_rate"].to_numpy(dtype=float)
    est = _load_model(config, model)
    return bt.from_model_prediction(est.predict(frame[list(cfg.features)].to_numpy()), frame, cfg)


def forecast(config: str = "reduced") -> Forecast:
    """Next-quarter forecast from the latest origin that has every feature of ``config``."""
    reg = load_registry()["configs"][config]
    cfg = CONFIGS[config]
    df = bt.load_dataset()
    row = df[bt.usable(df, cfg)].iloc[[-1]]
    model = reg["selected_model"]
    value = float(predict_from_features(config, row, model)[0])
    lo, hi = reg["error_quantiles_10_90"]
    actual = row[bt.TARGET].iloc[0]
    return Forecast(
        config=config,
        model=model,
        origin_quarter=row["origin_quarter"].iloc[0],
        target_quarter=row["target_quarter"].iloc[0],
        forecast=round(value, 3),
        naive_forecast=round(float(row["nco_rate"].iloc[0]), 3),
        # error = prediction - actual, so actual = prediction - error
        band_low=round(value - hi, 3),
        band_high=round(value - lo, 3),
        band_note=(
            "empirical 10th-90th percentile of backtest errors; "
            "assumes past errors are representative"
        ),
        actual_if_published=None if pd.isna(actual) else round(float(actual), 3),
    )
