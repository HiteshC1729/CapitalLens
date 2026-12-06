"""Saved artifacts and the forecast API. Skipped until `capitallens-model train` has run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from capitallens.models import backtest as bt
from capitallens.models import train

REPO = Path(__file__).resolve().parents[2]
pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (REPO / "models" / "registry.json").exists(), reason="run capitallens-model train"
    ),
]


def test_registry_labels_results_retrospective_and_selects_on_performance():
    reg = train.load_registry()
    assert "RETROSPECTIVE" in reg["label"]
    for name, meta in reg["configs"].items():
        mets = {r["model"]: r for r in meta["common_window_metrics"]}
        chosen = meta["selected_model"]
        best = min(mets, key=lambda m: mets[m]["rmse"])
        assert chosen == (best if mets[best]["rmse"] < mets["naive"]["rmse"] else "naive"), name
        assert all(r["n"] == mets["naive"]["n"] for r in mets.values())  # identical evaluation rows


def test_forecast_uses_latest_usable_origin_and_reloads_model():
    f = train.forecast("reduced")
    df = bt.load_dataset()
    assert f.origin_quarter == df["origin_quarter"].iloc[-1] and f.actual_if_published is None
    assert f.band_low < f.forecast < f.band_high and "RETROSPECTIVE" in f.label
    row = df[df.origin_quarter == f.origin_quarter]
    assert train.predict_from_features("reduced", row)[0] == pytest.approx(f.forecast, abs=1e-3)


def test_predict_rejects_missing_features_and_nans():
    df = bt.load_dataset()
    with pytest.raises(KeyError):
        train.predict_from_features("reduced", df[["nco_rate"]])
    with pytest.raises(ValueError):
        train.predict_from_features("full", df[df.origin_quarter == "2026Q3"])  # macro missing


def test_metadata_files_are_valid_json_and_artifacts_exist():
    for name, meta in train.load_registry()["configs"].items():
        d = REPO / "models" / name
        assert (
            json.loads((d / "metadata.json").read_text())["selected_model"]
            == meta["selected_model"]
        )
        if meta["selected_model"] != "naive":
            assert (d / f"{meta['selected_model']}.joblib").exists()
    assert isinstance(
        pd.read_csv(REPO / "reports" / "model_evaluation" / "metrics.csv"), pd.DataFrame
    )
