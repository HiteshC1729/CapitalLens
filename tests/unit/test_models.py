from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from capitallens.features.definitions import FEATURE_NAMES
from capitallens.models import backtest as bt
from capitallens.models.configs import CONFIGS
from capitallens.processing import datasets
from capitallens.research import analysis as an
from tests.unit.test_features_and_leakage import synthetic_panel


@pytest.fixture
def est(monkeypatch) -> pd.DataFrame:
    monkeypatch.setattr(bt, "EVAL_START", "2001Q1")
    panel = synthetic_panel(64, start="1990Q1", seed=3)
    retro = datasets.build_retrospective(panel, panel.index[-1])
    return datasets.build_estimated_availability(retro).reset_index(drop=True)


def test_training_rows_never_include_a_label_unknown_at_the_origin(est):
    cfg = CONFIGS["reduced"]
    for i in est.index[20:]:
        train = bt.training_rows(est, i, cfg)
        origin_date = est.loc[i, "origin_date_estimated"]
        assert (train["label_available_date_estimated"] <= origin_date).all()
        assert (train["origin_quarter"] < est.loc[i, "origin_quarter"]).all()
        # with the 60-day convention the last usable row is exactly the previous origin
        assert train["origin_quarter"].iloc[-1] == est.loc[i - 1, "origin_quarter"]


def test_future_rows_cannot_change_a_backtest_prediction(est):
    """Tamper with every row after an origin: that origin's predictions must not move."""
    cfg = CONFIGS["reduced"]
    cut = est.index[est["origin_quarter"] == "2002Q2"][0]
    base = bt.backtest(est, cfg, eval_end="2002Q2").predictions
    tampered = est.copy()
    cols = [*cfg.features, "target_latest"]
    tampered.loc[cut + 1 :, cols] = tampered.loc[cut + 1 :, cols] * 5 + 7
    after = bt.backtest(tampered, cfg, eval_end="2002Q2").predictions
    pd.testing.assert_frame_equal(base, after)


def test_scaler_is_fitted_on_training_rows_only(est):
    cfg = CONFIGS["reduced"]
    i = est.index[est["origin_quarter"] == "2003Q1"][0]
    train = bt.training_rows(est, i, cfg)
    from capitallens.models.estimators import ridge

    model = ridge().fit(
        train[list(cfg.features)].to_numpy(), bt.to_model_target(train, cfg).to_numpy()
    )
    np.testing.assert_allclose(
        model.named_steps["scale"].mean_, train[list(cfg.features)].mean().to_numpy()
    )


def test_naive_equals_current_rate_and_all_models_share_rows(est):
    res = bt.backtest(est, CONFIGS["reduced"])
    p = res.predictions
    naive = p[p.model == "naive"].set_index("origin_quarter")
    cur = est.set_index("origin_quarter").loc[naive.index, "nco_rate"]
    np.testing.assert_allclose(naive["prediction"], cur)
    origins = {m: set(g.origin_quarter) for m, g in p.groupby("model")}
    assert len({frozenset(v) for v in origins.values()}) == 1
    m = bt.metrics(p)
    assert (m[m.model == "naive"]["rmse_vs_naive"] == 1).all()


def test_metrics_and_selection_on_a_known_case():
    rows = []
    for q, actual, naive, good in [
        ("2001Q1", 4.0, 4.5, 4.1),
        ("2001Q2", 5.0, 4.0, 4.9),
        ("2001Q3", 3.0, 3.5, 3.2),
    ]:
        for model, pred in (("naive", naive), ("ridge", good)):
            rows.append({"config": "c", "origin_quarter": q, "target_quarter": q, "model": model,
                         "prediction": pred, "actual": actual})  # fmt: skip
    p = pd.DataFrame(rows).assign(error=lambda d: d.prediction - d.actual)
    m = bt.metrics(p).set_index(["period", "model"])
    assert m.loc[("all", "naive"), "mae"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert m.loc[("all", "ridge"), "rmse"] == pytest.approx(np.sqrt((0.01 + 0.01 + 0.04) / 3))
    assert bt.select_model(m.reset_index()) == "ridge"
    worse = p.assign(prediction=np.where(p.model == "ridge", p.prediction + 3, p.prediction))
    worse = worse.assign(error=lambda d: d.prediction - d.actual)
    assert bt.select_model(bt.metrics(worse)) == "naive"  # no improvement -> the benchmark wins


def test_change_transform_round_trips(est):
    cfg = CONFIGS["full"]
    y = bt.to_model_target(est, cfg)
    back = bt.from_model_prediction(y.to_numpy(), est, cfg)
    np.testing.assert_allclose(back[est.target_latest.notna()], est.target_latest.dropna())
    assert set(CONFIGS["full"].features) == set(FEATURE_NAMES)
    assert not {"nco_rate", "dq_rate"} & set(CONFIGS["scenario"].features)


def test_research_lead_test_detects_a_planted_lead():
    rng = np.random.default_rng(1)
    n = 120
    dq = np.cumsum(rng.normal(0, 0.2, n)) + 3
    nco = np.r_[[4.0], 4 + 1.5 * (dq[:-1] - 3)] + rng.normal(0, 0.05, n)  # nco follows dq by 1q
    idx = (
        pd.PeriodIndex(pd.period_range("1991Q1", periods=n, freq="Q"))
        .astype(str)
        .str.replace("Q", "Q")
    )
    panel = pd.DataFrame({"cc_nco_rate": nco, "cc_delinquency_rate": dq}, index=idx)
    t1 = an.delinquency_lead_test(panel, max_lag=2, start=idx[0])[0]
    assert t1.lag == 1 and t1.r2_with_dq > t1.r2_ar_only + 0.3 and t1.dq_t_stat > 5
