"""Predictive Models: backtest comparison, predictions vs actuals, selection and limitations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from cl_app import data, theme  # noqa: E402

theme.setup(
    "Predictive Models",
    "One-quarter-ahead forecasts of the card net charge-off rate, evaluated with an expanding-window backtest against naive persistence.",
)

reg = data.require(data.registry)
m = data.require(data.metrics)
pred = data.require(data.predictions)
PERIODS = {"all": "All test quarters", "global_financial_crisis": "Global financial crisis", "covid": "COVID-19",
           "excluding_covid": "Excluding COVID-19", "monetary_tightening": "Monetary tightening"}  # fmt: skip
CONFIGS = {"reduced": "Reduced: credit and prime-rate features (headline)", "full": "Full: credit, prime and macro features",
           "scenario": "Scenario: macro and prime only (rejected)"}  # fmt: skip

fc = data.require(data.forecast, "reduced")
c = st.columns(4)
with c[0]:
    theme.kpi(
        "Headline forecast",
        f"{fc['forecast']:.3f}%",
        f" {fc['target_quarter']} (origin {fc['origin_quarter']})",
        "forecast",
    )
with c[1]:
    theme.kpi(
        "Empirical band",
        f"{fc['band_low']:.2f}–{fc['band_high']:.2f}%",
        " 10th–90th pct of backtest errors",
        "forecast",
    )
with c[2]:
    r = next(x for x in reg["configs"]["reduced"]["common_window_metrics"] if x["model"] == "ridge")
    theme.kpi(
        "Ridge RMSE vs naive",
        f"{r['rmse_vs_naive']:.3f}×",
        f" {r['n']} forecasts",
        "model_evaluation",
    )
with c[3]:
    theme.kpi(
        "Diebold-Mariano vs naive",
        f"{r['dm_stat_vs_naive']:.2f}",
        " |DM| < 2: not significant",
        "model_evaluation",
    )
theme.note(
    f"Evaluation: expanding window, origins {reg['eval_start_origin']}–{reg['common_eval_end_origin']}; scalers and penalties fitted on training rows only. {reg['label']}."
)

cfg = st.selectbox("Feature configuration", list(CONFIGS), format_func=CONFIGS.get, key="md_cfg")
meta = reg["configs"][cfg]
st.markdown(
    f"{theme.tag('methodology')} {meta['config']['description']} Selected model: **{theme.MODEL_NAMES.get(meta['selected_model'], meta['selected_model'])}** · status: **{meta['status']}** · training rows: {meta['train_rows']} ({meta['train_first_origin']}–{meta['train_last_origin']}).",
    unsafe_allow_html=True,
)

mm = m[(m["window"] == "common") & (m["config"] == cfg)]
left, right = st.columns([3, 2])
with left:
    st.subheader("Accuracy by stress period")
    fig = go.Figure()
    for model, g in mm[mm["model"] != "naive"].groupby("model"):
        fig.add_bar(x=[PERIODS[x] for x in g["period"]], y=g["rmse_vs_naive"], name=theme.MODEL_NAMES[model],
                    marker_color=theme.MODEL_COLORS[model])  # fmt: skip
    fig.add_hline(
        y=1,
        line_dash="dot",
        line_color=theme.RUST,
        annotation_text="Naive = 1.0",
        annotation_position="top right",
    )
    fig.update_layout(barmode="group", hovermode="x")
    theme.chart(theme.layout(fig, 360, "RMSE relative to naive (below 1 is better)"))
with right:
    st.subheader("Metrics")
    period = st.selectbox("Period", list(PERIODS), format_func=PERIODS.get, key="md_period")
    t = mm[mm["period"] == period][
        ["model", "n", "mae", "rmse", "rmse_vs_naive", "dm_stat_vs_naive"]
    ].copy()
    t["model"] = t["model"].map(theme.MODEL_NAMES)
    st.dataframe(t.round(3), hide_index=True, width="stretch")
    theme.note(
        "MAE and RMSE in percentage points of the annualized charge-off rate. DM: Diebold-Mariano statistic of squared-error loss vs naive; |DM| < 2 is not significant. Sub-periods have 8–18 forecasts, too few for reliable significance."
    )

st.subheader("Backtest predictions vs actual")
pp = pred[pred["config"] == cfg]
models = st.multiselect("Models", ["naive", "ridge", "gbt", "xgboost"], default=["naive", meta["selected_model"]] if meta["selected_model"] != "naive" else ["naive", "ridge"],
                        format_func=theme.MODEL_NAMES.get, key="md_models")  # fmt: skip
act = pp.drop_duplicates("target_quarter").sort_values("target_quarter")
fig = go.Figure()
fig.add_scatter(
    x=data.dates(act["target_quarter"]),
    y=act["actual"],
    name="Actual",
    line=dict(color="#1B2430", width=2.2),
)
for mdl in models:
    g = pp[pp["model"] == mdl].sort_values("target_quarter")
    fig.add_scatter(x=data.dates(g["target_quarter"]), y=g["prediction"], name=theme.MODEL_NAMES[mdl],
                    line=dict(color=theme.MODEL_COLORS[mdl], width=1.5, dash="dot" if mdl == "naive" else "solid"))  # fmt: skip
theme.chart(theme.layout(fig, 400, "Net charge-off rate, % (annualized)", "Target quarter"))
theme.tagged(
    "model_evaluation",
    "Each prediction uses only data up to its origin quarter (latest-revised values; publication lags approximated as quarter end + 60 days).",
)

st.subheader("Selection and limitations")
a, b = st.columns(2)
with a:
    red = {x["model"]: x for x in reg["configs"]["reduced"]["common_window_metrics"]}
    full = {x["model"]: x for x in reg["configs"]["full"]["common_window_metrics"]}
    rr = m[(m["window"] == "common") & (m["config"] == "reduced") & (m["model"] == "ridge")]
    every = bool((rr["rmse_vs_naive"] < 1).all())
    st.markdown(
        f"**Why Ridge is the headline model.** In the reduced configuration Ridge has the lowest RMSE over all {red['ridge']['n']} test forecasts "
        f"({red['ridge']['rmse_vs_naive']:.3f}× naive){' and beats naive in every stress period' if every else ''}. "
        f"XGBoost is selected in the full configuration ({full['xgboost']['rmse_vs_naive']:.3f}×), but that configuration cannot use the "
        f"latest quarters because macro data end at {reg['configs']['full']['train_last_origin']}.\n\n"
        "**Uncertainty.** The band is the 10th–90th percentile of past backtest errors added to the point forecast. It assumes past errors are representative."
    )
with b:
    sc = {x["model"]: x for x in reg["configs"]["scenario"]["common_window_metrics"]}
    st.markdown(
        f"**Why the macro-only scenario model was rejected.** Without charge-off or delinquency inputs, every model was worse than naive "
        f"persistence: Ridge {sc['ridge']['rmse_vs_naive']:.2f}×, gradient boosting {sc['gbt']['rmse_vs_naive']:.2f}×, XGBoost "
        f"{sc['xgboost']['rmse_vs_naive']:.2f}× naive RMSE. It is never used for projections; the capital lab uses explicit, labelled paths instead.\n\n"
        "**Limitations.** Retrospective, latest-revised data (revision bias not removed). Over the full sample no improvement over naive is "
        "statistically significant. One-quarter horizon only."
    )
theme.sources(
    "models/registry.json",
    "reports/model_evaluation/metrics.csv and backtest_predictions.parquet",
    "docs/METHODOLOGY.md",
)
