"""Charts and a findings file from the research and model results.

Outputs go to ``reports/`` (gitignored): HTML charts that share one local plotly.js, CSV tables
and ``findings.json``. Every number in the findings comes from these functions.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from capitallens.config.settings import Settings
from capitallens.research import analysis as an

BANDS = [
    ("2007-07-01", "2011-12-31", "GFC"),
    ("2020-01-01", "2021-12-31", "COVID"),
    ("2022-01-01", "2024-12-31", "Tightening"),
]


def _out(sub: str) -> Path:
    p = Settings().project_root / "reports" / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save(fig: go.Figure, path: Path) -> None:
    fig.write_html(path, include_plotlyjs="directory", full_html=True)


def _bands(fig: go.Figure) -> None:
    for a, b, name in BANDS:
        fig.add_vrect(
            x0=a,
            x1=b,
            fillcolor="grey",
            opacity=0.12,
            line_width=0,
            annotation_text=name,
            annotation_position="top left",
        )


def research_report() -> dict:
    out = _out("research")
    p = an.load_panel()
    p91 = p.loc["1991Q1":]
    x = an.to_dates(p91.index)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "Credit card charge-off and delinquency rates (%)",
            "Unemployment and prime rate (%)",
        ),
    )
    fig.add_trace(go.Scatter(x=x, y=p91.cc_nco_rate, name="Net charge-off rate"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=p91.cc_delinquency_rate, name="Delinquency rate"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=p91.unemployment_rate, name="Unemployment rate"), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=p91.prime_rate, name="Prime rate"), 2, 1)
    _bands(fig)
    fig.update_layout(
        height=650, title="Credit card loss history, 1991-2026 (Federal Reserve; latest-revised)"
    )
    _save(fig, out / "01_trends.html")

    lv = an.lagged_correlations(p)
    ch = an.lagged_correlations(p, differenced=True)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Levels: corr(NCO_t, x_{t-k})",
            "Quarterly changes: corr(ΔNCO_t, Δx_{t-k})",
        ),
    )
    for col, d in ((1, lv), (2, ch)):
        for v, g in d.groupby("variable"):
            fig.add_trace(
                go.Scatter(
                    x=g.lag_quarters,
                    y=g["corr"],
                    mode="lines+markers",
                    name=v,
                    legendgroup=v,
                    showlegend=col == 1,
                ),
                1,
                col,
            )
    fig.update_xaxes(title_text="lead k (quarters)")
    fig.update_layout(
        height=450,
        title="Lagged correlations with the charge-off rate, 1991-2026 (descriptive, not causal)",
    )
    _save(fig, out / "02_lagged_correlations.html")

    recent = an.recent_performance(p, 16)
    xr = an.to_dates(recent.index)
    fig = go.Figure(
        [
            go.Bar(
                x=xr,
                y=recent.nco_yoy_change_pp,
                name="NCO change vs a year earlier (pp)",
                opacity=0.5,
                yaxis="y2",
            ),
            go.Scatter(x=xr, y=recent.cc_nco_rate, name="NCO rate (%)"),
            go.Scatter(x=xr, y=recent.cc_delinquency_rate, name="Delinquency rate (%)"),
        ]
    )
    fig.update_layout(
        height=420,
        title="Recent credit card performance",
        yaxis2=dict(overlaying="y", side="right", title="pp"),
    )
    _save(fig, out / "03_recent.html")

    stats = an.descriptive_stats(p)
    episodes = an.episode_summary(p)
    lead = an.delinquency_lead_test(p)
    stats.to_csv(out / "descriptive_stats.csv")
    episodes.to_csv(out / "episodes.csv", index=False)
    lv.to_csv(out / "lagged_corr_levels.csv", index=False)
    ch.to_csv(out / "lagged_corr_changes.csv", index=False)

    def best(d: pd.DataFrame) -> dict:
        b = d.loc[d.groupby("variable")["corr"].apply(lambda s: s.abs().idxmax())]
        return {
            r.variable: {"lag": int(r.lag_quarters), "corr": round(float(r.corr), 3)}
            for r in b.itertuples()
        }

    findings = {
        "label": "Descriptive, latest-revised Federal Reserve data. Correlations are not causal.",
        "sample": f"{p91.index[0]}-{p91.index[-1]}",
        "nco": {
            "mean": round(float(p91.cc_nco_rate.mean()), 2),
            "max": round(float(p91.cc_nco_rate.max()), 2),
            "max_quarter": p91.cc_nco_rate.idxmax(),
            "min": round(float(p91.cc_nco_rate.min()), 2),
            "min_quarter": p91.cc_nco_rate.idxmin(),
            "latest": round(float(p91.cc_nco_rate.iloc[-1]), 2),
            "latest_quarter": p91.index[-1],
        },
        "episodes": episodes.round(2).to_dict(orient="records"),
        "best_lag_levels": best(lv),
        "best_lag_changes": best(ch),
        "delinquency_lead_test": [
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(t).items()}
            for t in lead
        ],
        "recent": recent.round(2).reset_index().to_dict(orient="records"),
    }
    (out / "findings.json").write_text(json.dumps(findings, indent=2, default=str) + "\n")
    return findings


def model_report(registry: dict, forecasts: list) -> None:
    out = _out("model_evaluation")
    preds = pd.read_parquet(out / "backtest_predictions.parquet")
    for cfg, g in preds.groupby("config"):
        a = g[g.model == "naive"]
        fig = go.Figure(
            [
                go.Scatter(
                    x=an.to_dates(a.target_quarter),
                    y=a.actual,
                    name="Actual (latest-revised)",
                    line=dict(color="black", width=3),
                )
            ]
        )
        for m, gm in g.groupby("model"):
            fig.add_trace(
                go.Scatter(
                    x=an.to_dates(gm.target_quarter),
                    y=gm.prediction,
                    name=m,
                    line=dict(dash="dot" if m == "naive" else None),
                )
            )
        _bands(fig)
        sel = registry["configs"][cfg]["selected_model"]
        fig.update_layout(
            height=450,
            title=f"Backtest, config '{cfg}' (selected: {sel}). One-quarter-ahead forecasts. RETROSPECTIVE",
        )
        _save(fig, out / f"backtest_{cfg}.html")
    m = pd.read_csv(out / "metrics.csv")
    m = m[(m.window == "common")]
    fig = go.Figure()
    for (cfg, model), g in m.groupby(["config", "model"]):
        if model == "naive":
            continue
        fig.add_trace(go.Bar(x=g.period, y=g.rmse_vs_naive, name=f"{cfg}/{model}"))
    fig.add_hline(y=1.0, line_dash="dash", annotation_text="naive = 1.0")
    fig.update_layout(
        barmode="group",
        height=450,
        yaxis_type="log",
        title="RMSE relative to naive persistence (below 1 is better), common window",
    )
    _save(fig, out / "rmse_vs_naive.html")
    _forecast_chart(forecasts, out)


def _forecast_chart(forecasts: list, out: Path) -> None:
    p = an.load_panel().loc["2019Q1":]
    fig = go.Figure(
        [
            go.Scatter(
                x=an.to_dates(p.index),
                y=p.cc_nco_rate,
                name="Actual NCO rate (%)",
                line=dict(color="black"),
            )
        ]
    )
    for f in forecasts:
        x = an.to_dates(pd.Index([f.target_quarter]))
        fig.add_trace(
            go.Scatter(
                x=x,
                y=[f.forecast],
                mode="markers",
                marker=dict(size=12),
                name=f"{f.config}/{f.model} forecast {f.target_quarter}",
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[f.band_high - f.forecast],
                    arrayminus=[f.forecast - f.band_low],
                ),
            )
        )
    fig.update_layout(
        height=420,
        title="Next-quarter forecast with empirical 10-90% band. RETROSPECTIVE model, latest-revised data",
    )
    _save(fig, out / "forecast.html")
