"""Market Overview: latest observations, the headline forecast, trends and coverage."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from cl_app import data, theme  # noqa: E402

theme.setup(
    "Market Overview",
    "US credit card loss conditions: latest Federal Reserve observations and the one-quarter-ahead model forecast.",
)

p = data.require(data.panel)
d = data.require(data.descriptive)
fc = data.require(data.forecast, "reduced")
f = data.require(data.findings)


def latest(col: str) -> tuple[float, str]:
    s = p[col].dropna()
    return float(s.iloc[-1]), s.index[-1]


nco, nco_q = latest("cc_nco_rate")
dq, dq_q = latest("cc_delinquency_rate")
un, un_q = latest("unemployment_rate")
pr, pr_q = latest("prime_rate")

c = st.columns(5)
with c[0]:
    theme.kpi("Net charge-off rate", f"{nco:.2f}%", f" {nco_q}, annualized")
with c[1]:
    theme.kpi("Delinquency rate", f"{dq:.2f}%", f" {dq_q}")
with c[2]:
    theme.kpi("Forecast charge-off rate", f"{fc['forecast']:.2f}%",
              f" {fc['target_quarter']} · band {fc['band_low']:.2f}–{fc['band_high']:.2f}%", "forecast")  # fmt: skip
with c[3]:
    theme.kpi("Unemployment rate", f"{un:.1f}%", f" {un_q}")
with c[4]:
    theme.kpi("Bank prime rate", f"{pr:.2f}%", f" {pr_q}, quarterly average")
theme.note(
    f"All commercial banks, seasonally adjusted. Forecast: {fc['model'].title()} ({fc['config']} configuration), "
    f"origin {fc['origin_quarter']}, target {fc['target_quarter']}; naive persistence would give {fc['naive_forecast']:.2f}%. "
    f"Band: {fc['band_note']}. {fc['label']}."
)

st.subheader("Charge-offs and delinquency since 1991")
start = st.select_slider(
    "Start quarter", options=list(p.loc["1991Q1":].index), value="1991Q1", key="ov_start"
)
w = p.loc[start:, ["cc_nco_rate", "cc_delinquency_rate"]].dropna(how="all")
x = data.dates(w.index)
fig = go.Figure()
for ep in f["episodes"]:
    a, b = ep["window"].split("-")
    if b >= start:
        fig.add_vrect(x0=data.dates([max(a, start)])[0], x1=data.dates([b])[0], fillcolor="#EEF1F5",
                      line_width=0, layer="below", annotation_text=ep["episode"], annotation_position="top left",
                      annotation_font_size=10, annotation_font_color="#6B7A90")  # fmt: skip
fig.add_scatter(
    x=x, y=w["cc_nco_rate"], name="Net charge-off rate", line=dict(color=theme.NAVY, width=2)
)
fig.add_scatter(
    x=x,
    y=w["cc_delinquency_rate"],
    name="Delinquency rate",
    line=dict(color=theme.SLATE, width=1.6),
)
tx = data.dates([fc["target_quarter"]])[0]
fig.add_scatter(x=[tx], y=[fc["forecast"]], mode="markers", name=f"Forecast {fc['target_quarter']}",
                marker=dict(color=theme.TEAL, size=9, symbol="diamond"),
                error_y=dict(type="data", symmetric=False, array=[fc["band_high"] - fc["forecast"]],
                             arrayminus=[fc["forecast"] - fc["band_low"]], color=theme.TEAL, thickness=1.5))  # fmt: skip
theme.chart(theme.layout(fig, 420, "Percent, annualized"))
theme.sources(
    "Federal Reserve Board, Charge-Off and Delinquency Rates (CHGDEL)",
    "CapitalLens Ridge model (forecast)",
)

st.subheader("Key economic indicators")
cols = st.columns(3)
for col, (name, label, unit) in zip(cols, [("unemployment_rate", "Unemployment rate", "Percent"),
                                          ("prime_rate", "Bank prime loan rate", "Percent"),
                                          ("real_gdp_growth", "Real GDP growth", "Percent, annualized")], strict=True):  # fmt: skip
    s = p.loc["1991Q1":, name].dropna()
    g = go.Figure(
        go.Scatter(x=data.dates(s.index), y=s, line=dict(color=theme.NAVY, width=1.6), name=label)
    )
    g.update_layout(
        title=dict(text=f"{label} (to {s.index[-1]})", font=dict(size=13)), showlegend=False
    )
    with col:
        theme.chart(theme.layout(g, 240, unit))
theme.sources(
    "Federal Reserve Board H.15 (prime rate)",
    "Fed 2026 stress-test historical file (unemployment and GDP, to 2025Q4; originally published by BLS and BEA)",
)

left, right = st.columns([3, 2])
with left:
    st.subheader("Recent findings")
    st.markdown(
        f"{theme.tag('observation')} {f['label']} Sample {f['sample']}.", unsafe_allow_html=True
    )
    n = f["nco"]
    bl = f["best_lag_changes"]["cc_delinquency_rate"]
    tight = next(e for e in f["episodes"] if e["episode"] == "Monetary tightening")
    st.markdown(
        f"- Charge-offs peaked at **{n['max']:.2f}%** in {n['max_quarter']} and bottomed at **{n['min']:.2f}%** in {n['min_quarter']}; "
        f"the latest value is **{n['latest']:.2f}%** ({n['latest_quarter']}) against a long-run mean of {n['mean']:.2f}%.\n"
        f"- During the {tight['window']} tightening, charge-offs rose **{tight['nco_rise_pp']:.2f} pp** to {tight['nco_peak']:.2f}% "
        f"({tight['nco_peak_quarter']}) while the prime rate rose {tight['prime_change_pp']:.2f} pp.\n"
        f"- Quarterly changes in delinquency have the strongest association with charge-off changes "
        f"(correlation **{bl['corr']:.3f}** at a {bl['lag']}-quarter lead). Association, not causation."
    )
with right:
    st.subheader("Data coverage")
    cov = data.data_coverage()
    st.markdown("**Available**\n" + "\n".join(f"- {x}" for x in cov["available"]))
    with st.expander("Not available"):
        st.markdown("\n".join(f"- {x}" for x in cov["not_available"]))
