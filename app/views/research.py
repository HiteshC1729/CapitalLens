"""Research Explorer: history, stress episodes, the delinquency lead test and macro links."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from cl_app import data, theme  # noqa: E402

theme.setup(
    "Research Explorer",
    "Descriptive analysis of latest-revised Federal Reserve data. Associations shown here are not causal estimates.",
)

p = data.require(data.panel)
eps = data.require(data.episodes)
f = data.require(data.findings)
NAMES = {"cc_nco_rate": "Net charge-off rate", "cc_delinquency_rate": "Delinquency rate", "unemployment_rate": "Unemployment rate",
         "prime_rate": "Prime rate", "real_gdp_growth": "Real GDP growth", "real_dpi_growth": "Real disposable income growth",
         "cpi_inflation": "CPI inflation"}  # fmt: skip

tabs = st.tabs(
    [
        "Historical trends",
        "Crisis comparison",
        "Leading indicator",
        "Macro relationships",
        "Findings and limitations",
    ]
)

with tabs[0]:
    q = list(p.index)
    a, b = st.select_slider("Quarter range", options=q, value=("1991Q1", q[-1]), key="rs_range")
    cols = st.multiselect("Series", list(NAMES), default=["cc_nco_rate", "cc_delinquency_rate", "unemployment_rate"],
                          format_func=NAMES.get, key="rs_series")  # fmt: skip
    w = p.loc[a:b, cols]
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_scatter(
            x=data.dates(w.index),
            y=w[c],
            name=NAMES[c],
            line=dict(width=1.8, color=theme.SERIES[i % 6]),
        )
    theme.chart(theme.layout(fig, 420, "Percent"))
    theme.tagged(
        "observation",
        f"{a} to {b}. Charge-off rates are annualized; macro series end at 2025Q4 in the Fed historical file.",
    )
    if cols:
        st.dataframe(w.describe().T[["count", "mean", "min", "max"]].round(2), width="stretch")

with tabs[1]:
    st.markdown(
        "Episode windows were fixed in advance (`episode_summary`). Peaks are the highest quarterly value inside each window."
    )
    show = eps.rename(columns={"nco_start": "Charge-off at start (%)", "nco_peak": "Charge-off peak (%)", "nco_peak_quarter": "Peak quarter",
                               "nco_rise_pp": "Rise (pp)", "dq_peak": "Delinquency peak (%)", "unemployment_peak": "Unemployment peak (%)",
                               "prime_change_pp": "Prime rate change (pp)"})  # fmt: skip
    st.dataframe(
        show.drop(columns=["dq_peak_quarter", "unemployment_peak_quarter"]),
        hide_index=True,
        width="stretch",
    )
    pick = st.multiselect("Compare charge-off paths", list(eps["episode"]),
                          default=["Global financial crisis", "COVID-19", "Monetary tightening"], key="rs_eps")  # fmt: skip
    fig = go.Figure()
    for i, (_, e) in enumerate(eps[eps["episode"].isin(pick)].iterrows()):
        s0, s1 = e["window"].split("-")
        s = p.loc[s0:s1, "cc_nco_rate"]
        fig.add_scatter(x=list(range(len(s))), y=s.values, name=e["episode"], text=list(s.index),
                        hovertemplate="%{text}: %{y:.2f}%", line=dict(width=2, color=theme.SERIES[i % 6]))  # fmt: skip
    theme.chart(theme.layout(fig, 380, "Net charge-off rate, %", "Quarters since episode start"))
    g = next(e for e in f["episodes"] if e["episode"] == "Global financial crisis")
    c = next(e for e in f["episodes"] if e["episode"] == "COVID-19")
    theme.tagged("observation", f"Charge-offs rose {g['nco_rise_pp']:.2f} pp in the GFC but only {c['nco_rise_pp']:.2f} pp during COVID-19, "
                 f"although unemployment peaked higher in COVID-19 ({c['unemployment_peak']:.1f}% vs {g['unemployment_peak']:.1f}%).")  # fmt: skip
    theme.tagged(
        "hypothesis",
        "Income support, payment forbearance and lower card balances in 2020–21 may explain the muted COVID-19 losses. The data here do not test this.",
    )

with tabs[2]:
    lt = data.require(data.lead_tests)
    st.markdown(
        "OLS of the quarterly change in the charge-off rate on its own lag, with and without the lagged change in delinquency. In-sample."
    )
    fig = go.Figure()
    fig.add_bar(
        x=[f"Lag {x}" for x in lt["lag"]],
        y=lt["r2_ar_only"],
        name="Own lag only",
        marker_color=theme.SLATE,
    )
    fig.add_bar(
        x=[f"Lag {x}" for x in lt["lag"]],
        y=lt["r2_with_dq"],
        name="Adding lagged delinquency change",
        marker_color=theme.NAVY,
    )
    fig.update_layout(barmode="group", hovermode="x")
    theme.chart(theme.layout(fig, 340, "R-squared"))
    st.dataframe(lt.rename(columns={"dq_coef": "delinquency coefficient (pp per pp)", "dq_t_stat": "t-statistic"}).round(4),
                 hide_index=True, width="stretch")  # fmt: skip
    theme.tagged(
        "correlation",
        "Delinquency changes explain a large share of next-quarter charge-off changes in sample. This is predictive association, not causation, and not an out-of-sample test.",
    )

with tabs[3]:
    mode = st.radio("Measure", ["Quarterly changes", "Levels"], horizontal=True, key="rs_mode")
    lc = data.require(data.lagged, mode == "Quarterly changes")
    fig = go.Figure()
    for i, (v, g) in enumerate(lc.groupby("variable")):
        fig.add_scatter(x=g["lag_quarters"], y=g["corr"], name=NAMES.get(v, v), mode="lines+markers",
                        line=dict(width=1.8, color=theme.SERIES[i % 6]))  # fmt: skip
    fig.add_hline(y=0, line_color="#9AA5B4", line_width=1)
    fig.update_layout(hovermode="closest")
    theme.chart(
        theme.layout(
            fig, 380, "Pearson correlation", "Lag (quarters the variable leads charge-offs)"
        )
    )
    best = lc.loc[lc.groupby("variable")["corr"].apply(lambda s: s.abs().idxmax())].copy()
    best["variable"] = best["variable"].map(NAMES)
    st.dataframe(
        best.round(3).sort_values("corr", key=abs, ascending=False),
        hide_index=True,
        width="stretch",
    )
    theme.tagged(
        "correlation",
        "corr(charge-off rate at t, variable at t−lag). Correlations in levels are inflated by shared trends and persistence; quarterly changes are the more conservative measure.",
    )

with tabs[4]:
    st.markdown("**Evidence labels used in this project**")
    for k, txt in [("observation", "Historical published data or descriptive statistics computed from it."),
                   ("correlation", "Statistical association; says nothing about cause."),
                   ("hypothesis", "An interpretation the data here do not test."),
                   ("forecast", "A model prediction; see Predictive Models.")]:  # fmt: skip
        theme.tagged(k, txt)
    st.markdown("**Limitations**")
    st.markdown(
        "- Latest-revised data: revision and hindsight bias are not removed (no permitted vintage source).\n"
        "- Aggregate, all-bank series only: no borrower, demographic, regional or bank-level detail.\n"
        "- Macro variables end at 2025Q4 in the Fed historical file.\n"
        "- Small samples: about 140 quarters; crisis windows are 8–18 quarters."
    )
    theme.sources(
        "docs/RESEARCH_FINDINGS.md",
        "reports/research/findings.json",
        "Federal Reserve Board CHGDEL and H.15, Fed 2026 stress-test historical file",
    )
