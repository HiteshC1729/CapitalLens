"""Presentation helpers: colours, Plotly layout, labels and messages. No financial logic."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

NAVY = "#1F3A5F"
SLATE = "#6B7A90"
TEAL = "#2E7D6B"  # forecasts
RUST = "#B5473A"  # stress
SAND = "#C9A227"
GRID = "#E3E7ED"
SERIES = [NAVY, TEAL, RUST, SAND, SLATE, "#7B5EA7"]
MODEL_COLORS = {"naive": SLATE, "ridge": NAVY, "gbt": SAND, "xgboost": TEAL}
MODEL_NAMES = {
    "naive": "Naive persistence",
    "ridge": "Ridge",
    "gbt": "Gradient boosting",
    "xgboost": "XGBoost",
}

LABELS = {
    "observation": ("Observation", "#1F3A5F", "#E8EEF6"),
    "forecast": ("Forecast", "#1E6B5B", "#E3F2EE"),
    "model_evaluation": ("Model evaluation", "#4A5568", "#EDF0F4"),
    "hypothetical_simulation": ("Hypothetical simulation", "#9A3B30", "#F8E9E7"),
    "published_benchmark": ("Fed published", "#6B5A12", "#F7F1DC"),
    "methodology": ("Methodology", "#4A5568", "#EDF0F4"),
    "hypothesis": ("Hypothesis", "#6B4C9A", "#F0EBF7"),
    "assumption": ("Assumption", "#6B5A12", "#F7F1DC"),
    "correlation": ("Correlation, not causation", "#4A5568", "#EDF0F4"),
}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
h1 {font-weight: 600; letter-spacing: -0.01em; font-size: 1.9rem;}
h2, h3 {font-weight: 600;}
.cl-sub {color: #5A6678; margin-top: -0.6rem; margin-bottom: 1.1rem; font-size: 0.98rem;}
.cl-tag {display: inline-block; padding: 0.08rem 0.5rem; border-radius: 3px; font-size: 0.74rem;
         font-weight: 600; letter-spacing: 0.02em; margin-right: 0.3rem; vertical-align: middle;}
.cl-note {color: #5A6678; font-size: 0.84rem; line-height: 1.45;}
.cl-kpi {border: 1px solid #E3E7ED; border-radius: 6px; padding: 0.8rem 1rem; background: #FFFFFF;}
.cl-kpi .v {font-size: 1.65rem; font-weight: 600; color: #1B2430;}
.cl-kpi .l {font-size: 0.8rem; color: #5A6678; text-transform: uppercase; letter-spacing: 0.04em;}
.cl-kpi .p {font-size: 0.8rem; color: #5A6678;}
[data-testid="stMetricValue"] {font-size: 1.5rem;}
</style>
"""


def setup(title: str, subtitle: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="cl-sub">{subtitle}</div>', unsafe_allow_html=True)


def tag(kind: str) -> str:
    text, fg, bg = LABELS.get(kind, (kind, "#4A5568", "#EDF0F4"))
    return f'<span class="cl-tag" style="color:{fg};background:{bg}">{text}</span>'


def tagged(kind: str, text: str) -> None:
    st.markdown(f"{tag(kind)} {text}", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="cl-note">{text}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, period: str, kind: str = "observation") -> None:
    st.markdown(
        f'<div class="cl-kpi"><div class="l">{label}</div><div class="v">{value}</div>'
        f'<div class="p">{tag(kind)}{period}</div></div>',
        unsafe_allow_html=True,
    )


def layout(fig: go.Figure, height: int = 380, ytitle: str = "", xtitle: str = "") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=36, b=10), paper_bgcolor="white",
        plot_bgcolor="white", font=dict(family="Inter, Helvetica, Arial, sans-serif", size=12, color="#1B2430"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None),
        hovermode="x unified", colorway=SERIES,
    )  # fmt: skip
    fig.update_xaxes(showgrid=False, linecolor=GRID, title=xtitle or None)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=ytitle or None)
    return fig


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def sources(*items: str) -> None:
    note("Source: " + "; ".join(items))
