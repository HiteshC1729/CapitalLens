"""Capital Stress Lab: illustrative CET1 sensitivity of a HYPOTHETICAL bank to card loss paths.

All loss and capital arithmetic is done by ``capitallens.stress`` (the same engine the tests and
the agent use). This page only collects inputs and displays the engine's output.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from cl_app import data, theme  # noqa: E402
from cl_app.inputs import build_path  # noqa: E402

from capitallens.stress import api  # noqa: E402

theme.setup(
    "Capital Stress Lab",
    "Illustrative capital sensitivity for a hypothetical bank. Not a regulatory stress test and not a forecast of any bank's capital.",
)
st.markdown(
    f"{theme.tag('hypothetical_simulation')} Incremental sensitivity: the change in CET1 from card losses above a stated baseline, with everything else held fixed.",
    unsafe_allow_html=True,
)

fc = data.require(data.forecast, "reduced")


@st.cache_data(show_spinner=False, max_entries=64)
def scenario(
    stressed: tuple, baseline: tuple | None, exposure: float, cet1: float, rwa: float, pt: float
) -> dict:
    return api.run_user_scenario(list(stressed), api.make_bank(exposure, cet1, rwa, "Hypothetical bank", pt),
                                 "User-defined stressed path", list(baseline) if baseline else None)  # fmt: skip


@st.cache_data(show_spinner=False, max_entries=16)
def fed(exposure: float, cet1: float, rwa: float, pt: float) -> dict:
    return api.run_fed_benchmark(api.make_bank(exposure, cet1, rwa, "Hypothetical bank", pt))


with st.container(border=True):
    st.markdown("**Hypothetical bank**")
    c = st.columns(4)
    exposure = c[0].number_input(
        "Card exposure (USD bn)", 1.0, 1000.0, 100.0, 5.0, key="sl_exposure"
    )
    cet1 = c[1].number_input("Initial CET1 capital (USD bn)", 0.5, 1000.0, 60.0, 1.0, key="sl_cet1")
    rwa = c[2].number_input("Risk-weighted assets (USD bn)", 1.0, 5000.0, 500.0, 10.0, key="sl_rwa")
    pt = c[3].slider(
        "Capital pass-through",
        0.5,
        1.0,
        1.0,
        0.05,
        key="sl_pt",
        help="Share of incremental loss that reduces CET1. 1.0 = no tax shield.",
    )
    if exposure > rwa:
        st.caption("Note: card exposure exceeds RWA. Allowed, but unusual for a diversified bank.")

tab_user, tab_fed = st.tabs(["Custom scenario", "Fed benchmark-inspired sensitivity"])

with tab_user:
    with st.container(border=True):
        st.markdown("**Scenario**")
        c = st.columns([1, 1.3, 1, 1])
        horizon = c[0].slider("Horizon (quarters)", 1, 12, 4, key="sl_horizon")
        shape = c[1].radio("Stressed path", ["constant", "ramp", "custom"], horizontal=True, key="sl_shape",
                           format_func={"constant": "Constant", "ramp": "Ramp to peak", "custom": "Custom"}.get)  # fmt: skip
        start = c[2].number_input(
            "Ramp start rate (% ann.)",
            0.0,
            40.0,
            float(round(fc["forecast"], 2)),
            0.25,
            key="sl_start",
            disabled=shape != "ramp",
        )
        peak = c[3].number_input(
            "Stressed rate / peak (% ann.)",
            0.0,
            40.0,
            8.0,
            0.25,
            key="sl_peak",
            disabled=shape == "custom",
        )
        custom = st.text_input(
            "Custom stressed rates, one per quarter (% annualized, comma-separated)",
            "5, 6.5, 8, 8",
            key="sl_custom",
            disabled=shape != "custom",
        )
        c = st.columns([1.3, 1, 2])
        base_mode = c[0].radio("Baseline", ["forecast", "constant"], key="sl_base",
                               format_func={"forecast": f"Model forecast held constant ({fc['forecast']:.3f}%)", "constant": "Custom constant rate"}.get)  # fmt: skip
        base_rate = c[1].number_input(
            "Baseline rate (% ann.)",
            0.0,
            40.0,
            float(round(fc["forecast"], 2)),
            0.25,
            key="sl_base_rate",
            disabled=base_mode != "constant",
        )
    try:
        stressed = build_path(shape, horizon, start, peak, custom)
    except ValueError as exc:
        st.error(f"Scenario input: {exc}")
        st.stop()
    baseline = None if base_mode == "forecast" else [base_rate] * horizon
    try:
        r = scenario(
            tuple(stressed), tuple(baseline) if baseline else None, exposure, cet1, rwa, pt
        )
    except ValueError as exc:  # engine validation (e.g. inconsistent bank inputs)
        st.error(f"The engine rejected these inputs: {exc}")
        st.stop()
    st.session_state["stress_result"] = r  # exposed for tests and for comparison with the engine
    s = r["summary"]
    k = st.columns(5)
    k[0].metric(
        "Baseline losses",
        f"${s['baseline_loss_bn']:.2f}bn",
        help=f"{int(s['horizon_quarters'])} quarters; cumulative loss rate {s['baseline_cumulative_loss_rate_pct']:.2f}%",
    )
    k[1].metric(
        "Stressed losses",
        f"${s['stressed_loss_bn']:.2f}bn",
        help=f"Cumulative loss rate {s['stressed_cumulative_loss_rate_pct']:.2f}%",
    )
    k[2].metric("Incremental losses", f"${s['incremental_loss_bn']:.2f}bn")
    k[3].metric(
        "Illustrative CET1 ratio",
        f"{s['cet1_ratio_end_pct']:.2f}%",
        f"from {s['cet1_ratio_start_pct']:.2f}%",
        delta_color="off",
    )
    k[4].metric(
        "Capital impact",
        f"{s['impact_end_bps']:.0f} bps",
        help=f"Maximum drawdown {s['impact_max_bps']:.0f} bps; minimum ratio {s['cet1_ratio_min_pct']:.2f}%",
    )
    theme.note(
        f"Horizon {int(s['horizon_quarters'])} quarter(s) from {r['start_quarter']}. Units: {r['units']['money']}; rates {r['units']['annualized_rate']}; impact {r['units']['impact']}."
    )

    q = pd.DataFrame(r["quarters"])
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_bar(
            x=q["quarter"],
            y=q["baseline_loss_bn"],
            name="Baseline losses",
            marker_color=theme.SLATE,
        )
        fig.add_bar(
            x=q["quarter"], y=q["stressed_loss_bn"], name="Stressed losses", marker_color=theme.RUST
        )
        fig.add_scatter(
            x=q["quarter"],
            y=q["cumulative_incremental_loss_bn"],
            name="Cumulative incremental",
            line=dict(color="#1B2430", width=2),
        )
        fig.update_layout(
            barmode="group", title=dict(text="Quarterly card losses", font=dict(size=13))
        )
        theme.chart(theme.layout(fig, 340, "USD bn"))
    with b:
        fig = go.Figure()
        fig.add_scatter(x=["Start", *q["quarter"]], y=[s["cet1_ratio_start_pct"], *q["cet1_ratio_pct"]], name="Illustrative CET1 ratio",
                        line=dict(color=theme.NAVY, width=2.2), mode="lines+markers")  # fmt: skip
        fig.update_layout(
            title=dict(
                text="Illustrative CET1 ratio (incremental losses only)", font=dict(size=13)
            ),
            showlegend=False,
        )
        theme.chart(theme.layout(fig, 340, "Percent of RWA"))
    show = q.rename(columns={"baseline_rate_annualized_pct": "baseline rate (% ann.)", "stressed_rate_annualized_pct": "stressed rate (% ann.)",
                             "baseline_loss_bn": "baseline loss ($bn)", "stressed_loss_bn": "stressed loss ($bn)",
                             "incremental_loss_bn": "incremental loss ($bn)", "cumulative_incremental_loss_bn": "cumulative incremental ($bn)",
                             "cet1_bn": "CET1 ($bn)", "cet1_ratio_pct": "CET1 ratio (%)"})  # fmt: skip
    st.dataframe(show.round(4), hide_index=True, width="stretch")
    with st.expander("Assumptions and limitations", expanded=False):
        st.markdown(f"**{r['label']}**  \n{r['result_type']}")
        st.markdown("**Assumptions**\n" + "\n".join(f"- {x}" for x in r["assumptions"]))
        st.markdown("**Limitations**\n" + "\n".join(f"- {x}" for x in r["limitations"]))
        st.markdown("**Sources**\n" + "\n".join(f"- {x}" for x in r["sources"]))

with tab_fed:
    try:
        fb = fed(exposure, cet1, rwa, pt)
    except Exception as exc:  # e.g. Fed scenario files not ingested
        st.warning("**The Fed 2026 scenario data are not available.** Ingest them, then reload:")
        st.code("uv run capitallens-ingest run", language="bash")
        st.caption(f"Details: {type(exc).__name__}: {str(exc)[:200]}")
        st.stop()
    st.markdown(f"{theme.tag('hypothetical_simulation')} **{fb['label']}**", unsafe_allow_html=True)
    s = fb["summary"]
    k = st.columns(4)
    k[0].metric(
        "Stressed cumulative loss rate",
        f"{s['stressed_cumulative_loss_rate_pct']:.1f}%",
        help=f"{int(s['horizon_quarters'])} quarters",
    )
    k[1].metric("Incremental losses", f"${s['incremental_loss_bn']:.2f}bn")
    k[2].metric(
        "Illustrative CET1 ratio (minimum)",
        f"{s['cet1_ratio_min_pct']:.2f}%",
        f"from {s['cet1_ratio_start_pct']:.2f}%",
        delta_color="off",
    )
    k[3].metric("Capital impact", f"{s['impact_end_bps']:.0f} bps")
    q = pd.DataFrame(fb["quarters"])
    fig = go.Figure()
    fig.add_bar(
        x=q["quarter"],
        y=q["stressed_rate_annualized_pct"],
        name="Fed severely adverse card loss rate (annualized)",
        marker_color=theme.RUST,
    )
    fig.add_scatter(
        x=q["quarter"],
        y=q["baseline_rate_annualized_pct"],
        name="Baseline",
        line=dict(color=theme.SLATE, dash="dot"),
    )
    theme.chart(theme.layout(fig, 320, "Percent, annualized"))
    ref = fb["fed_published_reference"]
    with st.container(border=True):
        st.markdown(
            f"{theme.tag('published_benchmark')} **{ref['label']}**", unsafe_allow_html=True
        )
        c = st.columns(3)
        c[0].metric("Fed aggregate CET1 minimum", f"{ref['cet1_ratio_min_pct']:.1f}%")
        c[1].metric("Fed card losses, 9 quarters", f"${ref['card_losses_9q_bn']:.1f}bn")
        c[2].metric("Fed cumulative card loss rate", f"{ref['cumulative_card_loss_rate_pct']:.1f}%")
        theme.note(ref["comparability"])
    with st.expander("Assumptions and limitations"):
        st.markdown("**Assumptions**\n" + "\n".join(f"- {x}" for x in fb["assumptions"]))
        st.markdown("**Limitations**\n" + "\n".join(f"- {x}" for x in fb["limitations"]))
        st.markdown("**Sources**\n" + "\n".join(f"- {x}" for x in fb["sources"]))
theme.sources(
    "capitallens.stress engine (docs/CAPITAL_SENSITIVITY.md)",
    "Federal Reserve 2026 stress-test scenario results (published aggregates)",
)
