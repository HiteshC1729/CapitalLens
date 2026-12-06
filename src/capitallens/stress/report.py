"""Scenario results table and charts -> reports/stress/ (gitignored)."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from capitallens.config.settings import Settings
from capitallens.stress import api


def build() -> pd.DataFrame:
    out = Settings().project_root / "reports" / "stress"
    out.mkdir(parents=True, exist_ok=True)
    results = api.run_example_scenarios()
    results["forecast_baseline"] = api.run_baseline()
    rows = [{"scenario": k, "mode": r["mode"], **r["summary"]} for k, r in results.items()]
    table = pd.DataFrame(rows)
    table.to_csv(out / "scenario_summary.csv", index=False)
    (out / "scenario_results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Stressed annualized charge-off rate (%)", "Illustrative CET1 ratio (%)"),
    )
    for k, r in results.items():
        if r["mode"] == "forecast_baseline":
            continue
        q = [row["quarter"] for row in r["quarters"]]
        fig.add_trace(
            go.Scatter(
                x=q,
                y=[row["stressed_rate_annualized_pct"] for row in r["quarters"]],
                name=k,
                legendgroup=k,
            ),
            1,
            1,
        )
        fig.add_trace(
            go.Scatter(
                x=q,
                y=[row["cet1_ratio_pct"] for row in r["quarters"]],
                name=k,
                legendgroup=k,
                showlegend=False,
            ),
            1,
            2,
        )
    fig.update_layout(
        height=430,
        title="Hypothetical Bank A: illustrative capital sensitivity. NOT A REGULATORY STRESS TEST",
    )
    fig.write_html(out / "scenarios.html", include_plotlyjs="directory")

    s = table[table["mode"] != "forecast_baseline"]
    fig = go.Figure(
        go.Bar(
            x=s["scenario"],
            y=s["impact_end_bps"],
            text=s["impact_end_bps"].round(0),
            textposition="outside",
        )
    )
    fig.update_layout(
        height=380,
        title="CET1 ratio impact at horizon end (bps). Hypothetical bank, card losses only",
        yaxis_title="bps",
    )
    fig.write_html(out / "impact_bps.html", include_plotlyjs="directory")
    return table


if __name__ == "__main__":
    print(build().round(3).to_string(index=False))
