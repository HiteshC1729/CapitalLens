"""Controlled, typed tools. Each wraps existing analytical code; no calculation is done here.

The agent can call only these functions. There is no shell, SQL, filesystem or code tool.
Inputs are validated by pydantic models; outputs are ``ToolResult`` objects.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from capitallens.agent.schemas import EvidenceKind, ToolResult
from capitallens.models import backtest as bt
from capitallens.models import train
from capitallens.research import analysis as an
from capitallens.stress import api as stress_api
from capitallens.stress import engine as eng
from capitallens.stress import modes

FED_DATA = "Board of Governors of the Federal Reserve System: Charge-Off and Delinquency Rates (CHGDEL), H.15, 2026 stress-test historical file"
QUARTER = re.compile(r"^(19|20)\d{2}Q[1-4]$")
OBS_LIMIT = "Latest-revised Federal Reserve data (revision bias not removed). Correlations are descriptive, not causal."
MODEL_LIMIT = (
    "Retrospective backtest on latest-revised data. Over the full evaluation (92 one-quarter-ahead "
    "forecasts) no improvement over naive persistence is statistically significant (|DM| < 2). "
    "Some short sub-periods (8-18 forecasts) show |DM| > 2; samples that small are not treated as "
    "reliable evidence."
)


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_In):
    pass


class TrendArgs(_In):
    start_quarter: str = Field(default="1991Q1", description="First quarter, e.g. 2007Q1")
    end_quarter: str | None = Field(
        default=None, description="Last quarter, e.g. 2011Q4 (default: latest)"
    )

    @field_validator("start_quarter", "end_quarter")
    @classmethod
    def _q(cls, v: str | None) -> str | None:
        if v is not None and not QUARTER.match(v):
            raise ValueError("quarter must look like 2009Q4")
        return v


class MacroArgs(_In):
    differenced: bool = Field(
        default=True, description="True: quarterly changes (recommended); False: levels"
    )
    max_lag: int = Field(default=8, ge=0, le=8)


class LeadArgs(_In):
    max_lag: int = Field(default=4, ge=1, le=4)


class RecentArgs(_In):
    quarters: int = Field(default=8, ge=4, le=16)


class ConfigArgs(_In):
    config: Literal["reduced", "full", "scenario"] = "reduced"


class ForecastArgs(_In):
    config: Literal["reduced", "full"] = Field(
        default="reduced", description="reduced = headline model"
    )


class BankArgs(_In):
    card_exposure_bn: float = Field(
        default=100.0, gt=0, le=1000, description="Hypothetical card exposure, USD bn"
    )
    cet1_bn: float = Field(
        default=60.0, gt=0, le=1000, description="Hypothetical CET1 capital, USD bn"
    )
    rwa_bn: float = Field(
        default=500.0, gt=0, le=5000, description="Hypothetical risk-weighted assets, USD bn"
    )
    capital_pass_through: float = Field(
        default=1.0, gt=0, le=1.0, description="Share of incremental loss hitting CET1"
    )


class ScenarioArgs(BankArgs):
    stressed_annualized_pct: list[float] = Field(
        min_length=1, max_length=12, description="Annualized charge-off rates (%) by quarter"
    )
    description: str = Field(default="User-defined stressed charge-off path", max_length=200)
    baseline_annualized_pct: list[float] | None = Field(default=None, max_length=12)


class MethodArgs(_In):
    topic: Literal[
        "data_sources", "forecasting", "capital_sensitivity", "fed_benchmark", "limitations"
    ]


def _clean(obj: Any) -> Any:
    """JSON-safe: NaN -> None, numpy/pandas scalars -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, str):
        obj = obj.item()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _records(df: pd.DataFrame, digits: int = 4) -> list[dict]:
    return _clean(df.round(digits).to_dict(orient="records"))


def _bank(a: BankArgs) -> eng.BankInputs:
    return stress_api.make_bank(
        a.card_exposure_bn,
        a.cet1_bn,
        a.rwa_bn,
        "Hypothetical bank (agent inputs)",
        a.capital_pass_through,
    )


# ----- tool implementations: each returns (data, meta) -----
def credit_trends(a: TrendArgs) -> tuple[dict, dict]:
    p = an.load_panel()[["cc_nco_rate", "cc_delinquency_rate"]].dropna()
    end = a.end_quarter or p.index[-1]
    w = p.loc[a.start_quarter : end]
    if len(w) < 2:
        raise ValueError(
            f"no data between {a.start_quarter} and {end}; data cover {p.index[0]}-{p.index[-1]}"
        )
    stats = {}
    for c in w.columns:
        s = w[c]
        stats[c] = {"start": s.iloc[0], "end": s.iloc[-1], "change_pp": s.iloc[-1] - s.iloc[0], "mean": s.mean(),
                    "min": s.min(), "min_quarter": s.idxmin(), "max": s.max(), "max_quarter": s.idxmax()}  # fmt: skip
    rows = w.reset_index().rename(
        columns={"cc_nco_rate": "nco_rate", "cc_delinquency_rate": "delinquency_rate"}
    )
    step = max(1, len(rows) // 40)
    return (
        {"stats": _clean({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in d.items()} for k, d in stats.items()}),
         "rows": _records(rows.iloc[::step]), "rows_sampling": f"every {step} quarter(s)"},
        {"period": f"{w.index[0]}-{w.index[-1]}", "units": {"rates": "percent (charge-offs annualized)", "change_pp": "percentage points"}},
    )  # fmt: skip


def crisis_comparison(_: NoArgs) -> tuple[dict, dict]:
    e = an.episode_summary(an.load_panel())
    return ({"episodes": _records(e, 2), "windows_note": "episode windows fixed in advance"},
            {"period": "1991Q1-2024Q4", "units": {"rates": "percent", "rise_pp/change_pp": "percentage points"}})  # fmt: skip


def macro_relationships(a: MacroArgs) -> tuple[dict, dict]:
    d = an.lagged_correlations(
        an.load_panel(), differenced=a.differenced, lags=range(0, a.max_lag + 1)
    )
    best = d.loc[d.groupby("variable")["corr"].apply(lambda s: s.abs().idxmax())]
    return ({"measure": "quarterly changes" if a.differenced else "levels",
             "best_lag_by_variable": _records(best, 3),
             "definition": "corr(charge-off rate at t, variable at t-lag); lag in quarters; positive lag = variable leads"},
            {"period": "1991Q1-2026Q3 (macro to 2025Q4)", "units": {"corr": "Pearson correlation", "lag_quarters": "quarters"}})  # fmt: skip


def delinquency_leading_indicator(a: LeadArgs) -> tuple[dict, dict]:
    from dataclasses import asdict

    tests = [asdict(t) for t in an.delinquency_lead_test(an.load_panel(), max_lag=a.max_lag)]
    return ({"tests": _clean([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()} for t in tests]),
             "design": "OLS of quarterly change in charge-offs on its own lag, with and without lagged change in delinquency; in-sample"},
            {"period": "1991Q1-2026Q3", "units": {"r2": "share of variance", "dq_coef": "pp of charge-off change per pp of delinquency change"},
             "limitations": ["In-sample association; not causal and not an out-of-sample test."]})  # fmt: skip


def recent_credit_performance(a: RecentArgs) -> tuple[dict, dict]:
    r = an.recent_performance(an.load_panel(), a.quarters).reset_index()
    return ({"rows": _records(r, 3)}, {"period": f"{r['quarter'].iloc[0]}-{r['quarter'].iloc[-1]}",
            "units": {"rates": "percent", "nco_yoy_change_pp": "percentage points vs four quarters earlier"},
            "limitations": ["Unemployment ends at 2025Q4 in the Fed historical file."]})  # fmt: skip


def model_performance(a: ConfigArgs) -> tuple[dict, dict]:
    reg = train.load_registry()
    meta = reg["configs"][a.config]
    m = pd.read_csv(train._root() / train.EVAL_DIR / "metrics.csv")
    m = m[(m["window"] == "common") & (m["config"] == a.config)]
    cols = ["period", "model", "n", "mae", "rmse", "rmse_vs_naive", "dm_stat_vs_naive"]
    return ({"config": a.config, "selected_model": meta["selected_model"], "status": meta["status"],
             "selected_estimator": meta["selected_estimator"], "metrics": _records(m[cols], 3),
             "evaluation": f"expanding window, one-quarter-ahead, origins {reg['eval_start_origin']}-{reg['common_eval_end_origin']}"},
            {"period": "targets 2003Q2-2026Q1", "units": {"mae/rmse": "percentage points of charge-off rate", "rmse_vs_naive": "ratio; below 1 is better", "dm_stat_vs_naive": "Diebold-Mariano; |stat| < 2 not significant"},
             "limitations": [MODEL_LIMIT]})  # fmt: skip


def latest_forecast(a: ForecastArgs) -> tuple[dict, dict]:
    f = stress_api.get_forecast(a.config)
    return (_clean(f), {"period": f"origin {f['origin_quarter']}, target {f['target_quarter']}",
            "units": {"forecast/band": "percent, annualized charge-off rate"}, "limitations": [f["label"], MODEL_LIMIT]})  # fmt: skip


def _stress_meta(r: dict) -> dict:
    return {"period": f"from {r['start_quarter']}, {int(r['summary']['horizon_quarters'])} quarter(s)", "units": r["units"],
            "assumptions": r["assumptions"], "limitations": [r["label"], r["result_type"], *r["limitations"]], "sources": r["sources"]}  # fmt: skip


def _slim(r: dict) -> dict:
    keep = ("mode", "label", "result_type", "start_quarter", "summary", "quarters", "bank")
    return _clean(
        {k: r[k] for k in keep}
        | (
            {"fed_published_reference": r["fed_published_reference"]}
            if "fed_published_reference" in r
            else {}
        )
    )


def capital_baseline(a: BankArgs) -> tuple[dict, dict]:
    r = stress_api.run_baseline(_bank(a))
    return _slim(r), _stress_meta(r)


def custom_stress_scenario(a: ScenarioArgs) -> tuple[dict, dict]:
    r = stress_api.run_user_scenario(
        a.stressed_annualized_pct, _bank(a), a.description, a.baseline_annualized_pct
    )
    return _slim(r), _stress_meta(r)


def fed_benchmark_sensitivity(a: BankArgs) -> tuple[dict, dict]:
    r = stress_api.run_fed_benchmark(_bank(a))
    return _slim(r), _stress_meta(r)


METHODOLOGY = {
    "data_sources": ["Federal Reserve Board only: CHGDEL (card charge-off and delinquency rates, 1985/1991-2026Q3), H.15 (prime rate), 2026 stress-test files (historical macro to 2025Q4 and scenarios).",
                     "FRED, ALFRED, BLS, BEA, Philadelphia Fed real-time data, NY Fed and FFIEC are not used."],
    "forecasting": ["Target: next quarter's annualized card net charge-off rate (all commercial banks, SA).",
                    "Expanding-window backtest from 2003Q1; scaling and Ridge penalty fitted on training rows only.",
                    "Headline model: Ridge on 7 credit and prime-rate features (reduced). Macro-only scenario model rejected (worse than naive).",
                    bt.LABEL, MODEL_LIMIT],
    "capital_sensitivity": [*eng.BASE_ASSUMPTIONS, *eng.LIMITATIONS],
    "fed_benchmark": [modes.FED_LABEL, "Fed rates are quarterly loss rates for 32 large banks; converted x4 to annualized.",
                      "Fed published capital ratios are shown separately and never mixed with our calculation."],
    "limitations": [bt.LABEL, MODEL_LIMIT, *eng.LIMITATIONS,
                    "No borrower-level, age, income, credit-score, regional or bank-specific data."],
}  # fmt: skip


def methodology(a: MethodArgs) -> tuple[dict, dict]:
    return {"topic": a.topic, "points": METHODOLOGY[a.topic]}, {"period": None}


def data_coverage(_: NoArgs) -> tuple[dict, dict]:
    return ({"available": ["US credit card net charge-off rate, all commercial banks, quarterly 1985Q1-2026Q3",
                           "US credit card delinquency rate, quarterly 1991Q1-2026Q3",
                           "Bank prime loan rate, daily 1955-2026",
                           "Fed-published unemployment, real GDP growth, real disposable income growth, CPI inflation, quarterly to 2025Q4",
                           "Fed 2026 stress-test scenarios and aggregate nine-quarter card loss path (32 banks)"],
             "not_available": ["borrower-level or account-level data", "age groups or generations (e.g. Gen Z)",
                               "income, credit score, race, gender or regional breakdowns",
                               "bank-specific card portfolios or bank-specific capital forecasts",
                               "real-time data vintages (no point-in-time dataset)"]},
            {"period": "1985Q1-2026Q3"})  # fmt: skip


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[Any], tuple[dict, dict]]
    kind: EvidenceKind
    sources: tuple[str, ...]


TOOLS: dict[str, ToolSpec] = {
    t.name: t
    for t in [
        ToolSpec("credit_trends", "Charge-off and delinquency rate statistics and values over a quarter range.", TrendArgs, credit_trends, "observation", (FED_DATA,)),
        ToolSpec("crisis_comparison", "Charge-off, delinquency, unemployment and prime-rate behaviour in the early-1990s, dot-com, 2008 crisis, COVID and 2022-24 tightening episodes.", NoArgs, crisis_comparison, "observation", (FED_DATA,)),
        ToolSpec("macro_relationships", "Lagged correlations between the charge-off rate and delinquency, unemployment, GDP, income, inflation and prime rate.", MacroArgs, macro_relationships, "observation", (FED_DATA,)),
        ToolSpec("delinquency_leading_indicator", "Tests whether lagged delinquency changes explain charge-off changes beyond charge-offs' own history.", LeadArgs, delinquency_leading_indicator, "observation", (FED_DATA,)),
        ToolSpec("recent_credit_performance", "Most recent quarters of charge-offs, delinquency, unemployment and prime rate with year-on-year change.", RecentArgs, recent_credit_performance, "observation", (FED_DATA,)),
        ToolSpec("model_performance", "Backtest metrics (MAE, RMSE, ratio to naive, Diebold-Mariano) by period for a model configuration.", ConfigArgs, model_performance, "model_evaluation", ("CapitalLens backtest on Federal Reserve data",)),
        ToolSpec("latest_forecast", "Next-quarter charge-off rate forecast from the selected validated model, with an empirical error band.", ForecastArgs, latest_forecast, "forecast", ("CapitalLens model on Federal Reserve CHGDEL/H.15 data",)),
        ToolSpec("capital_baseline", "Expected one-quarter card losses for a hypothetical bank at the model forecast (no capital impact).", BankArgs, capital_baseline, "hypothetical_simulation", ()),
        ToolSpec("custom_stress_scenario", "Illustrative CET1 sensitivity of a hypothetical bank to a user-defined path of annualized charge-off rates.", ScenarioArgs, custom_stress_scenario, "hypothetical_simulation", ()),
        ToolSpec("fed_benchmark_sensitivity", "Benchmark-inspired illustrative sensitivity using the Fed's published 2026 severely adverse card loss rates, plus the Fed's published aggregate figures.", BankArgs, fed_benchmark_sensitivity, "hypothetical_simulation", ()),
        ToolSpec("methodology", "Methodology, assumptions and limitations by topic.", MethodArgs, methodology, "methodology", ("CapitalLens documentation",)),
        ToolSpec("data_coverage", "What data are and are not available. Use before answering questions about groups, borrowers, regions or specific banks.", NoArgs, data_coverage, "methodology", ("CapitalLens data inventory",)),
    ]
}  # fmt: skip


def execute(name: str, arguments: dict[str, Any] | None, call_id: str) -> ToolResult:
    """Run one tool. Never raises: invalid inputs, unknown tools and failures become ok=False."""
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(call_id=call_id, tool=name, ok=False, error=f"unknown tool {name!r}")
    try:
        args = spec.args.model_validate(arguments or {})
    except ValidationError as exc:
        msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return ToolResult(call_id=call_id, tool=name, ok=False, error=f"invalid arguments: {msg}")
    try:
        data, meta = spec.fn(args)
    except Exception as exc:  # tool failure is reported, not raised
        return ToolResult(
            call_id=call_id, tool=name, ok=False, error=f"{type(exc).__name__}: {exc}"[:500]
        )
    return ToolResult(
        call_id=call_id, tool=name, ok=True, evidence_kind=spec.kind, data=data,
        sources=list(meta.get("sources") or spec.sources), period=meta.get("period"),
        units=meta.get("units", {}), assumptions=meta.get("assumptions", []), limitations=meta.get("limitations", []),
    )  # fmt: skip


def declarations() -> list[dict]:
    """JSON-schema tool declarations for the LLM (no data, no secrets)."""
    out = []
    for t in TOOLS.values():
        schema = t.args.model_json_schema()
        schema.pop("title", None)
        for p in schema.get("properties", {}).values():
            p.pop("title", None)
        out.append({"name": t.name, "description": t.description, "parameters": schema})
    return out
