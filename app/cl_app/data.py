"""Cached access to project artifacts. Every value comes from existing src/ functions or files.

Loaders raise ``ArtifactMissing`` with the command that rebuilds the artifact. Pages call
``require(loader, ...)``, which shows that instruction and stops the page instead of crashing.
Nothing here caches credentials or calls an external API.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from capitallens.config.settings import find_project_root

ROOT = find_project_root()
BUILD = "uv run capitallens-process build"
RESEARCH = "uv run capitallens-model research"
TRAIN = "uv run capitallens-model train"


class ArtifactMissing(RuntimeError):
    def __init__(self, what: str, command: str, cause: Exception | None = None):
        super().__init__(what)
        self.what, self.command, self.cause = what, command, cause


def _guard(what: str, command: str, fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except ArtifactMissing:
        raise
    except Exception as exc:  # missing file, missing table, unreadable artifact
        raise ArtifactMissing(what, command, exc) from exc


def require(loader: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return loader(*args, **kwargs)
    except ArtifactMissing as exc:
        st.warning(f"**{exc.what} is not available.** Build it locally, then reload this page:")
        st.code(exc.command, language="bash")
        if exc.cause is not None:
            st.caption(f"Details: {type(exc.cause).__name__}: {str(exc.cause)[:200]}")
        st.stop()


# ----- research (Federal Reserve data, processed locally) -----
@st.cache_data(show_spinner=False)
def panel() -> pd.DataFrame:
    from capitallens.research import analysis as an

    return _guard("The quarterly research panel", BUILD, an.load_panel)


def dates(index: pd.Index) -> pd.DatetimeIndex:
    from capitallens.research import analysis as an

    return an.to_dates(index)


@st.cache_data(show_spinner=False)
def descriptive() -> pd.DataFrame:
    from capitallens.research import analysis as an

    return _guard("Descriptive statistics", BUILD, lambda: an.descriptive_stats(panel()))


@st.cache_data(show_spinner=False)
def episodes() -> pd.DataFrame:
    from capitallens.research import analysis as an

    return _guard("Episode summary", BUILD, lambda: an.episode_summary(panel()))


@st.cache_data(show_spinner=False)
def lagged(differenced: bool) -> pd.DataFrame:
    from capitallens.research import analysis as an

    return _guard("Lagged correlations", BUILD,
                  lambda: an.lagged_correlations(panel(), differenced=differenced, lags=range(0, 9)))  # fmt: skip


@st.cache_data(show_spinner=False)
def lead_tests() -> pd.DataFrame:
    from dataclasses import asdict

    from capitallens.research import analysis as an

    return _guard("Delinquency lead test", BUILD,
                  lambda: pd.DataFrame([asdict(t) for t in an.delinquency_lead_test(panel(), max_lag=4)]))  # fmt: skip


@st.cache_data(show_spinner=False)
def recent(quarters: int = 12) -> pd.DataFrame:
    from capitallens.research import analysis as an

    return _guard("Recent performance", BUILD, lambda: an.recent_performance(panel(), quarters))


@st.cache_data(show_spinner=False)
def findings() -> dict:
    path = ROOT / "reports" / "research" / "findings.json"
    return _guard("Research findings (reports/research/findings.json)", RESEARCH,
                  lambda: json.loads(path.read_text()))  # fmt: skip


# ----- models -----
@st.cache_data(show_spinner=False)
def registry() -> dict:
    from capitallens.models import train

    return _guard("The model registry (models/registry.json)", TRAIN, train.load_registry)


@st.cache_data(show_spinner=False)
def forecast(config: str = "reduced") -> dict:
    from capitallens.stress import api

    return _guard(f"The {config} forecast", TRAIN, lambda: api.get_forecast(config))


def _eval_dir() -> Path:
    from capitallens.models import train

    return train._root() / train.EVAL_DIR


@st.cache_data(show_spinner=False)
def metrics() -> pd.DataFrame:
    return _guard("Backtest metrics (reports/model_evaluation/metrics.csv)", TRAIN,
                  lambda: pd.read_csv(_eval_dir() / "metrics.csv"))  # fmt: skip


@st.cache_data(show_spinner=False)
def predictions() -> pd.DataFrame:
    return _guard("Backtest predictions", TRAIN,
                  lambda: pd.read_parquet(_eval_dir() / "backtest_predictions.parquet"))  # fmt: skip


# ----- agent catalogue and documentation (offline) -----
@st.cache_data(show_spinner=False)
def data_coverage() -> dict:
    from capitallens.agent import tools as T

    return T.execute("data_coverage", {}, "ui").data


def methodology() -> dict[str, list[str]]:
    from capitallens.agent import tools as T

    return T.METHODOLOGY


def doc(name: str) -> str | None:
    path = ROOT / "docs" / name
    return path.read_text() if path.exists() else None


@st.cache_data(show_spinner=False, ttl=60)
def eval_runs() -> dict[str, list[dict]]:
    """Raw live-evaluation records, if present locally (gitignored)."""
    out: dict[str, list[dict]] = {}
    base = ROOT / "reports" / "agent" / "eval"
    if not base.exists():
        return out
    for run in sorted(p for p in base.iterdir() if p.is_dir()):
        rows = []
        for f in sorted(run.glob("[0-9][0-9]_*.json")):
            r = json.loads(f.read_text())
            rep = r.get("report") or {}
            v = rep.get("verification") or {}
            checks = [c for cs in (r.get("grades") or {}).values() for c in cs]
            rows.append({
                "question": r["id"], "category": r["category"], "model": r.get("model"),
                "status": v.get("status", "no report"), "unsupported": rep.get("unsupported"),
                "claims matched": f"{sum(c['matched'] for c in v.get('checked_claims', []))}/{len(v.get('checked_claims', []))}",
                "checks passed": f"{sum(c['pass'] for c in checks)}/{len(checks)}",
                "LLM errors": len(r.get("graph_errors") or []), "wall clock s": r.get("wall_clock_s"),
            })  # fmt: skip
        out[run.name] = rows
    return out
