"""Session handling for the AI Risk Analyst page.

Rules:
* Gemini is called only from an explicit form submission, never on page load or rerun.
* A question already answered in this session is shown again, not re-sent, unless the user
  ticks "ask again". An interrupted request is reported, never retried automatically.
* One shared ``RequestLimiter`` per server process keeps the free-tier pacing and request cap.
  It holds counters only, no credentials. The API key is read from settings per request.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

import streamlit as st

from capitallens.agent.schemas import AgentReport

HISTORY, INFLIGHT, RUNNER, KEY_OVERRIDE = (
    "analyst_history",
    "analyst_inflight",
    "_analyst_runner",
    "_analyst_key_ok",
)

SUGGESTED = [
    "How have US credit card charge-off rates evolved since 1991, and where are they now?",
    "Is delinquency a leading indicator of credit card charge-offs?",
    "Compare credit card losses in the 2008 financial crisis with COVID-19.",
    "What is the latest forecast for next quarter's charge-off rate, and how reliable is the model?",
    "Does XGBoost beat Ridge regression, and is the improvement significant?",
    "For a hypothetical bank with $80bn of card loans, $45bn CET1 and $400bn RWA, what happens to CET1 if charge-offs rise to 8%?",
    "What would the Fed's 2026 severely adverse card loss path mean for a hypothetical bank's capital ratio?",
    "What are the main limitations of the capital sensitivity results?",
]  # fmt: skip


@st.cache_resource(show_spinner=False)
def shared_limiter():
    from capitallens.agent.llm import RequestLimiter
    from capitallens.config.settings import Settings

    s = Settings()
    return RequestLimiter(rpm=s.gemini_rpm, tpm=s.gemini_tpm, max_requests=s.gemini_max_requests)


def key_configured() -> bool:
    if KEY_OVERRIDE in st.session_state:  # tests only
        return bool(st.session_state[KEY_OVERRIDE])
    from capitallens.config.settings import Settings

    k = Settings().gemini_api_key
    return bool(k and k.get_secret_value())


def live_runner(question: str) -> AgentReport:
    from capitallens.agent.service import ask, gemini_from_settings
    from capitallens.config.settings import Settings

    s = Settings()
    return ask(question, llm=gemini_from_settings(s, limiter=shared_limiter()), settings=s)


def runner() -> Callable[[str], AgentReport]:
    return st.session_state.get(RUNNER, live_runner)  # tests inject an offline runner


def init() -> None:
    st.session_state.setdefault(HISTORY, [])
    st.session_state.setdefault(INFLIGHT, None)


def previous(question: str) -> dict | None:
    q = question.strip().lower()
    return next(
        (h for h in reversed(st.session_state[HISTORY]) if h["question"].strip().lower() == q), None
    )


def outcome(report: AgentReport) -> str:
    """refused | verified | incomplete | failed (the four states the page distinguishes)."""
    if report.unsupported and report.verification.status in ("verified", "not_applicable"):
        return "refused"
    return (
        report.verification.status if report.verification.status != "not_applicable" else "refused"
    )


def classify_error(report: AgentReport) -> str | None:
    text = " ".join(report.workflow_errors + report.verification.issues)
    if "QuotaStop" in text or "quota" in text.lower() or "429" in text:
        return "quota"
    if "authentication" in text.lower() or " 401" in text or " 403" in text:
        return "auth"
    if report.workflow_errors:
        return "api"
    return None


def submit(question: str) -> dict[str, Any]:
    """Run one question through the agent and store the result. Exceptions become records."""
    rid = uuid.uuid4().hex[:8]
    st.session_state[INFLIGHT] = {"id": rid, "question": question, "started": time.time()}
    t0 = time.perf_counter()
    record: dict[str, Any] = {"id": rid, "question": question, "report": None, "error": None}
    try:
        record["report"] = runner()(question)
    except Exception as exc:  # shown to the user without request content or secrets
        from capitallens.agent.service import AgentNotConfiguredError

        record["error"] = (
            "missing_key" if isinstance(exc, AgentNotConfiguredError) else type(exc).__name__
        )
    record["seconds"] = round(time.perf_counter() - t0, 1)
    st.session_state[HISTORY].append(record)
    st.session_state[INFLIGHT] = None
    return record
