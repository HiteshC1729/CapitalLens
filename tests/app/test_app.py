"""Streamlit smoke and behaviour tests (offline; the agent is mocked, Gemini is never called)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from capitallens.agent.schemas import AgentReport, ClaimCheck, Finding, NumericClaim, Verification  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
VIEWS = REPO / "app" / "views"
pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (REPO / "models" / "registry.json").exists(), reason="run capitallens-model train"
    ),
]
PAGES = ["overview", "research", "models", "stress_lab", "analyst", "governance"]


def page(name: str, **state) -> AppTest:
    at = AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def texts(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [m.value for m in at.caption]
    for kind in ("success", "info", "warning", "error"):
        parts += [str(e.value) for e in getattr(at, kind)]
    return "\n".join(parts)


@pytest.mark.parametrize("name", PAGES)
def test_every_page_renders_without_exceptions(name):
    at = page(name, _analyst_key_ok=False)
    assert not at.exception, at.exception
    assert at.title and at.title[0].value


def test_entry_point_renders_the_default_page():
    at = AppTest.from_file(str(REPO / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Market Overview"


@pytest.mark.parametrize("name", PAGES)
def test_navigation_reaches_every_page(name):
    at = AppTest.from_file(str(REPO / "app" / "streamlit_app.py"), default_timeout=60)
    at.session_state["_analyst_key_ok"] = False
    at.run()
    at.switch_page(f"views/{name}.py").run()
    assert not at.exception, at.exception


def test_overview_figures_come_from_artifacts():
    from capitallens.stress import api

    at = page("overview")
    fc = api.get_forecast("reduced")
    body = texts(at)
    assert f"{fc['forecast']:.2f}%" in body and fc["target_quarter"] in body


def test_stress_lab_matches_the_engine_for_user_inputs():
    from capitallens.stress import api

    at = AppTest.from_file(str(VIEWS / "stress_lab.py"), default_timeout=60).run()
    at.number_input(key="sl_exposure").set_value(80.0)
    at.number_input(key="sl_cet1").set_value(45.0)
    at.number_input(key="sl_rwa").set_value(400.0)
    at.slider(key="sl_horizon").set_value(3)
    at.radio(key="sl_shape").set_value("custom")
    at.run()
    at.text_input(key="sl_custom").set_value("6, 7, 8").run()
    assert not at.exception
    got = at.session_state["stress_result"]["summary"]
    want = api.run_user_scenario([6.0, 7.0, 8.0], api.make_bank(80, 45, 400, "Hypothetical bank", 1.0),
                                 "User-defined stressed path")["summary"]  # fmt: skip
    assert got == want
    shown = {}
    for m in at.metric:  # the custom-scenario tab renders first; the Fed tab reuses labels
        shown.setdefault(m.label, m.value)
    assert shown["Capital impact"] == f"{want['impact_end_bps']:.0f} bps"
    assert shown["Illustrative CET1 ratio"] == f"{want['cet1_ratio_end_pct']:.2f}%"


def test_stress_lab_rejects_bad_custom_path_with_a_message():
    at = AppTest.from_file(str(VIEWS / "stress_lab.py"), default_timeout=60).run()
    at.radio(key="sl_shape").set_value("custom").run()
    at.text_input(key="sl_custom").set_value("5, 6").run()
    assert not at.exception and any("enter exactly 4" in e.value for e in at.error)


def test_missing_artifacts_show_rebuild_instructions(monkeypatch):
    import streamlit as st

    from capitallens.research import analysis as an

    def missing():
        raise FileNotFoundError("data/processed/capitallens.duckdb")

    monkeypatch.setattr(an, "load_panel", missing)
    st.cache_data.clear()
    try:
        at = page("overview")
        assert not at.exception
        assert any("not available" in w.value for w in at.warning)
        assert any("capitallens-process build" in c.value for c in at.code)
    finally:
        monkeypatch.undo()
        st.cache_data.clear()


# ----- AI Risk Analyst (mocked) -----
def fake_report(status="verified", unsupported=False, workflow_errors=()):
    claim = NumericClaim(value=3.595, unit="percent", call_id="c1", path="forecast")
    return AgentReport(
        question="q", model="mock", executive_summary="Forecast 3.595% for 2026Q4.",
        key_findings=[Finding(statement="Forecast 3.595% for 2026Q4.", kind="forecast", evidence=[claim])],
        supporting_evidence=[ClaimCheck(finding_index=0, claim=claim, actual=3.595, matched=True)],
        sources=["CapitalLens model"], periods=["latest_forecast: origin 2026Q3, target 2026Q4"], methodology_and_assumptions=[],
        limitations=["Retrospective."], unsupported=unsupported, unsupported_reason="no age data" if unsupported else None,
        tool_trace=[], verification=Verification(status=status), workflow_errors=list(workflow_errors),
    )  # fmt: skip


class Counter:
    def __init__(self, result):
        self.calls, self.result = 0, result

    def __call__(self, question):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def ask(at: AppTest, question: str, again: bool = False) -> AppTest:
    at.text_area(key="an_q").set_value(question)
    at.checkbox(key="an_again").set_value(again)
    at.button[0].click()
    return at.run()


def test_analyst_page_load_never_calls_the_agent():
    r = Counter(fake_report())
    at = page("analyst", _analyst_key_ok=True, _analyst_runner=r)
    at.run()
    assert r.calls == 0 and not at.exception


def test_analyst_shows_verified_answer_and_does_not_repeat_calls():
    r = Counter(fake_report())
    at = page("analyst", _analyst_key_ok=True, _analyst_runner=r)
    at = ask(at, "What is the latest forecast?")
    assert r.calls == 1 and not at.exception
    assert any("Verified" in s.value for s in at.success)
    at = ask(at, "What is the latest forecast?")  # same question: served from the session
    assert r.calls == 1 and any("Already answered" in i.value for i in at.info)
    at = ask(at, "What is the latest forecast?", again=True)
    assert r.calls == 2


@pytest.mark.parametrize(
    "report,kind,text",
    [(fake_report("incomplete", workflow_errors=["LLM planning failed: ClientError 400"]), "warning", "Incomplete"),
     (fake_report("failed"), "error", "Failed verification"),
     (fake_report("verified", unsupported=True), "info", "Refused"),
     (fake_report("failed", workflow_errors=["LLM planning failed: QuotaStop daily quota exhausted"]), "warning", "quota")],
)  # fmt: skip
def test_analyst_distinguishes_outcomes(report, kind, text):
    at = ask(page("analyst", _analyst_key_ok=True, _analyst_runner=Counter(report)), "q?")
    assert not at.exception
    assert any(text in e.value for e in getattr(at, kind)), [e.value for e in getattr(at, kind)]


def test_analyst_handles_agent_exceptions_without_leaking_details():
    at = ask(
        page(
            "analyst",
            _analyst_key_ok=True,
            _analyst_runner=Counter(ConnectionError("secret-ish detail")),
        ),
        "q?",
    )
    assert not at.exception
    errs = " ".join(e.value for e in at.error)
    assert "ConnectionError" in errs and "secret-ish" not in errs


def test_analyst_without_key_disables_submission():
    r = Counter(fake_report())
    at = page("analyst", _analyst_key_ok=False, _analyst_runner=r)
    assert any("not configured" in w.value for w in at.warning)
    assert at.button[0].disabled and r.calls == 0
