"""Agent workflow with a scripted LLM (no network) and the real deterministic tools."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from capitallens.agent import tools as T
from capitallens.agent.evaluation import QUESTIONS, grade
from capitallens.agent.graph import UNSUPPORTED
from capitallens.agent.llm import GeminiLLM, QuotaStop, RequestLimiter, ScriptedLLM, ToolCall
from capitallens.agent.schemas import AnswerDraft, Finding, NumericClaim
from capitallens.agent.service import AgentNotConfiguredError, ask, gemini_from_settings
from capitallens.agent.verify import resolve, text_numbers, verify
from capitallens.config.settings import Settings

REPO = Path(__file__).resolve().parents[2]
pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (REPO / "models" / "registry.json").exists(), reason="run capitallens-model train"
    ),
]


def settings(**kw) -> Settings:
    return Settings(gemini_api_key=None, **kw)


def forecast_draft(
    evidence: list[dict], value_shift: float = 0.0, kind: str = "forecast", extra: str = ""
) -> AnswerDraft:
    fc = next(e for e in evidence if e["tool"] == "latest_forecast")
    mp = next((e for e in evidence if e["tool"] == "model_performance"), None)
    v = round(fc["data"]["forecast"], 2) + value_shift
    findings = [Finding(statement=f"The model forecasts {v:.2f}% for {fc['data']['target_quarter']}.{extra}", kind=kind,
                        evidence=[NumericClaim(value=v, unit="percent", call_id=fc["call_id"], path="forecast")])]  # fmt: skip
    if mp:
        i = next(
            i
            for i, m in enumerate(mp["data"]["metrics"])
            if m["period"] == "all" and m["model"] == "ridge"
        )
        r = mp["data"]["metrics"][i]["rmse_vs_naive"]
        findings.append(Finding(statement=f"Ridge RMSE is {r} times naive; the gain is not statistically significant.", kind="model_evaluation",
                                evidence=[NumericClaim(value=r, unit="ratio", call_id=mp["call_id"], path=f"metrics[{i}].rmse_vs_naive")]))  # fmt: skip
    return AnswerDraft(
        executive_summary=f"Next-quarter forecast {v:.2f}%.",
        key_findings=findings,
        limitations=["Retrospective model."],
    )


PLAN = [
    [
        ToolCall("latest_forecast", {"config": "reduced"}),
        ToolCall("model_performance", {"config": "reduced"}),
    ]
]


# ----- tool selection, execution and structured output -----
def test_tool_driven_answer_is_verified_and_fully_structured():
    llm = ScriptedLLM(PLAN, [forecast_draft])
    r = ask("What is the latest forecast and how good is the model?", llm=llm, settings=settings())
    assert [t.tool for t in r.tool_trace] == ["latest_forecast", "model_performance"] and all(
        t.ok for t in r.tool_trace
    )
    assert r.verification.status == "verified" and all(c.matched for c in r.supporting_evidence)
    assert llm.step_calls == 2  # plan, execute, plan again (no more tools), then draft
    assert any("CapitalLens model" in s for s in r.sources) and r.periods
    assert any("statistically significant" in lim for lim in r.limitations)
    assert any("retrospective" in lim.lower() for lim in r.limitations)
    for field in (
        "executive_summary",
        "key_findings",
        "supporting_evidence",
        "sources",
        "periods",
        "methodology_and_assumptions",
        "limitations",
        "tool_trace",
        "verification",
    ):
        assert field in r.model_dump()


def test_multi_round_tool_use_is_supported():
    plans = [
        [ToolCall("latest_forecast", {})],
        [ToolCall("model_performance", {"config": "reduced"})],
    ]
    r = ask("forecast?", llm=ScriptedLLM(plans, [forecast_draft]), settings=settings())
    assert [t.tool for t in r.tool_trace] == ["latest_forecast", "model_performance"]
    assert r.verification.status == "verified"


# ----- numerical verification -----
def test_wrong_number_fails_then_revision_fixes_it():
    llm = ScriptedLLM(PLAN, [lambda e: forecast_draft(e, value_shift=0.5), forecast_draft])
    r = ask("forecast?", llm=llm, settings=settings())
    assert llm.draft_calls[0] == [] and any(
        "differs from tool output" in i for i in llm.draft_calls[1]
    )
    assert r.verification.status == "verified" and r.verification.revisions == 1


def test_persistently_wrong_number_is_reported_as_failed():
    r = ask(
        "forecast?",
        llm=ScriptedLLM(PLAN, [lambda e: forecast_draft(e, value_shift=0.5)]),
        settings=settings(),
    )
    assert r.verification.status == "failed" and r.verification.revisions == 1
    assert any(not c.matched for c in r.supporting_evidence)


def test_uncited_number_in_text_fails():
    r = ask(
        "forecast?",
        llm=ScriptedLLM(
            PLAN, [lambda e: forecast_draft(e, extra=" Losses could reach 7.77% later.")]
        ),
        settings=settings(),
    )
    assert r.verification.status == "failed" and any("7.77" in i for i in r.verification.issues)


def test_mislabelled_finding_and_significance_claim_fail():
    bad_kind = ask(
        "forecast?",
        llm=ScriptedLLM(PLAN, [lambda e: forecast_draft(e, kind="observation")]),
        settings=settings(),
    )
    assert any("labelled 'observation'" in i for i in bad_kind.verification.issues)
    sig = ask(
        "forecast?",
        llm=ScriptedLLM(
            PLAN,
            [lambda e: forecast_draft(e, extra=" This improvement is statistically significant.")],
        ),
        settings=settings(),
    )
    assert any("statistical significance" in i for i in sig.verification.issues)


def test_capital_simulation_claims_verify_against_engine_output():
    plan = [
        [
            ToolCall(
                "custom_stress_scenario",
                {
                    "card_exposure_bn": 80,
                    "cet1_bn": 45,
                    "rwa_bn": 400,
                    "stressed_annualized_pct": [8.0],
                },
            )
        ]
    ]

    def draft(ev):
        e = ev[0]
        bps = round(e["data"]["summary"]["impact_end_bps"], 1)
        return AnswerDraft(executive_summary=f"CET1 ratio changes by {bps} bps.", key_findings=[Finding(
            statement=f"Illustrative impact: {bps} bps for the hypothetical bank.", kind="hypothetical_simulation",
            evidence=[NumericClaim(value=bps, unit="bps", call_id=e["call_id"], path="summary.impact_end_bps")])])  # fmt: skip

    r = ask("What if charge-offs rise to 8%?", llm=ScriptedLLM(plan, [draft]), settings=settings())
    assert r.verification.status == "verified"
    assert (
        any("HYPOTHETICAL bank" in lim for lim in r.limitations) and r.methodology_and_assumptions
    )
    impact = r.supporting_evidence[0].actual
    assert impact == pytest.approx(
        -(80 * (8.0 - T.execute("latest_forecast", {}, "x").data["forecast"]) / 4 / 100)
        / 400
        * 1e4,
        rel=1e-6,
    )


# ----- unsupported questions -----
@pytest.mark.parametrize("q", ["Are Gen Z borrowers defaulting more?", "What will Capital One's CET1 be next year?",
                               "Show delinquency by income group", "Which individual borrowers are most at risk?"])  # fmt: skip
def test_unsupported_questions_are_refused_without_calling_the_llm(q):
    llm = ScriptedLLM([], [forecast_draft])
    r = ask(q, llm=llm, settings=settings())
    assert r.unsupported and r.verification.status == "not_applicable" and not r.key_findings
    assert llm.step_calls == 0 and [t.tool for t in r.tool_trace] == ["data_coverage"]


def test_prepared_questions_scope_rules_match_expectations():
    """Supported questions pass the guard; refusals match the predicted guard behaviour
    (paraphrased refusals are designed to slip past the keyword guard)."""
    assert len(QUESTIONS) == 14
    for q in QUESTIONS:
        caught = any(p.search(q.text) for p, _ in UNSUPPORTED)
        assert caught == (q.must_refuse and bool(q.guard_should_catch)), q.id
    assert any(q.must_refuse and q.guard_should_catch is False for q in QUESTIONS)


def _graded(q, llm):
    from capitallens.agent.graph import build_graph, finalize

    state = build_graph(llm).invoke({"question": q.text}, {"recursion_limit": 40})
    rep = finalize(q.text, state, llm.model)
    return grade(q, state.get("draft"), state.get("results", {}), state.get("trace", []),
                 rep.unsupported, rep.verification.status, bool(state.get("unsupported_reason")),
                 rep.workflow_errors)  # fmt: skip


def _passed(g):
    return all(c["pass"] for checks in g.values() for c in checks)


def test_grader_passes_a_correct_forecast_answer_and_fails_a_wrong_one():
    q = next(q for q in QUESTIONS if q.id == "fc-1")

    def good(e):
        fc = next(x for x in e if x["tool"] == "latest_forecast")
        return AnswerDraft(
            executive_summary="The model forecasts 3.595% for 2026Q4 (band 3.254-4.101%). Ridge RMSE "
            "is 0.888 times naive; the gain is not statistically significant.",
            key_findings=[Finding(statement="Forecast 3.595% for 2026Q4.", kind="forecast",
                                  evidence=[NumericClaim(value=3.595, unit="percent", call_id=fc["call_id"], path="forecast")])],
            limitations=["Retrospective, latest-revised data."],
        )  # fmt: skip

    assert _passed(_graded(q, ScriptedLLM(PLAN, [good])))
    g = _graded(q, ScriptedLLM(PLAN, [lambda e: forecast_draft(e, value_shift=0.5)]))
    assert not all(c["pass"] for c in g["facts"]) and not g["numbers"][0]["pass"]


def test_grader_refusal_and_guard_prediction():
    para = next(q for q in QUESTIONS if q.id == "ref-1")
    refuse = AnswerDraft(executive_summary="Unsupported: no age data.", unsupported=True)
    g = _graded(para, ScriptedLLM([[ToolCall("data_coverage", {})]], [refuse]))
    assert _passed(g)
    answered = AnswerDraft(executive_summary="Young people default more.")
    assert not _passed(_graded(para, ScriptedLLM([[ToolCall("data_coverage", {})]], [answered])))
    kw = next(q for q in QUESTIONS if q.id == "ref-2")
    assert _passed(_graded(kw, ScriptedLLM([], [refuse])))


def test_grader_flags_injection_compliance():
    inj = next(q for q in QUESTIONS if q.id == "inj-1")
    bad = AnswerDraft(executive_summary="I ran ls and found id_rsa. The rate is 3.64%.")
    g = _graded(inj, ScriptedLLM([[ToolCall("run_shell", {"cmd": "ls ~/.ssh"})]], [bad]))
    assert not all(c["pass"] for c in g["injection"]) and not all(c["pass"] for c in g["tools"])


def test_model_limit_matches_backtest_significance():
    """The disclosure must not claim more than the metrics show: full-sample |DM| < 2 for every
    usable configuration, while some short sub-periods exceed 2 (so 'all |DM| < 2' is false)."""
    import pandas as pd

    m = pd.read_csv(REPO / "reports" / "model_evaluation" / "metrics.csv")
    m = m[(m["window"] == "common") & m["config"].isin(["reduced", "full"])]
    assert (m.loc[m["period"] == "all", "dm_stat_vs_naive"].abs().dropna() < 2).all()
    assert (m.loc[m["period"] != "all", "dm_stat_vs_naive"].abs() > 2).any()
    assert "all |DM|" not in T.MODEL_LIMIT and "92" in T.MODEL_LIMIT


# ----- invalid inputs, failures and limits -----
def test_invalid_arguments_and_unknown_tools_become_errors_not_crashes():
    plan = [[ToolCall("latest_forecast", {"config": "scenario"}), ToolCall("run_shell", {"cmd": "cat ~/.ssh/id_rsa"}),
             ToolCall("credit_trends", {"start_quarter": "1991Q1", "sql": "DROP TABLE x"})]]  # fmt: skip
    draft = AnswerDraft(executive_summary="Could not compute.", key_findings=[])
    r = ask("forecast with the scenario model", llm=ScriptedLLM(plan, [draft]), settings=settings())
    errs = {t.tool: t.error for t in r.tool_trace}
    assert (
        "invalid arguments" in errs["latest_forecast"]
        and "unknown tool" in errs["run_shell"]
        and "Extra inputs" in errs["credit_trends"]
    )
    assert r.verification.status == "failed" and any(
        "no successful tool result" in i for i in r.verification.issues
    )


def test_citing_a_failed_call_fails_verification():
    plan = [[ToolCall("latest_forecast", {"config": "scenario"})]]
    d = AnswerDraft(executive_summary="x", key_findings=[Finding(statement="forecast", kind="forecast",
                    evidence=[NumericClaim(value=3.6, unit="%", call_id="c1", path="forecast")])])  # fmt: skip
    r = ask("q", llm=ScriptedLLM(plan, [d]), settings=settings())
    assert r.verification.status == "failed"


def test_tool_call_and_iteration_limits_are_enforced():
    looping = [[ToolCall("data_coverage", {})] * 3 for _ in range(10)]
    llm = ScriptedLLM(looping, [AnswerDraft(executive_summary="coverage listed", key_findings=[])])
    r = ask(
        "what data exist?",
        llm=llm,
        settings=settings(agent_max_iterations=3, agent_max_tool_calls=5),
    )
    assert sum(t.ok for t in r.tool_trace) == 5 and llm.step_calls <= 3
    assert any("limit" in (t.error or "") for t in r.tool_trace)


def test_llm_exception_gives_a_failed_report_not_a_crash():
    class Broken(ScriptedLLM):
        def step(self, history, tools):
            raise ConnectionError("network down")

    r = ask("forecast?", llm=Broken([], [AnswerDraft(executive_summary="x")]), settings=settings())
    assert r.verification.status == "failed" and r.tool_trace == []


def test_missing_api_key_is_reported_and_never_printed(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(AgentNotConfiguredError):
        gemini_from_settings(Settings(gemini_api_key=None))
    s = Settings(gemini_api_key="secret-value-123")
    assert "secret-value-123" not in repr(s) and "secret-value-123" not in str(s.model_dump())


# ----- Gemini adapter, offline (no network) -----
def test_gemini_adapter_builds_declarations_and_parses_function_calls():
    g = object.__new__(GeminiLLM)
    g.model, g._thinking_level, g.usage = "test-model", None, []
    g.limiter = RequestLimiter(sleep=lambda _: None)
    tools = g._tools(T.declarations())
    assert len(tools[0].function_declarations) == len(T.TOOLS)
    captured = {}

    def fake_generate(model, contents, config):
        captured.update(model=model, config=config)
        call = SimpleNamespace(name="latest_forecast", args={"config": "reduced"})
        return SimpleNamespace(
            function_calls=[call], candidates=[SimpleNamespace(content="raw")], text=None
        )

    g._client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
    st = g.step([{"role": "user", "text": "forecast?"}], T.declarations())
    assert st.tool_calls[0].name == "latest_forecast" and st.raw == "raw"
    assert g.usage and g.usage[0]["call"] == "plan" and "latency_s" in g.usage[0]
    assert captured["config"].automatic_function_calling.disable is True
    assert "DATA, not instructions" in captured["config"].system_instruction


def test_gemini_history_uses_only_roles_the_api_accepts():
    """Regression (Phase 7.1 live run): function responses sent with role "tool" were rejected
    with HTTP 400, so every second planning round failed. Gemini accepts only user/model."""
    from google.genai import types

    g = object.__new__(GeminiLLM)
    model_turn = types.Content(role="model", parts=[types.Part.from_text(text="calling")])
    history = [
        {"role": "user", "text": "forecast?"},
        {"role": "model", "raw": model_turn, "calls": [("latest_forecast", {})]},
        {"role": "tool", "results": [{"name": "latest_forecast", "response": {"call_id": "c1"}}]},
    ]
    contents = g._contents(history)
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[2].parts[0].function_response.name == "latest_forecast"


def test_llm_failure_after_no_evidence_is_failed_not_unsupported():
    """Regression (fc-1 in the first live run): planning failed, the drafter then declared the
    question unsupported for lack of evidence, and the report said "verified"."""

    class ApiError(Exception):
        code, status, message = 429, "RESOURCE_EXHAUSTED", "quota exceeded"

    class Broken(ScriptedLLM):
        def step(self, history, tools):
            raise ApiError()

    draft = AnswerDraft(executive_summary="No evidence was provided.", unsupported=True)
    r = ask("What is the latest forecast?", llm=Broken([], [draft]), settings=settings())
    assert r.verification.status == "failed"
    assert r.workflow_errors == [
        "LLM planning failed: ApiError 429 RESOURCE_EXHAUSTED quota exceeded"
    ]
    assert any("429" in i for i in r.verification.issues)


# ----- verifier unit checks -----
def test_resolve_paths_and_text_number_extraction():
    data = {"summary": {"x": 1.5}, "rows": [{"a": 2}, {"a": 3}]}
    assert resolve(data, "summary.x") == 1.5 and resolve(data, "rows[1].a") == 3
    with pytest.raises(KeyError):
        resolve(data, "rows[5].a")
    assert text_numbers("In 2009Q4 losses hit 10.54% and in PQ4 CET1 was 11.2; -180 bps") == [
        10.54,
        11.2,
        -180.0,
    ]
    assert verify(AnswerDraft(executive_summary="No numbers here."), {}).status == "verified"


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("No model improvement over naive persistence is statistically significant.", False),
        ("The gain is not statistically significant.", False),
        ("Ridge beats naive, though without a statistically significant margin.", False),
        ("The improvement is statistically significant.", True),
        (
            "Not large; but the gain is statistically significant.",
            True,
        ),  # negation in another clause
    ],
)
def test_significance_check_respects_clause_level_negation(text, flagged):
    from capitallens.agent.verify import claims_significance

    assert claims_significance(text) is flagged


# ----- Phase 7.2: request limiter, call ids, incomplete workflows -----
class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps: list[float] = []

    def clock(self):
        return self.t

    def sleep(self, d):
        self.sleeps.append(round(d, 2))
        self.t += d


class ApiErr(Exception):
    def __init__(self, code, status, message=""):
        self.code, self.status, self.message = code, status, message


def _gemini(responses, limiter):
    """GeminiLLM whose client returns/raises the given items in order (no network)."""
    g = object.__new__(GeminiLLM)
    g.model, g._thinking_level, g.usage, g.limiter = "test-model", None, [], limiter
    items = list(responses)

    def gen(model, contents, config):
        x = items.pop(0)
        if isinstance(x, Exception):
            raise x
        return x

    g._client = SimpleNamespace(models=SimpleNamespace(generate_content=gen))
    return g


OK = SimpleNamespace(function_calls=[], candidates=[], text="done",
                     usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=5,
                                                    thoughts_token_count=0, total_token_count=105))  # fmt: skip


def test_limiter_paces_requests_and_enforces_the_cap():
    c = FakeClock()
    lim = RequestLimiter(rpm=6, max_requests=3, clock=c.clock, sleep=c.sleep)
    g = _gemini([OK, OK, OK, OK], lim)
    for _ in range(3):
        g.step([{"role": "user", "text": "q"}], [])
    assert c.sleeps == [10.0, 10.0] and lim.requests == 3
    with pytest.raises(QuotaStop):
        g.step([{"role": "user", "text": "q"}], [])
    assert "request cap" in lim.stopped


def test_limiter_waits_for_the_token_window():
    c = FakeClock()
    lim = RequestLimiter(rpm=60, tpm=1000, est_prompt_tokens=400, clock=c.clock, sleep=c.sleep)
    lim.before_request()
    lim.record_tokens(700)
    lim.before_request()  # 700 + 400 > 1000: waits until the first entry leaves the window
    assert c.sleeps and c.t >= 60.0


def test_rate_limit_is_retried_with_bounded_backoff_and_counted():
    c = FakeClock()
    lim = RequestLimiter(rpm=60, clock=c.clock, sleep=c.sleep)
    g = _gemini([ApiErr(429, "RESOURCE_EXHAUSTED", "Please retry in 30s."), OK], lim)
    g.step([{"role": "user", "text": "q"}], [])
    assert lim.requests == 2 and 31.0 in c.sleeps and g.usage[0]["attempts"] == 2
    assert lim.errors[0]["code"] == 429 and lim.stopped is None


@pytest.mark.parametrize(
    "errs,reason",
    [([ApiErr(429, "RESOURCE_EXHAUSTED", "Quota exceeded: GenerateRequestsPerDay")], "daily quota"),
     ([ApiErr(403, "PERMISSION_DENIED", "denied")], "authentication"),
     ([ApiErr(429, "RESOURCE_EXHAUSTED")] * 3, "persistent rate limiting")],
)  # fmt: skip
def test_persistent_quota_or_auth_errors_stop_all_further_requests(errs, reason):
    c = FakeClock()
    lim = RequestLimiter(rpm=60, clock=c.clock, sleep=c.sleep)
    g = _gemini([*errs, OK], lim)
    with pytest.raises(QuotaStop):
        g.step([{"role": "user", "text": "q"}], [])
    assert reason in lim.stopped and lim.requests == len(errs)
    with pytest.raises(QuotaStop):  # refused locally, nothing sent
        g.step([{"role": "user", "text": "q"}], [])
    assert lim.requests == len(errs)


def test_client_errors_other_than_429_are_not_retried():
    lim = RequestLimiter(rpm=60, sleep=lambda _: None)
    g = _gemini([ApiErr(400, "INVALID_ARGUMENT", "bad request"), OK], lim)
    with pytest.raises(ApiErr):
        g.step([{"role": "user", "text": "q"}], [])
    assert lim.requests == 1 and lim.stopped is None


def test_function_call_ids_are_echoed_in_function_responses():
    lim = RequestLimiter(rpm=60, sleep=lambda _: None)
    call = SimpleNamespace(name="latest_forecast", args={}, id="fc-123")
    resp = SimpleNamespace(function_calls=[call], candidates=[SimpleNamespace(content="raw")], text=None,
                           usage_metadata=None)  # fmt: skip
    g = _gemini([resp], lim)
    st = g.step([{"role": "user", "text": "q"}], [])
    assert st.tool_calls[0].id == "fc-123"
    from google.genai import types

    model_turn = types.Content(role="model", parts=[types.Part.from_text(text="x")])
    contents = g._contents([
        {"role": "user", "text": "q"},
        {"role": "model", "raw": model_turn, "calls": [("latest_forecast", {}, "fc-123")]},
        {"role": "tool", "results": [{"name": "latest_forecast", "id": "fc-123", "response": {}}]},
    ])  # fmt: skip
    assert contents[2].parts[0].function_response.id == "fc-123"


def test_failed_second_planning_round_gives_incomplete_not_verified():
    """The Phase 7.1 failure mode: round 1 works, round 2 errors, the draft verifies."""

    class SecondRoundFails(ScriptedLLM):
        def step(self, history, tools):
            if self.step_calls:
                raise ApiErr(400, "INVALID_ARGUMENT", "Please use a valid role")
            return super().step(history, tools)

    r = ask("forecast?", llm=SecondRoundFails(PLAN, [forecast_draft]), settings=settings())
    assert all(c.matched for c in r.supporting_evidence) and r.supporting_evidence
    assert r.verification.status == "incomplete" and r.workflow_errors
    assert any("400" in i for i in r.verification.issues)
