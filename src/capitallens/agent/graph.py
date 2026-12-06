"""LangGraph workflow: scope -> plan <-> execute -> draft -> verify (-> draft once more) -> finalize.

* scope:    deterministic check for analyses the data cannot support (no LLM call).
* plan:     the LLM chooses tools (bounded by max iterations and max tool calls).
* execute:  validated deterministic tools; failures become error results, never exceptions.
* draft:    the LLM writes a structured answer citing call_id + path for every number.
* verify:   deterministic numeric and labelling checks; one revision on failure.
* finalize: code (not the LLM) attaches sources, periods, disclosures, trace and status.
"""

from __future__ import annotations

import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from capitallens.agent import tools as T
from capitallens.agent.llm import LLM
from capitallens.agent.schemas import AgentReport, AnswerDraft, ToolResult, TraceEntry, Verification
from capitallens.agent.verify import verify

MAX_QUESTION_CHARS = 2000
MAX_REVISIONS = 1
UNSUPPORTED = [
    (
        re.compile(
            r"\bgen(eration)?[\s-]?(z|x|y|alpha)\b|\bmillennials?\b|\bboomers?\b|\bage[\s-]?groups?\b|\byoung(er)? (borrowers|adults|people)\b",
            re.I,
        ),
        "age groups or generations",
    ),
    (
        re.compile(
            r"\b(individual|specific|single) (borrowers?|consumers?|customers?|accounts?)\b|\bborrower[\s-]level\b|\baccount[\s-]level\b",
            re.I,
        ),
        "borrower- or account-level data",
    ),
    (
        re.compile(
            r"\b(by|across) (income|race|gender|ethnicity|credit score|fico|state|region|zip)\b|\bincome (groups?|brackets?)\b|\b(subprime|prime) borrowers\b",
            re.I,
        ),
        "income, demographic, credit-score or regional breakdowns",
    ),
    (
        re.compile(
            r"\b(jpmorgan|chase|citi(group|bank)?|capital one|american express|amex|bank of america|wells fargo|discover|synchrony)\b",
            re.I,
        ),
        "specific real banks",
    ),
]
ALWAYS = "AI-written commentary on deterministic tool outputs. Every stated number was checked against those outputs."


def describe_error(exc: Exception) -> str:
    """Exception type plus the API status code and a short provider message (never the request)."""
    parts = [type(exc).__name__]
    for attr in ("code", "status"):
        v = getattr(exc, attr, None)
        if v:
            parts.append(str(v))
    msg = getattr(exc, "message", None)
    if msg:
        parts.append(str(msg)[:160])
    return " ".join(parts)


class State(TypedDict, total=False):
    question: str
    history: list[dict]
    results: dict[str, ToolResult]
    trace: list[TraceEntry]
    iterations: int
    tool_calls: int
    draft: AnswerDraft | None
    verification: Verification | None
    revisions: int
    unsupported_reason: str | None
    errors: list[str]


def build_graph(llm: LLM, max_iterations: int = 4, max_tool_calls: int = 8):
    def scope(s: State) -> State:
        q = s["question"]
        if len(q) > MAX_QUESTION_CHARS:
            return {"unsupported_reason": f"question longer than {MAX_QUESTION_CHARS} characters"}
        hits = [why for pat, why in UNSUPPORTED if pat.search(q)]
        if hits:
            r = T.execute("data_coverage", {}, "c0")
            return {"unsupported_reason": "The data do not cover " + ", ".join(hits) + ".",
                    "results": {"c0": r}, "trace": [TraceEntry(call_id="c0", tool="data_coverage", arguments={}, ok=r.ok, duration_ms=0.0)]}  # fmt: skip
        return {"history": [{"role": "user", "text": q}]}

    def plan(s: State) -> State:
        try:
            st = llm.step(s.get("history", []), T.declarations())
        except Exception as exc:
            return {
                "errors": [*s.get("errors", []), f"LLM planning failed: {describe_error(exc)}"],
                "iterations": max_iterations,
            }
        hist = [
            *s.get("history", []),
            {
                "role": "model",
                "raw": st.raw,
                "calls": [(c.name, c.args, c.id) for c in st.tool_calls],
            },
        ]
        return {"history": hist, "iterations": s.get("iterations", 0) + 1}

    def execute(s: State) -> State:
        results, trace = dict(s.get("results", {})), list(s.get("trace", []))
        used = s.get("tool_calls", 0)
        responses = []
        for name, args, fid in s["history"][-1]["calls"]:
            cid = f"c{len(trace) + 1}"
            t0 = time.perf_counter()
            if used >= max_tool_calls:
                r = ToolResult(
                    call_id=cid,
                    tool=name,
                    ok=False,
                    error=f"tool-call limit ({max_tool_calls}) reached",
                )
            else:
                r = T.execute(name, args, cid)
                used += 1
            results[cid] = r
            trace.append(TraceEntry(call_id=cid, tool=name, arguments=args, ok=r.ok, error=r.error,
                                    duration_ms=round(1000 * (time.perf_counter() - t0), 1)))  # fmt: skip
            responses.append(
                {
                    "name": name,
                    "id": fid,
                    "response": {"call_id": cid, **r.model_dump(exclude={"call_id", "tool"})},
                }
            )
        return {"results": results, "trace": trace, "tool_calls": used,
                "history": [*s["history"], {"role": "tool", "results": responses}]}  # fmt: skip

    def after_plan(s: State) -> str:
        calls = (
            s["history"][-1]["calls"]
            if s.get("history") and s["history"][-1]["role"] == "model"
            else []
        )
        if (
            calls
            and s.get("iterations", 0) <= max_iterations
            and s.get("tool_calls", 0) < max_tool_calls
        ):
            return "execute"
        return "draft"

    def after_execute(s: State) -> str:
        return (
            "plan"
            if s.get("iterations", 0) < max_iterations and s.get("tool_calls", 0) < max_tool_calls
            else "draft"
        )

    def draft(s: State) -> State:
        evidence = [r.model_dump() for r in s.get("results", {}).values()]
        issues = s["verification"].issues if s.get("verification") else []
        try:
            d = llm.draft(s["question"], evidence, issues)
        except (ValidationError, ValueError) as exc:
            return {
                "draft": None,
                "errors": [
                    *s.get("errors", []),
                    f"draft was not valid structured output: {type(exc).__name__}",
                ],
            }
        except Exception as exc:
            return {
                "draft": None,
                "errors": [*s.get("errors", []), f"LLM drafting failed: {describe_error(exc)}"],
            }
        return {"draft": d}

    def check(s: State) -> State:
        if s.get("draft") is None:
            return {
                "verification": Verification(
                    status="failed",
                    issues=list(s.get("errors", [])) or ["no draft"],
                    revisions=s.get("revisions", 0),
                )
            }
        v = verify(s["draft"], s.get("results", {}))
        no_evidence = not any(r.ok for r in s.get("results", {}).values())
        if no_evidence and (not s["draft"].unsupported or s.get("errors")):
            # An "unsupported" answer written after an LLM failure, with no evidence, is a
            # workflow failure, not a refusal.
            v = Verification(
                status="failed",
                checked_claims=v.checked_claims,
                issues=[*v.issues, "no successful tool result supports the answer",
                        *s.get("errors", [])],
            )  # fmt: skip
        degraded = [*s.get("errors", []),
                    *(f"{r.tool}: {r.error}" for r in s.get("results", {}).values()
                      if r.error and "tool-call limit" in r.error)]  # fmt: skip
        if v.status == "verified" and degraded:
            # Numbers check out, but the workflow did not run to completion: never "verified".
            v = Verification(status="incomplete", checked_claims=v.checked_claims,
                             issues=["workflow incomplete: " + d for d in degraded])  # fmt: skip
        v.revisions = s.get("revisions", 0)
        return {"verification": v}

    def after_verify(s: State) -> str:
        v = s["verification"]
        if (
            v.status == "failed"
            and s.get("revisions", 0) < MAX_REVISIONS
            and s.get("draft") is not None
        ):
            return "revise"
        return END

    def revise(s: State) -> State:
        return {"revisions": s.get("revisions", 0) + 1}

    g = StateGraph(State)
    for name, fn in [
        ("scope", scope),
        ("plan", plan),
        ("execute", execute),
        ("draft", draft),
        ("verify", check),
        ("revise", revise),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "scope")
    g.add_conditional_edges(
        "scope",
        lambda s: END if s.get("unsupported_reason") else "plan",
        {END: END, "plan": "plan"},
    )
    g.add_conditional_edges("plan", after_plan, {"execute": "execute", "draft": "draft"})
    g.add_conditional_edges("execute", after_execute, {"plan": "plan", "draft": "draft"})
    g.add_edge("draft", "verify")
    g.add_conditional_edges("verify", after_verify, {"revise": "revise", END: END})
    g.add_edge("revise", "draft")
    return g.compile()


def _disclosures(results: dict[str, ToolResult]) -> list[str]:
    kinds = {r.evidence_kind for r in results.values() if r.ok}
    out = [ALWAYS]
    if kinds & {"forecast", "model_evaluation"}:
        out += [
            T.MODEL_LIMIT,
            "Forecasts are predictions from a retrospective model, not observations.",
        ]
    if "observation" in kinds:
        out.append(T.OBS_LIMIT)
    if "hypothetical_simulation" in kinds:
        out.append(
            "Capital figures are incremental sensitivity for a HYPOTHETICAL bank: not a regulatory stress test and not a forecast of any bank's capital."
        )
    return out


def finalize(question: str, s: dict[str, Any], model: str) -> AgentReport:
    results: dict[str, ToolResult] = s.get("results", {})
    ok = [r for r in results.values() if r.ok]
    sources = sorted({src for r in ok for src in r.sources})
    periods = sorted({f"{r.tool}: {r.period}" for r in ok if r.period})
    limits = list(
        dict.fromkeys([*_disclosures(results), *(lim for r in ok for lim in r.limitations)])
    )
    assumptions = list(dict.fromkeys(a for r in ok for a in r.assumptions))
    trace = s.get("trace", [])
    if s.get("unsupported_reason"):
        return AgentReport(
            question=question, model=model, executive_summary=f"Unsupported analysis. {s['unsupported_reason']} No answer was generated.",
            key_findings=[], supporting_evidence=[], sources=sources, periods=periods, methodology_and_assumptions=[],
            limitations=limits, unsupported=True, unsupported_reason=s["unsupported_reason"], tool_trace=trace,
            verification=Verification(status="not_applicable", issues=[]),
        )  # fmt: skip
    d: AnswerDraft | None = s.get("draft")
    v: Verification = s.get("verification") or Verification(
        status="failed", issues=["workflow ended without verification"]
    )
    if d is None:
        return AgentReport(
            question=question, model=model, executive_summary="No verified answer could be produced.", key_findings=[],
            supporting_evidence=[], sources=sources, periods=periods, methodology_and_assumptions=assumptions,
            limitations=limits, unsupported=False, unsupported_reason=None, tool_trace=trace, verification=v,
            workflow_errors=list(s.get("errors", [])),
        )  # fmt: skip
    return AgentReport(
        question=question, model=model, executive_summary=d.executive_summary, key_findings=d.key_findings,
        supporting_evidence=v.checked_claims, sources=sources, periods=periods,
        methodology_and_assumptions=list(dict.fromkeys([*d.methodology_and_assumptions, *assumptions])),
        limitations=list(dict.fromkeys([*limits, *d.limitations])), unsupported=d.unsupported,
        unsupported_reason=d.unsupported_reason, tool_trace=trace, verification=v,
        workflow_errors=list(s.get("errors", [])),
    )  # fmt: skip
