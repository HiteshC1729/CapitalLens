"""Live agent evaluation: one run per question, graded by deterministic code.

Calls the Gemini API. Requires ``--live``. Intended for the FREE TIER: no cost is computed;
tokens and requests are reported. Every API request (planning, drafting, revision, retries)
goes through one shared ``RequestLimiter`` (RPM/TPM pacing, request cap, bounded backoff).
The run stops on persistent quota exhaustion or authentication errors. Each question runs at
most once per invocation and results are written immediately into a new timestamped
directory, failures included. Earlier results are never overwritten.

    uv run --no-sync python scripts/run_agent_eval.py --live --only cap-1
    uv run --no-sync python scripts/run_agent_eval.py --live --skip cap-1 --into <stamp>
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from capitallens.agent.evaluation import QUESTIONS, SMOKE, EvalQuestion, grade
from capitallens.agent.graph import build_graph, finalize
from capitallens.agent.service import gemini_from_settings
from capitallens.config.settings import Settings

OUT = Path("reports/agent/eval")


def run_one(q: EvalQuestion, llm, s: Settings, secret: str) -> dict:
    graph = build_graph(llm, s.agent_max_iterations, s.agent_max_tool_calls)
    usage_start, err_start, req_start = (
        len(llm.usage),
        len(llm.limiter.errors),
        llm.limiter.requests,
    )
    t0 = time.perf_counter()
    error, state = None, {}
    try:
        state = graph.invoke({"question": q.text}, {"recursion_limit": 40})
    except Exception as exc:  # recorded, never retried
        msg = str(exc).replace(secret, "[REDACTED]") if secret else str(exc)
        error = f"{type(exc).__name__}: {msg}"[:1500]
    wall = round(time.perf_counter() - t0, 2)
    report = finalize(q.text, state, llm.model) if state else None
    usage = llm.usage[usage_start:]
    guard_caught = bool(state.get("unsupported_reason")) and llm.limiter.requests == req_start
    draft = state.get("draft")
    scores = (
        grade(q, draft, state.get("results", {}), state.get("trace", []), report.unsupported,
              report.verification.status, guard_caught, report.workflow_errors)
        if report else {}
    )  # fmt: skip
    return {
        "id": q.id, "category": q.category, "question": q.text, "model": llm.model,
        "thinking_level": s.gemini_thinking_level, "wall_clock_s": wall,
        "api_requests": llm.limiter.requests - req_start, "llm_calls": usage,
        "api_errors": llm.limiter.errors[err_start:],
        "prompt_tokens": sum(u["prompt_tokens"] or 0 for u in usage),
        "output_tokens": sum(u["output_tokens"] or 0 for u in usage),
        "thinking_tokens": sum(u["thinking_tokens"] or 0 for u in usage),
        "error": error, "guard_caught": guard_caught, "graph_errors": state.get("errors", []),
        "draft": draft.model_dump() if draft else None,
        "report": report.model_dump() if report else None, "grades": scores,
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="required: calls the Gemini API")
    ap.add_argument("--only", nargs="*", default=None, help="question ids to run")
    ap.add_argument("--skip", nargs="*", default=[], help="question ids to skip")
    ap.add_argument("--into", default=None, help="existing run directory name to add to")
    a = ap.parse_args()
    if not a.live:
        print("refusing to call the API without --live")
        return 2
    s = Settings()
    secret = s.gemini_api_key.get_secret_value() if s.gemini_api_key else ""
    plan = [
        q for q in [SMOKE, *QUESTIONS] if (a.only is None or q.id in a.only) and q.id not in a.skip
    ]
    dest = OUT / (a.into or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    dest.mkdir(parents=True, exist_ok=True)
    order = {q.id: i for i, q in enumerate([SMOKE, *QUESTIONS])}
    llm = gemini_from_settings(s)
    stopped = None
    for q in plan:
        path = dest / f"{order[q.id]:02d}_{q.id}.json"
        if path.exists():
            raise SystemExit(f"{path} exists: results are never overwritten")
        if llm.limiter.stopped:
            stopped = llm.limiter.stopped
            break
        r = run_one(q, llm, s, secret)
        text = json.dumps(r, indent=2, default=str)
        assert not secret or secret not in text
        path.write_text(text + "\n")
        status = r["report"]["verification"]["status"] if r["report"] else "n/a"
        errs = [(e["code"], e["status"]) for e in r["api_errors"]]
        print(f"{q.id}: {r['wall_clock_s']}s req={r['api_requests']} {status} {errs}", flush=True)
    stopped = stopped or llm.limiter.stopped
    summary = {
        "dir": dest.name, "model": llm.model, "thinking_level": s.gemini_thinking_level,
        "questions": [q.id for q in plan], "stopped": stopped,
        "api_requests": llm.limiter.requests, "api_errors": llm.limiter.errors,
        "limits": {"rpm": s.gemini_rpm, "tpm": s.gemini_tpm, "max_requests": s.gemini_max_requests},
    }  # fmt: skip
    name = "summary_" + "_".join(a.only) if a.only else "summary"
    (dest / f"{name}.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "api_errors"}), flush=True)
    return 0 if not stopped else 3


if __name__ == "__main__":
    raise SystemExit(main())
