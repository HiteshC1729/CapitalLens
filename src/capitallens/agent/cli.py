"""``capitallens-agent``: inspect tools, run a single tool, check configuration, or ask a question.

``ask`` calls the Gemini API (external, may cost money). The other commands are offline.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="capitallens-agent", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("tools", help="list tools and their argument schemas")
    rt = sub.add_parser("run-tool", help="run one tool offline")
    rt.add_argument("name")
    rt.add_argument("--args", default="{}", help="JSON arguments")
    sub.add_parser("check", help="show configuration without calling any API")
    sub.add_parser("questions", help="list the prepared evaluation questions")
    a = sub.add_parser("ask", help="ask the agent (calls the Gemini API)")
    a.add_argument("question")
    a.add_argument("--json", action="store_true", help="print the full structured report")
    args = p.parse_args(argv)

    from capitallens.agent import tools as T

    if args.command == "tools":
        for d in T.declarations():
            print(
                f"{d['name']}: {d['description']}\n  args: {json.dumps(d['parameters'].get('properties', {}))[:300]}"
            )
        return 0
    if args.command == "run-tool":
        print(T.execute(args.name, json.loads(args.args), "c1").model_dump_json(indent=2))
        return 0
    if args.command == "questions":
        from capitallens.agent.evaluation import QUESTIONS

        for q in QUESTIONS:
            print(f"[{q.id}] ({q.category}) {q.text}")
        return 0
    from capitallens.config.settings import Settings

    s = Settings()
    if args.command == "check":
        print(f"model: {s.gemini_model}\nthinking level: {s.gemini_thinking_level}\napi key configured: {s.gemini_api_key is not None}\n"
              f"max iterations: {s.agent_max_iterations}\nmax tool calls: {s.agent_max_tool_calls}\ntools: {len(T.TOOLS)}")  # fmt: skip
        return 0
    from capitallens.agent.service import AgentNotConfiguredError, ask

    try:
        report = ask(args.question, settings=s)
    except AgentNotConfiguredError as exc:
        print(f"not configured: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(f"{report.executive_summary}\n")
        for f in report.key_findings:
            print(f"- [{f.kind}] {f.statement}")
        print(
            f"\nverification: {report.verification.status} ({len(report.verification.issues)} issue(s))"
        )
        print(
            "tools: "
            + ", ".join(f"{t.tool}{'' if t.ok else ' (failed)'}" for t in report.tool_trace)
        )
    return 0 if report.verification.status in ("verified", "not_applicable") else 1


if __name__ == "__main__":
    sys.exit(main())
