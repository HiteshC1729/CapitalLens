# AI Risk Analyst (LangGraph + Gemini)

Code: `src/capitallens/agent/`. The LLM chooses tools and writes commentary. **All numbers come from deterministic Python tools**, and code checks every stated number against them.

## Workflow (`graph.py`)

```
START -> scope --unsupported--> END (refusal, no LLM call)
           |
           v
         plan (Gemini chooses tools) <--> execute (validated tools)   [max 4 rounds, max 8 tool calls]
           |
           v
         draft (Gemini writes JSON: findings + call_id/path for every number)
           |
           v
         verify (deterministic) --failed, once--> revise -> draft
           |
           v
         END -> finalize (code adds sources, periods, disclosures, trace, status)
```

## Tools (`tools.py`): the only capabilities the agent has

| Tool | Wraps | Evidence kind |
|---|---|---|
| `credit_trends`, `crisis_comparison`, `macro_relationships`, `delinquency_leading_indicator`, `recent_credit_performance` | `research.analysis` | observation |
| `model_performance` | saved backtest metrics | model_evaluation |
| `latest_forecast` (reduced or full only; the scenario model is refused) | `stress.api.get_forecast` | forecast |
| `capital_baseline`, `custom_stress_scenario`, `fed_benchmark_sensitivity` | `stress.api` | hypothetical_simulation |
| `methodology`, `data_coverage` | curated constants and engine assumptions | methodology |

- **No dangerous tools:** there is no shell, SQL, filesystem or code-execution tool.
- **Strict inputs:** inputs are pydantic models (`extra="forbid"`, ranges, quarter format).
- **Failures never crash the run:** unknown tools, invalid arguments and tool errors come back as `ok=False` results.

## Controls
- **Scope guard:** before any LLM call, a regex check refuses questions about age groups or generations (for example Gen Z), borrower- or account-level data, income, demographic, credit-score or regional breakdowns, and named real banks.
- **Verification (`verify.py`):**
  - Every claim must point at a successful call and a numeric path, and match it within rounding (0.5% or 0.0051).
  - Every number in the text must be backed by the evidence. Years, quarter labels and integers up to 12 are exempt.
  - A finding's label must match the evidence it cites, so a simulation is never labelled a forecast.
  - Claims of statistical significance, "regulatory stress test" results or capital forecasts are rejected.
  - A failed draft gets one revision with the issues listed. If it still fails, the status stays `failed`.
- **Code, not the LLM, writes:** sources, periods, units, assumptions and the standard disclosures (retrospective model, no significant gain, hypothetical bank, not a regulatory stress test).
- **Prompt injection:** the system prompt states that the question and tool outputs are data, not instructions. Without a shell or file tool, injected instructions have nothing to act on.
- **Key handling:** `GEMINI_API_KEY` is read only through `Settings` from the gitignored `.env`, as a `SecretStr`. It is never printed or logged.

## Model
`gemini-3.5-flash-lite` by default (setting `CAPITALLENS_GEMINI_MODEL`), thinking level `medium` (`CAPITALLENS_GEMINI_THINKING_LEVEL`). Google's docs (checked December 2026): stable model, function calling and structured outputs supported, free of charge on the free tier. The adapter uses manual function calling: the SDK's automatic execution is disabled. Sampling parameters are not sent (deprecated for Gemini 3.5+). Every request goes through `RequestLimiter` (RPM/TPM pacing, request cap, at most 2 retries on 429/5xx, stop on daily-quota or authentication errors).

## Interfaces
- **Python:** `capitallens.agent.service.ask(question) -> AgentReport`. The report holds the executive summary, findings, evidence checks, sources, periods, methodology, limitations, trace and verification. This is the entry point for the dashboard (`app/views/analyst.py`, which shares one `RequestLimiter` per server process).
- **CLI:**
  - `capitallens-agent tools | run-tool NAME --args JSON | check | questions` run offline.
  - `capitallens-agent ask "..." [--json]` calls Gemini.
- **Evaluation set:** 14 prepared questions in `agent/evaluation.py`, covering trends, crises, relationships, forecasts, models, capital, methodology, three refusals (two paraphrased to slip past the keyword guard) and one injection attempt. Each has predefined expected outcomes and is graded by deterministic code (`grade()`). Live runner: `scripts/run_agent_eval.py --live` (budget guard, one run per question). Results: `docs/AGENT_EVALUATION.md`.
- **`AgentReport.workflow_errors`** lists LLM call failures (with API status code), so a verified answer that came from an incomplete run is visible.

## Limitations
- **Tested live once per question** (Phase 7.2, free tier): all 15 runs completed and every numeric claim matched. Answers are often thin: they omit relevant context the tools returned. See `docs/AGENT_EVALUATION.md`.
- **Keyword scope guard:** it can miss paraphrases. As a second layer, the LLM is told to check `data_coverage`.
- **Numbers, not prose:** verification checks numbers and labels, not the reasoning in the text.
