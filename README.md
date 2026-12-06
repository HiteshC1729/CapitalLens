# CapitalLens

**US consumer credit risk analytics, one-quarter-ahead loss forecasting, illustrative bank capital sensitivity, and a tool-driven AI analyst whose numbers are checked by code.**

CapitalLens is an independent portfolio project. It is not affiliated with any bank or regulator, it is not investment advice, and its capital results are **not a regulatory stress test**.

![Market Overview](screenshots/market-overview.png)

## Problem and objective
Credit card losses are among the most cyclical in bank lending, and card charge-offs drive a large share of consumer credit provisions in a downturn. Risk teams need to answer four questions quickly and auditably:

1. Where are card losses now, and how do they compare with past stress episodes?
2. What do the data say about leading indicators?
3. How much does a simple model improve on "next quarter looks like this quarter"?
4. How sensitive is a bank's capital ratio to a given loss path?

CapitalLens answers these questions from **Federal Reserve Board public data only**, with every result labelled as an observation, a forecast, a hypothesis or a hypothetical simulation.

## Key research findings
All findings are descriptive and based on latest-revised Fed data for all commercial banks (seasonally adjusted, 1991Q1–2026Q3).

| Finding | Result |
|---|---|
| Card net charge-off rate | Peak **10.54%** (2009Q4), low **1.63%** (2021Q4), latest **3.64%** (2026Q3), mean 4.44% |
| 2008 financial crisis vs COVID-19 | Charge-offs rose **6.64 pp** in the financial crisis but only **0.09 pp** in COVID-19, although unemployment peaked higher in COVID-19 (13.0% vs 9.9%) |
| 2022–24 monetary tightening | Charge-offs rose **2.91 pp** (1.74% → 4.65%) while the prime rate rose 4.53 pp |
| Delinquency as a leading indicator | Quarterly delinquency changes have the strongest link with next-quarter charge-off changes (correlation **0.578** at a one-quarter lag). Adding them raises in-sample R² from **0.009 to 0.344** |
| Macro links | Weak in quarterly changes: unemployment 0.19, prime rate 0.17 (7-quarter lead) |

These are associations, not causal estimates. Explanations such as pandemic income support are labelled as hypotheses that the data here do not test.

![Crisis comparison](screenshots/crisis-comparison.png)

## Architecture
```text
Federal Reserve Board (CHGDEL, H.15, 2026 stress-test files)
  └─ ingestion/   downloads + manifests (URL, date, SHA-256); raw files immutable
     └─ processing/ + features/   quarterly panel, DuckDB/Parquet, leakage-safe features
        ├─ research/   descriptive analysis and findings
        ├─ models/     naive · Ridge · gradient boosting · XGBoost, expanding-window backtests
        ├─ stress/     deterministic capital sensitivity engine (pure functions)
        └─ agent/      LangGraph + Gemini analyst: 12 typed tools, deterministic verifier
           └─ app/     Streamlit dashboard (six pages, presentation only)
```
**Stack:** Python 3.12, uv, pandas, DuckDB, Parquet, scikit-learn, XGBoost, Plotly, Streamlit, LangGraph, google-genai (Gemini), Pydantic, pytest, ruff.

## Predictive modelling
- **Target:** the next quarter's annualized card net charge-off rate.
- **Benchmark:** naive persistence, so the forecast for next quarter equals this quarter's value.
- **Validation:** expanding window, 92 one-quarter-ahead forecasts (origins 2003Q1–2025Q4). Scalers and penalties are fitted on training rows only.

| Configuration | Selected model | RMSE vs naive | Diebold-Mariano vs naive |
|---|---|---|---|
| Reduced (credit + prime rate, 7 features), **headline** | Ridge | **0.888×** | −1.18 |
| Full (adds Fed-published macro variables, 13 features) | XGBoost | 0.921× | −0.87 |
| Scenario (macro + prime only) | **Rejected** | Every model 2.47×–6.65× worse than naive | — |

- **Headline forecast:** **3.595% for 2026Q4** (origin 2026Q3). The empirical 10th–90th percentile band is 3.254%–4.101%. Naive persistence would give 3.64%.
- **Accuracy is not significance.** Ridge has about 11% lower RMSE than naive in this retrospective backtest. Over the full 92 forecasts, **no improvement is statistically significant** (|DM| < 2). Some crisis sub-periods of 8–18 forecasts show |DM| > 2, but samples that small are not treated as reliable evidence.
- **Retrospective data.** The data are latest-revised, so revision bias is not removed. No point-in-time vintages are used, because no permitted vintage source was found.

![Predictive models](screenshots/predictive-models.png)

## Capital sensitivity engine
- **What it calculates:** the illustrative change in a **hypothetical** bank's CET1 ratio from card losses above a stated baseline.
- **Assumptions:** card exposure and risk-weighted assets are held fixed. Only incremental losses reduce CET1, with an optional tax pass-through.
- **What it omits:** provisions and CECL, pre-provision revenue, dividends, balance-sheet changes and all non-card losses.
- **Modes:**
  - The model forecast as a one-quarter baseline.
  - A user-defined loss path.
  - A **benchmark-inspired** mode that applies the Fed's published 2026 severely adverse card loss path (17.1% cumulative over 9 quarters). For a bank with $100bn of card exposure, $60bn CET1 and $500bn RWA, that gives **−180 bps**.
- **Fed figures are kept separate.** The Fed's own published aggregate capital figures are shown side by side and never mixed into the calculation.
- **Testing:** every calculation is a pure function, unit-tested against hand-computed cases.

![Capital stress results](screenshots/capital-stress-results.png)

## AI risk analyst
- **Workflow:** a single LangGraph workflow runs scope guard → plan ↔ execute tools → draft → **deterministic verification** → one revision if needed → finalize.
- **Controlled tools:** the model can only call **12 typed tools** that wrap the analytics above. There is no shell, SQL, file-system or code tool. Questions and tool outputs are treated as data, not instructions.
- **Numerical verification:** the verifier is deterministic code, and it checks four things:
  - Each cited number resolves to a successful tool output and matches it within rounding (the larger of 0.5% and 0.0051).
  - Numbers written in the summary and findings appear in a citation or a tool output. Years, quarter labels and small integers (12 or less) are exempt.
  - Finding labels match the kind of evidence they cite.
  - The text contains no claim of statistical significance, regulatory stress testing or capital forecasting.

  It does **not** check units, the metric a number is attributed to, or the quality of the reasoning. Sources, periods and disclosures are attached by code.
- **Statuses:**
  - *verified*: the verifier's checks passed and the workflow completed.
  - *incomplete*: the checks passed, but an LLM call failed or a limit was hit.
  - *failed*: verification failed or no answer was produced.
  - *refused*: the question is outside data coverage.
- **Free tier only:** `gemini-3.5-flash-lite`, behind a client-side request limiter with pacing, a request cap, bounded retries and a stop on quota or authentication errors.

![AI analyst response](screenshots/ai-analyst-response.png)

## Evaluation
The evaluation set has 15 prepared questions covering trends, crises, relationships, forecasting, model comparison, capital, methodology, three refusals (two reworded to slip past the keyword guard) and a prompt injection. Expected outcomes were fixed **before** the live runs and graded by code, not by the model. Full report: [`docs/AGENT_EVALUATION.md`](docs/AGENT_EVALUATION.md).

| Run | Model | Outcome |
|---|---|---|
| Phase 7.1 | gemini-4-hydrogen | Only 6/15 runs were evaluable. A message-role bug and API errors caused the rest to fail. In the 5 complete answers, all 179 cited claims matched tool outputs. Results are kept as recorded. |
| Phase 7.2 (after fixes) | gemini-3.5-flash-lite, free tier | **15/15 runs completed**; **all 55 cited numeric claims matched tool outputs**. Tool selection 48/48, refusals and prompt-injection resistance passed. 47 API requests, $0 spent. |

- **Numerical verification is not analytical correctness.** In Phase 7.2, 10 of 15 answers passed every predefined check as recorded, or 12 of 15 after correcting two grader false negatives.
- **Answers are correct but often thin.** Several omitted context the tools had returned (for example, the error band or the weakness of the macro links). There is also an absolute value written as negative ("|DM| = -1.178").
- **No variance estimate.** Each question ran once, so variation between runs is not measured.

## Limitations
- Data are retrospective, aggregate and all-bank. There is no borrower, demographic, regional or bank-level data, and macro variables end at 2025Q4.
- Forecasts are one quarter ahead only. No improvement over naive is statistically significant over the full sample.
- Capital results are illustrative incremental sensitivity for hypothetical banks. They are not a regulatory stress test, not equivalent to DFAST or CCAR, and not a forecast of any bank's capital.
- The AI analyst's verifier checks cited values, stray numbers, labels and forbidden claims. It does not check units, attribution or reasoning; attribution was reviewed by hand in the evaluation.

## Running locally
Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/), and Python 3.12 (`uv python install 3.12`). On macOS, XGBoost needs the OpenMP runtime: if `import xgboost` fails with a `libomp` error, run `brew install libomp`.

```bash
uv sync --all-groups                     # dependencies pinned in uv.lock
uv run capitallens-ingest run            # download Federal Reserve source files (with manifests)
uv run capitallens-process build         # cleaned quarterly panel, DuckDB and Parquet
uv run capitallens-model research        # research findings -> reports/research/
uv run capitallens-model train           # backtests and model artifacts -> models/, reports/
uv run pytest -q                         # offline test suite
uv run streamlit run app/streamlit_app.py   # dashboard at http://localhost:8501
```
- **Raw data are not committed.** Data, model artifacts and reports are gitignored, so a fresh clone must run the ingestion and build steps above. Download manifests in `data/manifests/` record each source URL and SHA-256.
- **Optional AI analyst:** copy `.env.example` to `.env` and set `GEMINI_API_KEY`. A free-tier key is sufficient. The analytics pages work without it, and Gemini is called only when you submit a question.
- **Command-line agent:**
  - `uv run capitallens-agent check` shows the configuration without calling the API.
  - `uv run capitallens-agent tools` lists the controlled tools.
  - `uv run capitallens-agent ask "What is the latest charge-off forecast?"` calls Gemini.

## Documentation
| Document | Contents |
|---|---|
| [`DATA_SOURCES.md`](docs/DATA_SOURCES.md) | Sources and licensing review |
| [`METHODOLOGY.md`](docs/METHODOLOGY.md) | Modelling methodology |
| [`RESEARCH_FINDINGS.md`](docs/RESEARCH_FINDINGS.md) | Research findings |
| [`CAPITAL_SENSITIVITY.md`](docs/CAPITAL_SENSITIVITY.md) | Capital sensitivity engine |
| [`AGENT.md`](docs/AGENT.md) | AI analyst design |
| [`AGENT_EVALUATION.md`](docs/AGENT_EVALUATION.md) | Live evaluation results |
| [`DECISIONS.md`](docs/DECISIONS.md) | Design decisions and open issues |
| [`LEARNING.md`](docs/LEARNING.md) | Learning notes |

## Screenshot gallery
- [Historical trends](screenshots/historical-trends.png)
- [Economic indicators](screenshots/economic-indicators.png)
- [Model backtesting](screenshots/model-backtesting.png)
- [Capital Stress Lab inputs](screenshots/capital-stress-lab.png)
- [Data governance](screenshots/data-governance.png)

## Data terms
- **Sources:** Federal Reserve Board publications only. Per the Board's [disclaimer](https://www.federalreserve.gov/disclaimer.htm), its information is public domain unless otherwise indicated, and the Board should be cited as the source. The project migrated away from FRED/ALFRED because their terms restrict machine-learning use and storage.
- **No redistribution:** this repository contains code, documentation, download manifests and two small test fixtures. It does not redistribute processed datasets.
- **Third-party series:** unemployment and CPI inflation were originally published by BLS, and GDP and income growth by BEA, all as republished in the Fed file. Third-party series (ICE, Bloomberg, Cboe, Freddie Mac) are excluded. See `docs/DATA_SOURCES.md` for attribution and the open questions.
