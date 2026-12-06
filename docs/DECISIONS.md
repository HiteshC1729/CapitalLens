# Architecture Decisions

Status labels: Verified (checked), Assumption, Open.

## D1. Python 3.12 with uv
- Decision: CPython 3.12 managed by uv (0.13.9); project venv at `.venv`.
- Verified: on 2026 PyPI metadata, pandas, numpy, duckdb, pyarrow, scikit-learn, statsmodels, scipy, xgboost and ruff publish macOS arm64 wheels. langgraph, google-genai, pydantic, streamlit, plotly, pytest and jupyterlab are pure-Python wheels. numpy and scipy require Python >=3.12, which fixes our floor.
- Not yet verified: that the full set resolves together, and whether xgboost needs a system OpenMP library (libomp) at runtime. Check at first install.
- Rejected: Poetry, conda (heavier, no benefit here); Python 3.13 (more wheel risk, no need).

## D2. Dependency groups
`dev`, `research`, `ml`, `agent`, `app` in `pyproject.toml`. Lower bounds only until `uv.lock` is generated. Not installed yet.

## D3. Forecast problem
Quarterly credit card net charge-off rate, one quarter ahead. Benchmark: naive persistence. Primary: Ridge. Challenger: XGBoost, subject to data sufficiency (small quarterly samples favour simple models).

## D4. Validation
Expanding-window, time-ordered. Leakage prevention: publication lags, revisions, train-fold-only preprocessing.

## D5. Storage
DuckDB and Parquet. Raw data immutable and gitignored; `data/manifests/` tracked and records source URL, retrieval date and file hash.

## D6. Execution
Local only. Cloud deployment deferred.

## D7. Directory layout
Top-level `models/` holds trained artifacts and `reports/` holds generated evaluation outputs, both gitignored. `src/capitallens/models/` holds model code. The same name for two purposes is a known source of confusion, accepted because requested.

## D8. Agent guardrails
Gemini accesses numbers only through registered tools. A verifier checks numeric claims against tool outputs. All calls are logged under `audit/`.

## D9. Standing approvals (2026-12-06)
- Decision: the user granted standing approval for routine in-workspace development (file edits, scripts, tests, declared-dependency installs, official public downloads, data processing, model training, read-only Git). Rules are in `AGENTS.md` under Security.
- Still requires approval: suspicious content, untrusted code, destructive or out-of-workspace actions, system-level changes, credentials or paid services (including first Gemini call), commit/push/deploy, scope or architecture changes, downloads over 2 GB, sources that prohibit automation.
- The global `~/.kiro/steering/security.md` is unchanged and takes precedence.

## Phase 1 decisions (approved 2026-12-06)
Details and evidence: `docs/DATA_FEASIBILITY.md`, `docs/DATA_SOURCES.md`.

### D-A. Explicit forecast origin; information available at that date only
- Decision: every forecast has a stated origin date and may use only values published on or before it. Vintages and publication lags are investigated for **all** material predictors, not only the target.
- Status: acquisition and measurement done in Phase 2 (`docs/INGESTION_SPEC.md`). The origin convention itself (publication date of quarter *t*, predicting *t+1*) is **not yet fixed in code**. Feature design must implement it.
- Evidence (historical, from a now-excluded vintage source): charge-off and delinquency figures appear several weeks after quarter end; macro series earlier. Figures removed with the source (see `DATA_SOURCES.md`, section 5).
- Limit: real-time history for the target was only partial even in the excluded source. Superseded: no point-in-time dataset is built (P32-9).

### D-B. Primary target
Seasonally adjusted CORCCACBS (annualized net charge-off rate, all commercial banks).

### D-C. Sample period
Start from 1991Q1 where compatible (DRCCLACBS begins 1991Q1). Keep COVID observations. Evaluate their impact in a separate sensitivity analysis. Not implemented yet.

### D-D. Two feature sets
An ordinary forecasting set and a scenario-compatible set (only variables the DFAST scenarios supply). Not implemented yet.

### D-E and D-I. Access terms and automation
- FRED/ALFRED (historical): accessed with pacing in Phase 2. Their terms were later read and found to prohibit machine-learning use and storage (P31-1).
- Federal Reserve Board: site disclaimer says its content is public domain unless marked, with citation requested [V].
- FFIEC: no robots.txt, and the legal notice has no usage terms [V]. It neither prohibits nor authorizes automation. **Bulk FFIEC acquisition is not automated.** Decide before Phase 3 whether to use the account-based Public Web Service or manual download.
- Only hosts listed in `configs/sources.toml` may be contacted.

### D-F. Holding-company mapping
Deferred. Not investigated.

### D-G. Keyless FRED access
Historical: keyless access was used in Phase 2. Superseded by P32-1 (no FRED access).

### D-H. Capital engine scope
Simplified capital sensitivity only, not a regulatory capital model. Not implemented yet.

### D-J. Cleanup
Done after verifying all 31 sample hashes and zip integrity: removed six extracted FFIEC folders (about 250 MB) and seven temporary scripts in `/tmp`. Original zips, manifest and the other samples remain.

## Phase 2 decisions (2026-12-06)
- **P2-1 Standard library HTTP.** No new dependency (`requests` is not declared). Retries, backoff, timeout, allowlist, size cap and rate limit are about 150 lines and unit-tested against a local server.
- **P2-2 Content-addressed immutable raw store.** Files are named by UTC retrieval time and SHA-256 prefix and set read-only. Same bytes are never written twice.
- **P2-3 Manifest changes only on new content.** Run logs are separate, so reruns leave manifests and reports byte-identical.
- **P2-4 Failed validation is quarantined.** Such bytes go to `data/raw/_quarantine/` and never enter a manifest.
- **P2-5 ALFRED zips are unpacked and the CSV is stored.** Zips embed a creation timestamp that would change every hash.
- **P2-6 Per-host User-Agent.** FRED hosts drop custom agents and accept Python's default. The Fed returns HTTP 403 for Python's default. Each host has its own policy in config. Both are honest strings, not browser impersonation.
- **P2-7 Vintage download limits. (Superseded by P3-8, then removed in Phase 3.2.)** Large vintage requests had to be split.
- **P2-8 No processed data yet.** `data/processed/` is unused. No imputation or transformation was done.
- **P2-9 Dependencies.** `uv lock` resolved 162 packages for all declared groups. Only core plus `dev` were installed (22 packages, wheels only, `--no-build`). Locked versions: pandas 3.1.2, numpy 2.5.5, pydantic 2.14.4, pydantic-settings 2.16.4, duckdb 2.0.1, pyarrow 26.0.1, pytest 9.2.0, ruff 0.17.6. `uv.lock` is kept.

## Phase 3 decisions (2026-12-06)

- **P3-1 FRED terms read; a conflict with planned modelling was found.** FRED's terms prohibit use "in connection with the development or training of any software program or system or machine learning". Personal non-commercial use is allowed. See `DATA_SOURCES.md`. **Decision needed from the user before Phase 4:** (a) obtain the underlying series directly from the Federal Reserve Board, BLS and BEA, (b) seek FRED's written clarification, or (c) accept the risk for private research. Phase 3 trains no model, so it proceeded. Redistribution stays blocked.
- **P3-2 Forecast origin (resolves D-A).** `O_q` = the later of the first-publication dates of CORCCACBS and DRCCLACBS for quarter `q`. Information set = ALFRED values valid on `O_q`. Horizon = next quarter. Documented with a worked example in `METHODOLOGY.md`.
- **P3-3 Training labels.** A row is usable at origin `q` only if its label was published on or before `O_q`. Labels in a back-test must be as known on `O_q`. Function `validation.usable_training_rows`.
- **P3-4 Evaluation target.** Primary: first release of `q+1`. Secondary: latest revision. Both stored.
- **P3-5 Two datasets, labeled. (Point-in-time dataset removed in Phase 3.2, P32-9.)** A: `retrospective_latest_revised` (hindsight bias, column `bias_warning`). B: a point-in-time dataset limited to the period the excluded vintage source covered. No earlier vintages were fabricated.
- **P3-6 Strict aggregation, no filling.** Quarterly values require all months. Unemployment and CPI 2025Q4 are missing. A diagnostic two-month mean is stored separately and never used. Alternative (use partial means) rejected: it would silently change definitions and the Fed's own estimate (4.5) is not reproducible from the published data.
- **P3-7 Aggregation conventions follow the Fed's definitions.** Monthly: mean of three. Daily prime rate: mean of monthly means. Growth: annualized compounded. Verified to reproduce the Fed's history to rounding.
- **P3-8 Prime rate in point-in-time features. (Removed in Phase 3.2.)** A full vintage reconstruction was built and validated, then removed with the excluded source.
- **P3-9 Thirteen candidate features, not selected by fit.** Chosen on economic grounds. Feature selection with evaluation data is forbidden. See `FEATURE_CATALOG.md`.
- **P3-10 Scenario-compatible set = 8 direct or derived features.** Charge-off lags (recursive) and delinquency (unavailable) are excluded from the scenario table. Handling of the recursive set is a Phase 4 decision.
- **P3-11 Validation inside the build.** The build refuses to write outputs if causality, target alignment, point-in-time or scenario checks fail. Mutation tests show the checks fail when the code is deliberately broken.
- **P3-12 Provenance from the same rows as the data.** The "newest vintage used" recorded for each origin is computed from the rows that were actually selected, so a selection bug cannot hide behind separate provenance logic (found and fixed through mutation testing).
- **P3-13 Reproducible storage.** Parquet written with fixed options (identical data gives identical bytes). DuckDB rebuilt from Parquet. Processing manifest has no timestamps and records the SHA-256 of every input and output.
- **P3-14 Notebook outputs are not tracked.** The tracked notebook has no outputs (a test enforces it). The executed copy is in the gitignored `reports/`.
- **P3-15 Dependencies.** Installed the declared `research` group (95 packages, all prebuilt wheels, `--no-build`) for JupyterLab and Plotly. scipy and statsmodels came with the group and are unused in Phase 3. No undeclared package was added.

## Phase 3.1 decisions (2026-12-06): licensing and source resolution

Verified text versus legal interpretation is separated in `DATA_SOURCES.md` section Phase 3.1. **None of this is legal advice.**

- **P31-1 FRED/ALFRED are not a permissible modelling source.** The terms prohibit using FRED content "in connection with the development or training of any software program or system or machine learning" for **all** uses, including personal and non-commercial. A "Public Domain: Citation requested" series label (all 7 of ours) does not lift this. Private use does not resolve it. Clause (p) also prohibits storing or incorporating FRED content in "any database". Decision: stop expanding FRED/ALFRED use. Treat existing FRED/ALFRED downloads as a temporary development corpus to be replaced and deleted.
- **P31-2 Use the Federal Reserve Board's own data for three series.** The Board's CHGDEL and H.15 packages matched the previously used copies of the charge-off, delinquency and prime-rate series. Board website content is public domain unless otherwise indicated, with citation requested. Residual legal question: whether the Fed's copy is clear while FRED's copy of the same numbers is restricted [L].
- **P31-3 RTDSM considered for macro vintages (not adopted).** It matched the earlier reconstruction, but its terms were unresolved ("All rights reserved", no terms page). Superseded by P32-1.
- **P31-4 Real disposable personal income has no vintage source yet.** RTDSM has only nominal NDPI. BEA's API needs a registered UserID (user action). Options: BEA latest values with pseudo real-time timing, drop `real_dpi_growth`, or derive from NDPI and a deflator in RTDSM [A, not tested].
- **P31-5 Fallback methodology for charge-offs and delinquency.** No vintage archive exists outside the excluded source. Use estimated publication timing on latest-revised Fed data, accept the residual revision bias, and label datasets accordingly. Do not claim point-in-time correctness for the target. (Implemented in Phase 3.2 as quarter end + 60 days.)
- **P31-6 Fed stress-test files are mostly usable but not uniformly public domain.** The scenario files include ICE Data Indices (BBB yield, "used with permission"), Bloomberg/Dow Jones, Cboe VIX and Freddie Mac data. We use only five Fed-attributed variables. Decision: keep only those five in stored tables and fixtures, and drop the four third-party columns from `dfast_scenarios`.
- **P31-7 Architecture survives.** Only the source layer changes (Fed SDMX adapter, RTDSM adapter, BEA/BLS latest-value adapters). Core processing, features, validation, storage and SQL are reusable.
- **P31-8 Fixtures.** FRED/ALFRED fixtures and third-party DFAST columns were replaced with synthetic data or Fed-only slices before the first commit. None appears in the Git history.
- **P31-9 No data was redistributed and nothing was committed.**

## Phase 3.2 decisions (2026-12-06): direct-source migration

User decision: a clearly labelled retrospective or hybrid methodology is acceptable for the MVP. Strict point-in-time reconstruction is not required.

- **P32-1 Fed-only sources.** Charge-offs, delinquency and prime from the Federal Reserve Board's CHGDEL and H.15 packages. Macro variables from the Fed's stress-test historical file. FRED, ALFRED, BLS, BEA, the Philadelphia Fed Real-Time Data Set and all FFIEC, NY Fed and Philadelphia Fed data are not used.
- **P32-2 Prefer the Fed historical file for macro variables (done).** It supplies all four macro inputs in the forms we need, with stated definitions, no extra adapter and no unresolved source. Cost: ends at 2025Q4 and has one vintage. Accepted.
- **P32-3 Sentinel-safe parsing.** The Fed's `-9999` "no data" value is read only through `OBS_STATUS`. XML with entities is refused. Packages are read in memory with size limits.
- **P32-4 Restricted scenario variables dropped.** Keep 10, drop 6 (ICE, Freddie Mac, Bloomberg and Cboe series, and two Z.1 indices with unstated inputs). Dropped before any value is stored. Raw Fed files stay unmodified and gitignored.
- **P32-5 Three dataset kinds, kept apart.** Retrospective (A), estimated availability (B'), and genuine point in time (C, not built). B' has identical features to A plus **assumed** timing, labelled estimated everywhere (`timing_note`, `availability_assumptions.verified_release_dates = False`). Estimated lags are not release dates. B' does not remove revision bias, and no document may say it does.
- **P32-6 Estimated origin = quarter end + 60 days.** From the Fed's statement that CHGDEL data are available "approximately sixty days after the end of the quarter". Other input lags are unverified assumptions.
- **P32-7 Feature set not reduced.** All 13 candidates remain computable for the 139 complete labeled rows. Features that need macro variables are missing for 2026Q1 to 2026Q3. The two labeled 2026 rows can be used only with a reduced feature set (7 of 13).
- **P32-8 Point-in-time code kept as infrastructure.** `pointintime.py`, `realtime.py`, `vintages.py` and their synthetic tests remain. The production build does not call them. All ALFRED download code (form handling, chunked acquisition, vintage report) was removed.
- **P32-9 Own vintage archive going forward.** Each ingestion run stores a new immutable version when a Fed package changes. Re-running quarterly yields genuine vintages from now on. A point-in-time dataset needs a long archive, so it is a long-term route only.
- **P32-10 Isolation, then deletion.** FRED/ALFRED-derived files were first isolated under `data/_restricted/`, then permanently deleted after user confirmation (Phase 4/5). The directory no longer exists.
- **P32-11 Synthetic fixtures.** Restricted real-data fixtures were replaced by synthetic generators (`tests/synthetic.py`) whose restricted columns carry unmistakable `9999.x` sentinels so any leak is detectable. Two Fed-authored fixtures (nine-quarter paths, bank results) remain.
- **P32-12 Compliance tests.** Tests fail if a restricted variable is re-admitted, if the config points at FRED, if a restricted provider directory reappears, or if any processed table has a restricted column. Verified by mutation.
- **P32-13 Estimated availability.** Superseded or removed: the FRED/ALFRED lag statistics (publication lags, revision sizes) are no longer used in the production datasets. Earlier phase documents that quote them are historical.

## Phase 4/5 decisions (2026-12-06): research and modelling

- **P45-1 Source restrictions in AGENTS.md approved by the user.** `data/_restricted/` permanently deleted (114 files, 13 MB) after its path and contents were verified.
- **P45-2 Three configurations, fixed before any backtest.** `full` (13 features), `reduced` (7 credit and prime features, usable to 2026Q3) and `scenario` (8 scenario-supplied features, no charge-off inputs).
- **P45-3 Target transform.** `full` and `reduced` model the change `y_{q+1} - nco_q`, which makes persistence the zero point and lets trees handle levels outside the training range. `scenario` models the level, because it has no charge-off input.
- **P45-4 Backtest.** Expanding window, refit at every origin from 2003Q1. Training rows must have an estimated label date no later than the origin date, which under the 60-day convention means origins up to `q-1`. Scaling and Ridge's penalty choice (time-ordered 5-fold inner CV) are fitted inside each training window. Common evaluation window: origins 2003Q1 to 2025Q4 (92 forecasts) for all configurations.
- **P45-5 Selection rule.** Lowest RMSE on the common window, and it must beat naive, otherwise naive. Results: `reduced` gives Ridge (RMSE 0.888 times naive), `full` gives GBT (0.974), `scenario` gives naive, so that configuration is rejected and no scenario projections are made.
- **P45-6 XGBoost substitution.** XGBoost 3.4.1 installed, but it cannot load without the system OpenMP runtime (`brew install libomp`), which needs approval. Substitute: scikit-learn `HistGradientBoostingRegressor` with the same constraints. The code uses XGBoost automatically when it can load (`estimators.xgboost_available`).
- **P45-7 No statistically significant gain over naive** (all |DM| < 2). Reported as such.
- **P45-8 Uncertainty band.** Empirical 10th to 90th percentile of the selected model's backtest errors. Not a model-based interval.

## Phase 6 decisions (2026-12-06): XGBoost and capital sensitivity

- **P6-1 `libomp` installed (user approved).** XGBoost 3.4.1 loads and is deterministic (fixed seed, `n_jobs=1`).
- **P6-2 Explicit estimator set.** `configs.MODELS = (ridge, gbt, xgboost)`. A missing library raises an error; no silent switching. The estimator identity is recorded per result. Supersedes P45-6.
- **P6-3 Selection after rerun.** Reduced: Ridge (0.888 times naive). Full: XGBoost (0.921), replacing GBT (0.974). Scenario: still rejected. Headline forecast unchanged (reduced Ridge, 3.595% for 2026Q4). No significant gains (|DM| < 2).
- **P6-4 Capital engine scope.** Card losses only, fixed exposure and RWA, incremental losses only hit CET1, optional pass-through. Hypothetical banks only (validation rejects `hypothetical=False`). Labelled "illustrative capital sensitivity".
- **P6-5 Multi-quarter baselines.** A one-quarter model forecast spread over several quarters must carry an explicit assumption. Validation rejects it otherwise.
- **P6-6 Fed benchmark.** Use the Fed's published 2026 severely adverse aggregate card loss rates (quarterly, converted ×4 to annualized) as a stressed path. The Fed's published capital ratios are shown separately as reference, never mixed with our numbers.

## Phase 7 decisions (2026-12-06): AI risk analyst

- **P7-1 Fed benchmark relabelled** "benchmark-inspired illustrative sensitivity" (loss definitions and populations not verified as comparable). Every capital result carries `result_type`: incremental sensitivity, not a capital forecast.
- **P7-2 Single-agent LangGraph workflow:** scope, plan, execute, draft, verify, revise (once). Bounded at 4 planning rounds and 8 tool calls. No multi-agent design, no vector store.
- **P7-3 Twelve typed tools** wrap existing modules. No shell, SQL, filesystem or code tool.
- **P7-4 Deterministic verification** of numbers (call_id + path, rounding tolerance) and of finding labels. Code writes sources, periods and disclosures.
- **P7-5 Deterministic scope guard** for unsupported analyses (generations, borrower-level, demographic or regional breakdowns, named banks).
- **P7-6 Default model `gemini-4-hydrogen`** (configurable), manual function calling, temperature 0. Key only via `Settings` from `.env`.
- **P7-7 Live API use not yet approved.** All tests run offline with a scripted LLM.

## Phase 7.1 decisions (2026-12-06): live evaluation
- **P71-1 Predefined, code-graded evaluation.** Expected outcomes were fixed before the live run, from offline tool outputs. Gemini does not grade itself. Numerical verification (the verifier) is reported separately from facts, reasoning and disclosure checks.
- **P71-2 One run per question, results kept as recorded.** Failures are not rerun or discarded. Infrastructure failures are reported as not evaluable.
- **P71-3 Significance disclosure scoped to the full sample.** "All |DM| < 2" was false for some 8-18-forecast sub-periods (for example reduced Ridge in the tightening period, DM -2.21). The text now says full-sample gains are not significant and short sub-periods are not reliable evidence. The verifier still rejects any claim of significance.
- **P71-4 Gemini function responses use role `user`.** Role `tool` was rejected with HTTP 400, which silently disabled every second planning round.
- **P71-5 LLM failures are surfaced.** `AgentReport.workflow_errors` records them. A run with no evidence and an LLM error is `failed`, never a verified "unsupported" answer.
## Phase 7.2 decisions (2026-12-06): free-tier re-evaluation
- **P72-1 Default model `gemini-3.5-flash-lite`**, free tier only (user confirmed no billing account). Configurable. Thinking level `medium`, as Google recommends for tool use. Sampling parameters removed (deprecated).
- **P72-2 Client-side request limiter** shared by all calls: 6 RPM, 150K TPM, 120-request cap, at most 2 retries (20 s, 60 s, or the server's hint), stop on daily quota, authentication or persistent 429.
- **P72-3 New status `incomplete`**: numbers verified, but an LLM call failed or a limit cut the run short. Never reported as `verified`.
- **P72-4 Function responses echo the provider call id** (Google migration guidance for Gemini 3.5+).
## Phase 8 decisions (2026-12-06): Streamlit application
- **P8-1 Multipage app** (`st.navigation`) in `app/`: six pages under `app/views/`, presentation helpers in `app/cl_app/`. Pages call `src/` functions and read existing artifacts. No financial calculation in UI code; the Stress Lab builds only the input rate path and calls `capitallens.stress.api`.
- **P8-2 Caching:** `st.cache_data` for artifacts and engine results; `st.cache_resource` only for the shared request limiter. No credentials cached.
- **P8-3 Analyst safety:** Gemini only on form submit; repeated questions served from the session unless "ask again" is ticked; interrupted requests are reported, never retried; four displayed outcomes (verified, incomplete, failed, refused).
- **P8-4 Local only:** server bound to localhost, Streamlit usage statistics disabled. No deployment.
- **P8-5 Lint:** long UI strings in `app/` and `tests/app/` exempt from E501.
## Open issues
- **No screenshots in Phase 8:** no browser is installed locally and adding Playwright would be an undeclared dependency.
- **Answer depth:** the Flash-Lite answers are correct but thin (Phase 7.2). Prompting for completeness is a possible next step and was not attempted.
- **First-draft verification issues are not kept** when a revision succeeds, so verifier false positives on first drafts cannot be audited.
- **Datasets are retrospective.** Revision and hindsight bias are present and not eliminated. Every result must be labelled retrospective (P32-5).
- **No genuine point-in-time dataset.** Needs a permitted vintage source or a long archive of our own (P32-9).
- **Macro variables end at 2025Q4** in the Fed historical file. The three most recent origins lose 6 features (P32-7).
- **Legal questions remain** [L] (see `DATA_SOURCES.md`, "Remaining restrictions"): using BLS and BEA numbers as republished by the Fed; BLS, BEA and Philadelphia Fed terms are unread or unresolved. Do not redistribute processed data.
- Handling of the recursive scenario features (charge-off lags) is a modelling decision.
- Whether the sample supports XGBoost is unknown until modelling.
- FFIEC access method undecided (D-E). Holding-company mapping deferred (D-F). Streamlit key handling deferred.
