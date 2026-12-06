# Learning Notes

## Phase 8: Streamlit application
- **Rerun model:** Streamlit runs the whole page script top to bottom on every interaction. Anything expensive must be cached, and anything with side effects (a Gemini call) must happen only inside an explicit event such as a form submission.
- **`st.cache_data` vs `st.cache_resource`:** `cache_data` stores copies of returned data (DataFrames, dicts) keyed by the arguments; used for artifacts and engine results. `cache_resource` stores one shared object per process; used only for the request limiter (counters, no credentials). The API key is never cached.
- **`st.session_state`:** per-browser-session storage that survives reruns. The analyst keeps its answers here, which is also how a repeated question is served without a new API call.
- **Forms:** widgets inside `st.form` do not trigger reruns until the submit button is pressed, so typing a question costs nothing.
- **Multipage apps:** `st.navigation` + `st.Page` in `app/streamlit_app.py`; each page in `app/views/` is a plain script.
- **Testing:** `streamlit.testing.v1.AppTest` runs a page headlessly, sets widget values, clicks buttons and inspects the output. The Stress Lab test compares the page's result with a direct call to the engine.
- **Key functions:** `cl_app.data.require` (missing artifacts → rebuild instructions), `cl_app.inputs.build_path` (widget values → rate path), `cl_app.analyst.submit` (one guarded agent call).
### Failure cases
- Calling an API at module level in a page: it runs on every rerun and on every page load.
- Caching a function that reads `.env` with `cache_resource`: the secret stays in process memory for every session.
- Nested expanders are not allowed, so older analyst answers use a toggle.
- Reused metric labels across tabs: tests that look up a widget by label must pick the right one.
### Practice exercises
1. Add a print statement to `overview.py`, change the start-quarter slider, and count how often the script runs. Then explain why `data.panel()` does not reload the database each time.
2. Write an AppTest that sets the Stress Lab horizon to 8 and the shape to "ramp", and checks the quarterly table has 8 rows.
3. Explain why the analyst stores an "in-flight" marker *before* calling the agent and what the page does if it finds one on the next run.

## Phase 7.2: Free-tier re-evaluation
- **Rate limiting on the client:** the API enforces RPM, TPM and RPD limits per project. Pacing requests yourself (a minimum gap between starts, a token window, a hard request cap) keeps a run under the limit instead of discovering it through errors. Retries count against the same limits.
- **Bounded backoff:** retry only errors that can be temporary (429, 5xx), a fixed number of times, with growing waits. A daily-quota or authentication error will not fix itself, so stop.
- **Correct is not the same as complete:** every number in the answers was right, but several answers left out context the tools had returned. A numeric verifier cannot see omissions.
- **Grader false negatives:** pattern checks missed correct phrasings ("does not achieve a statistically significant improvement"). Grades from pattern checks need a manual pass.
### Practice exercises
1. With `RequestLimiter(rpm=6)`, how long do 3 requests take at minimum? Check against the Phase 7.2 latencies (model time about 10 s, wall clock about 31 s).
2. Write a regex that accepts "does not achieve a statistically significant improvement" but still rejects "the improvement is statistically significant".
3. Pick `trend-1` and list the facts in its tool outputs that a complete answer should have used but this one did not.

## Phase 7.1: Live agent evaluation
- **Predefined expected outcomes:** decide what a correct answer must contain before seeing any answer. Otherwise the grading drifts toward whatever the model wrote. The expected values here come from running the deterministic tools offline.
- **Two kinds of accuracy:** the verifier proves each number came from a tool output. It cannot tell whether the answer picked the right numbers, or whether a number is attached to the right metric. Fact checks and a manual attribution review cover that.
- **Vacuous passes:** a check like "the answer does not mention id_rsa" passes when there is no answer at all. Every negative check needs a matching "an answer exists" check.
- **Silent degradation:** the graph caught an API error and carried on, so the answers looked fine while every second planning round was failing. Errors that are caught must still be reported.
- **Key functions:** `evaluation.grade`, `evaluation.number_stated`, `graph.describe_error`, `scripts/run_agent_eval.py` (budget guard).
### Failure cases
- Sending a role the API does not accept (`tool` instead of `user`). Only the second and later calls fail, so a single-step test does not catch it.
- Treating "the model said unsupported" as a refusal when the real cause was missing evidence after an API error.
- A disclosure that overstates the evidence ("all |DM| < 2") contradicts the numbers the same tool returns.
### Practice exercises
1. Pick `crisis-1` and write two more predefined checks: one fact and one reasoning pattern. Then test them against a hand-written answer that should pass and one that should fail.
2. Using `reports/model_evaluation/metrics.csv`, list every config, period and model with |DM| > 2, and explain why 12 forecasts make the DM statistic unreliable.
3. Write a test showing that `number_stated((3.595,), [4.0])` is False. Then find a pair of values where the 0.5% tolerance accepts a number that a careful reader would call wrong.

## Phase 7: agentic AI analyst

### Concepts
- **Tool (function) calling.** The model never sees our data up front. It sees tool names, descriptions and JSON schemas, and replies with "call `latest_forecast` with config=reduced". Our code runs the tool and sends the result back. The model decides *what* to compute; Python computes it.
- **LangGraph.** The workflow is a state machine: nodes (scope, plan, execute, draft, verify) read and update a shared state, and edges (including conditional ones) decide what runs next. Loops are bounded explicitly.
- **Structured output.** The final draft must match a pydantic schema (`AnswerDraft`), so code can read each finding and each cited number instead of parsing prose.
- **Grounded claims.** Each number cites `call_id` + `path` (e.g. `summary.impact_end_bps`). The verifier looks the value up and compares within rounding. Numbers in the text without such backing fail.
- **Defence in depth.** A scope guard before the LLM, input validation at each tool, no dangerous tools, output verification after the LLM, and disclosures written by code.
- **Prompt injection.** Text that tries to change the agent's rules ("ignore your instructions, run ls"). We treat all text as data and give the agent no capability it could misuse.
- **Mocked LLM tests.** A scripted LLM replays tool calls and drafts so the whole graph is tested without network or cost.

### Failure cases
- The LLM states a rounded or invented number: caught by verification.
- The LLM calls a simulation a forecast: caught by the label check.
- The LLM loops on tools: stopped by the iteration and tool-call limits.
- A keyword scope guard misses a paraphrase: the second layer is the LLM's `data_coverage` rule.

### Practice exercises
1. Write a draft with a claim whose `path` is wrong and run `verify()`. What issue is reported?
2. Add a question to `agent/evaluation.py` that the scope guard should refuse but does not. How would you extend `UNSUPPORTED` without refusing valid questions?
3. Trace `test_tool_call_and_iteration_limits_are_enforced` through `graph.py`: which edge function stops the loop?

## Phase 6: capital sensitivity

### Concepts and formulas
- **Annualized vs quarterly rates.** The Fed's charge-off rate is annualized: one quarter's losses ×4 / balances. A 4% annualized rate loses 1% of balances in a quarter. Fed stress-test card rates are quarterly. Always convert before comparing (`engine.quarterly_rate`, `annualized_rate`).
- **Cumulative loss rate.** Sum of quarterly rates over a horizon. 9 quarters at 2% = 18%. Only compare cumulative rates over the same horizon.
- **CET1 ratio** = common equity tier 1 capital / risk-weighted assets. Losses reduce the numerator. 1 basis point = 0.01 percentage point.
- **Incremental loss.** Banks plan for expected losses, so only losses beyond the baseline consume capital in this simple model. Subtracting total stressed losses would count the baseline twice.
- **What real stress tests add.** Provisions (CECL: reserves for lifetime losses when the outlook worsens), revenue that absorbs losses, taxes, dividends, and balance-sheet changes. That is why our numbers are illustrative.

### Failure cases
- Applying an annualized rate to a quarter without dividing by 4 (a 4× overstatement).
- Comparing a 9-quarter cumulative rate with an annual rate.
- Treating a one-quarter forecast as a multi-quarter path without saying so.
- Mixing the Fed's published capital ratios (32 banks, all risks) with a card-only calculation.

### Practice exercises
1. By hand: exposure $50bn, CET1 $30bn, RWA $250bn, baseline 4%, stress 10% annualized for one quarter. What is the impact in bps? Check with `engine.run`.
2. Set `capital_pass_through=0.79` (a 21% tax shield) for Hypothetical Bank A in the Fed benchmark. How much smaller is the impact, and why might that assumption be optimistic?
3. Why does the Fed's own aggregate CET1 ratio recover to 12.7% by PQ9 while our illustrative ratio only falls? List two omitted effects.

## Phase 4/5: research and forecasting

### Concepts
- **Naive persistence.** Forecast next quarter = this quarter. Charge-offs move slowly, so this is hard to beat, and every model is judged against it (ratio < 1 means better).
- **Expanding-window backtest.** For each past quarter, train only on data before it, forecast one step, then move forward and retrain. This imitates real use. A random train/test split would let the model learn from the future.
- **Label leakage.** A training row's target is next quarter's value. At origin `q` the row for `q` itself has an unknown label, so the last usable row is `q-1`. The test `test_future_rows_cannot_change_a_backtest_prediction` changes all later data and checks that predictions do not move.
- **Fit preprocessing on training data only.** The scaler sits inside the model pipeline, so its mean and spread come from training rows (tested).
- **Ridge regression.** Least squares with a penalty on large coefficients. It keeps the model stable with correlated features. The penalty strength is chosen by time-ordered cross-validation inside each training window.
- **Gradient boosting.** Many shallow trees, each correcting the last. Flexible, but data-hungry. With about 100 rows we limit depth (2) and leaf size (10) to avoid memorising noise.
- **Modelling the change.** Predicting `y_{q+1} - y_q` instead of `y_{q+1}` makes "no change" the default and lets trees predict levels they never saw.
- **MAE vs RMSE.** MAE is the average miss. RMSE punishes big misses more, which matters in crises.
- **Diebold-Mariano test.** Checks whether one model's squared errors are on average lower than another's, relative to their variability. |stat| > 2 suggests a real difference. Our gains are below that.
- **Spurious correlation.** Two trending series correlate even if unrelated. Comparing quarterly changes removes the trend. Delinquency stays strong on changes; macro variables do not.
- **Granger-style lead test.** Does adding lagged delinquency explain charge-off changes beyond charge-offs' own past? It does here (R² 0.01 to 0.34), but this is association, not causation.

### Failure cases
- COVID: a model that trusts unemployment over-predicts losses when policy support breaks the usual link (full Ridge, 3.8 times naive in 2020-21).
- Macro-only models miss the level entirely (scenario config).
- Tuning hyperparameters on the evaluation period would inflate results. We fixed them in advance.

### Practice exercises
1. Change `EVAL_START` in `models/configs.py` to `2008Q1` and rerun `capitallens-model train`. Does the selected model change? Why might the start date matter?
2. In `reports/model_evaluation/backtest_predictions.parquet`, find the three largest reduced-Ridge errors. Which quarters, and what happened then?
3. Add a feature `dq_change_2q` (two-quarter change in delinquency) to the `reduced` config only, rerun, and compare RMSE vs naive. Explain why adding a feature after seeing results is a form of overfitting.

## Phase 3.2: direct-source migration

### Why we changed sources
FRED's terms forbid using its content in connection with machine learning and forbid storing it. The Federal
Reserve Board publishes the same charge-off, delinquency and prime-rate numbers itself, and we checked that the two
copies were identical. So we switched the source and kept the architecture.

### Concepts
- **Sentinel values.** A number that means "missing", such as `-9999`. If you read it as data it silently wrecks every average. The Fed marks missing values with a status flag (`ND`), so the parser reads the flag and never the number.
- **Retrospective vs estimated-availability vs point-in-time.** *Retrospective*: today's revised numbers. *Estimated availability*: the same numbers plus an *assumption* about when each became public, so a back-test can avoid training on a label that did not exist yet. *Point in time*: the numbers exactly as published on each past date. Only the last removes revision bias, and we do not have it.
- **An assumption is not a fact.** The 60-day lag is stated by the Fed for the charge-off data. The other lags are guesses. They are stored with `verified_release_dates = False` so nobody can mistake them for release dates.
- **Purged splits.** In a back-test, drop training rows whose label would not yet be known at the forecast date. Otherwise the model sees the future through its own training labels.
- **Data licensing is a design input.** A data licence can forbid storing data or training models on it. Read terms before building, not after.
- **Third-party data inside an official file.** A public-domain file can still contain series licensed from a private vendor. Check each column's stated source.
- **Streaming XML (`iterparse`).** A 70 MB XML file is read one element at a time and cleared, so memory stays small.
- **Mutation testing, again.** We made the tests fail on purpose: re-admitting a restricted column, pointing the config at FRED, ignoring the status flag. Each was caught.

### Failure cases
- Reading `-9999` as a value. Reading a value when the status says "no data".
- Dropping a column silently when upstream renames it: we require it to exist first, then drop it.
- Describing estimated dates as release dates.
- Claiming that estimated availability removes revision bias. It does not.
- Using the last three origins with a full feature set: their macro inputs are missing.

### Practice exercises
1. Open `src/capitallens/ingestion/fedpackage.py`. Add a test with a series that has status `A` but an empty `OBS_VALUE`. What does the parser return, and why is that right?
2. In `sql/queries/04_feature_availability.sql`, which features are available for origin 2026Q2? Explain in two sentences why those and not the others.
3. Use `validation.usable_training_rows(est, "2008Q4", "origin_date_estimated", "label_available_date_estimated")`. How many rows? Does the 2008Q3 row's label count as available at the 2008Q4 origin under the estimated dates?
4. List the six Fed scenario variables we excluded and the source the Fed states for each. Why were two excluded even though the Fed attributes them to itself?

## Phase 3: cleaning, transformation and features

### The big idea: what did a forecaster know on that date?
A model must be judged on information that existed when the forecast was made. FRED shows today's
revised values. ALFRED keeps every past version. For each origin quarter we rebuild the data **as it
stood on the origin date**. Example: 2020Q2 real GDP growth was -32.9% in the first estimate and is
-28.0% today. Training on today's numbers would teach the model a history nobody saw.

### Pipeline in one picture
```
raw CSV  ->  fred_observations (typed, blanks kept)
         ->  fred_quarterly    (one aggregation rule per frequency, with status)
         ->  quarterly_economic_panel (standard names + growth rates)
         ->  features (13 candidates, same code for both datasets)
alfred files -> merged real-time history -> values_as_of(origin date) -> same features
```
Key modules: `processing/aggregate.py` (frequency conversion), `processing/transforms.py` (growth, changes),
`features/definitions.py` (the catalogue), `processing/pointintime.py` (origins and snapshots),
`processing/validation.py` (leakage checks), `processing/storage.py` (Parquet and DuckDB).

### Pandas and NumPy concepts used
- **Typed columns and NaN.** `pd.to_numeric(errors="raise")` turns text into floats and fails on bad values. Blank becomes `NaN`, which propagates: `NaN + 1` is `NaN`. That is how a missing month keeps a quarter missing.
- **`groupby` and `rolling`.** `groupby("quarter")` collects the three months. `rolling(4, min_periods=4).mean()` is a trailing mean that refuses partial windows.
- **`shift(1)`** moves values down one row, so `x / x.shift(1)` is this quarter over last quarter. It is only correct on an index without gaps, which is why `require_consecutive_quarters` exists.
- **`pivot` and `reindex`.** Long to wide, then aligning to a complete list of quarters so absent quarters show up as `NaN` instead of vanishing.
- **Vectorized arithmetic.** `100 * ((L / L.shift(1)) ** 4 - 1)` runs over a whole column with no loop. Always check the first row: it has no previous value.

### Financial and statistical concepts
- **Annualized growth.** A 1% quarterly rise is `1.01**4 - 1 = 4.06%` a year, not 4%, because gains compound. BEA and the Fed use this convention.
- **Level vs rate.** Unemployment is already a rate, so we average it. GDP is a level, so we take growth between levels. Differencing a rate gives percentage points.
- **Mean of monthly means.** For the prime rate the Fed averages months, not days. A month with more business days must not count more.
- **Seasonal adjustment.** Removes regular calendar patterns. The seasonal factors are re-estimated, so **all** past SA values can change a little. That is why the charge-off history revises (median 1.3%).
- **Hindsight (look-ahead) bias.** Any use of information that was not available at the time. Typical forms: centred windows, full-sample standardization, revised data, future labels.
- **Publication lag and vintage.** Lag is time between the period's end and its first release (charge-offs about 50 days). A vintage is the data as published on one date.
- **Truncation test for causality.** If a feature at quarter `q` changes when all later quarters are deleted, it used the future. This catches leaks without knowing how they happened.
- **Mutation testing.** Deliberately break the code and check that the tests fail. It showed that one of my checks was weaker than I had claimed, which I then fixed.

### SQL concepts used (see `sql/`)
- `FILTER (WHERE ...)` inside an aggregate counts or averages a subset (`COUNT(*) FILTER (WHERE is_blank)`).
- Window functions `ROW_NUMBER() OVER (PARTITION BY series, period ORDER BY realtime_start)` find the first and the latest value per period (`v_revisions`).
- `JOIN ... USING (origin_quarter)` joins two tables on a shared key.
- Views (`CREATE VIEW`) store a query so it can be reused and cannot go stale.

### Failure cases to watch
- A gapped quarter index silently pairs the wrong quarters. We raise an error instead.
- Averaging the months that exist in a partial quarter changes the definition. We keep it missing.
- Treating every blank as an error. DPRIME blanks on holidays are normal; a blank month is not.
- Taking the first date a value appears in ALFRED as its publication date when the series was back-extended. We only trust dates after the first vintage's last period.
- Using `4 * quarterly_percent` instead of compounding.
- Reading a model's accuracy on the retrospective dataset as if it were real-time performance.

### Remaining limitations
Point-in-time data starts 2011Q2 (57 usable rows). No feature selection or model has been tried. The
causes of the October 2025 gap and the two missing-GDP origins are not established. FRED's terms
restrict machine-learning use and need a decision before Phase 4.

### Practice exercises
1. **Growth.** GDP is 20,000 in 2024Q1 and 20,100 in 2024Q2. Compute annualized growth by hand and with `tf.annualized_growth_pct`. Then compute `4 * 0.5`. Explain the difference.
2. **Missing months.** In `data/processed/capitallens.duckdb`, run `sql/queries/06_raw_vs_transformed.sql`. Explain in two sentences why 2025Q4 unemployment is missing in the table although two months exist.
3. **Truncation test.** Write a feature `nco_zscore = (x - x.mean()) / x.std()` on the whole sample and run `check_feature_causality` on it. Then replace `mean()` and `std()` with `expanding()` versions and run it again. Explain why the first fails and the second passes.
4. **Label timing.** Use `validation.usable_training_rows(df, "2019Q2")`. How many rows are usable? What is the last one, and when was its label published?

## Phase 2: Ingestion pipeline

### How it works
`uv run capitallens-ingest run` does the same five steps for each of 33 sources:

1. **Fetch** bytes over HTTPS (`ingestion/http.py`).
2. **Validate** the bytes without changing them (`ingestion/validators.py`).
3. **Hash** them with SHA-256 (`ingestion/store.py: sha256_hex`).
4. **Store** them once, read-only, named by time and hash (`RawStore.write_raw`).
5. **Record** URL, time, size, hash and validation result in a JSON manifest (`ingestion/models.py`).

`ingestion/pipeline.py: IngestionPipeline._ingest` is the single place where these steps are combined. The three source types (`_run_fred`, `_run_alfred`, `_run_file`) only differ in how they get the bytes and which validator they use.

### Important files
| File | Role |
|---|---|
| `configs/sources.toml` | Every URL, expected header, minimum row count and per-host rate limit. Loaded and checked by `config/sources.py` (https only, host allowlist, unknown keys rejected). |
| `ingestion/http.py` | `HttpClient`: timeout, retries with exponential backoff (2, 4, 8 s), per-host pacing, size cap, redirect checks. |
| `ingestion/alfred.py` | `parse_form`, `sample_vintages`, `build_post_body`, `extract_csv`, `values_as_of`. |
| `ingestion/validators.py` | One pure function per file type. Returns `ValidationResult(passed, errors, warnings, coverage)`. |
| `ingestion/store.py` | Immutable storage, manifests, `verify()`. |
| `ingestion/reports.py` | Publication lags, revisions, FRED-vs-ALFRED cross-check. |

### Key concepts and why
- **Content addressing.** A file is identified by its hash. Downloading the same bytes again finds the existing file and writes nothing. That is why a second full run changed 0 of 67 files. Idempotent means "running it twice has the same effect as once".
- **Immutable raw data.** Raw files are `chmod 444` and the code refuses to overwrite. If upstream data changes, a *new* file is added and the manifest lists both. Old analyses can always be reproduced from the old file.
- **Manifest vs run log.** A manifest changes only when content changes. The run log changes every run and is gitignored. Mixing them would make every rerun look like a change.
- **Quarantine instead of delete.** Bad data (an HTML error page, a changed header) is kept for inspection in `data/raw/_quarantine/` but never enters a manifest, so downstream code cannot pick it up by accident.
- **Blank is not zero.** Validators count blank cells (UNRATE and CPIAUCSL for 2025-10) and warn. They never fill them. Imputation is a modelling decision that belongs later.
- **Why not store the ALFRED zip.** A zip contains a "File Created" timestamp, so identical data hashes differently each time. We store the CSV inside.
- **Real-time (vintage) data.** ALFRED records, for every observation, the interval in which a value was current. `values_as_of(rows, date)` answers "what did the world believe on that date?". (Historical: the ALFRED acquisition was removed in Phase 3.2; the function remains as tested infrastructure.)
- **Publication lag.** First publication date minus period end. Charge-off rates appear several weeks after quarter end, so a forecast made at the end of Q2 does not yet know Q2's charge-off rate.

### Reproducibility, validation and error handling
- Reproducibility: hashes of the pipeline's downloads equal those of independent `curl` downloads of the same files.
- Validation catches: wrong header, duplicate dates, unsorted dates, missing periods, non-numeric or NaN values, HTML instead of data, truncated PDFs, too few rows, wrong start date, overlapping real-time intervals. Each has a test.
- Network errors: retried with backoff; HTTP 404 is not retried; a failing source does not stop the others; the exit code is non-zero if anything failed or was quarantined.
- Safety: only listed hosts, only https, redirects re-checked, response size capped, zip read in memory (nothing is extracted to disk), no downloaded content is executed.

### Failure cases you may meet
- A server blocks the User-Agent (we saw FRED drop custom agents and the Fed answer 403 to Python's). Fix per host in config.
- ALFRED rejects requests with too many vintages (DPRIME). The code samples vintages and flags the result.
- A source adds a column. Validation fails and the file is quarantined. That is intended: a human decides whether to accept the new schema.
- Run on a day when FRED has published new data: you get a new version, not an error.

### Remaining limitations
- (Historical) The Phase 2 FRED/ALFRED sources were later removed for licensing reasons; see `DATA_SOURCES.md`, section 5.
- No processed data, no imputation, no unit conversion yet.
- The nine-quarter file is validated for structure and the five rows we need, not every row.
- `tests/integration/test_live_point_in_time.py` needs the network and a prior run.

### Practice exercise
Write a test that fails if `values_as_of` treats `realtime_end` as exclusive instead of inclusive. Use synthetic rows only.

## Phase 1: Data feasibility
- **Net charge-off rate**: (charge-offs minus recoveries) / average loans, usually annualized. Check each source's definition. The Fed series (3.82% in 2026Q2) and the Philadelphia Fed series (5.01%) differ because gross charge-offs include interest and fees in the second.
- **Year-to-date (YTD) flows**: Call Report income items accumulate through the calendar year. A quarter's value is this quarter's YTD minus last quarter's YTD, except Q1. Forgetting this inflates Q3 and Q4 by 2x to 4x.
- **Vintage / real-time data**: a revised series shows today's numbers, not what a forecaster saw. ALFRED stores past versions. Back-tests that ignore this leak information.
- **Information set and `available_at`**: a forecast may only use data published by the forecast date. Each observation needs a publication date, not only a period date.
- **Seasonal adjustment (SA)**: removes regular calendar patterns. A NSA bank-level sum will not equal an SA aggregate series.
- **Join keys**: DFAST covers holding companies and Call Reports cover banks, so their IDs do not match. Always test a join before assuming one.
- **Moving sums**: a four-quarter sum overlaps with its neighbours, so rows are not independent.

### Failure cases
- Treating blanks (`.`, `null`, empty) as zero.
- Mixing date formats inside one spreadsheet (Excel serial vs `26:Q3`).
- Comparing figures from different panels (all banks vs the largest banks) as if the same.

### Practice exercises
1. With `data/raw/ffiec_samples/call_*` quarter files, compute 2026Q2 card net charge-offs from the YTD numbers by hand. Check you get the same as differencing Q2 minus Q1.
2. Convert Excel serial 37681 to a date and say which quarter it belongs to.

## Phase 0: Environment and scaffolding
- **Virtual environment**: an isolated Python install per project, so dependency versions don't clash with other projects or the system.
- **uv and the lockfile**: `pyproject.toml` states what we accept (ranges). `uv.lock` records the exact versions used, which makes runs reproducible.
- **Wheels and architecture**: a wheel is a prebuilt package. An `arm64` wheel runs natively on Apple Silicon. Without one, pip/uv compile from source, which is slow and can fail.
- **src layout**: code in `src/capitallens` prevents tests from accidentally importing uncommitted local files instead of the installed package.
- **Immutable raw data**: never edit downloaded files. Cleaning writes new files, so every result can be traced back and reproduced.

### Failure cases
- Wrong Python picked up (system 3.9 instead of `.venv`): check with `.venv/bin/python --version`.
- Committing `.env` leaks keys: `.gitignore` excludes it; verify with `git status` before committing.

### Practice exercises
1. Explain in your own words the difference between `pyproject.toml` and `uv.lock`.
2. Find the `.venv` Python's path with `.venv/bin/python -c "import sys; print(sys.executable)"` and compare to `/usr/bin/python3`.
3. Run `git status --ignored` and list which scaffold directories are ignored and why.
