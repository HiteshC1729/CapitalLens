# Methodology

Evidence labels: **[V]** verified in this repository, **[A]** assumption, **[H]** hypothesis, **[U]** not verified.
Principles are in `.kiro/steering/financial-methodology.md`. No model has been trained and no forecast made.

**Sources: Federal Reserve Board files only.** FRED and ALFRED are excluded because their terms prohibit use in
connection with machine learning and storing content (see `DATA_SOURCES.md`, Phase 3.1).

## 1. Target and horizon

- **Target:** the charge-off rate on credit card loans at all US commercial banks, percent, annualized, net of recoveries, seasonally adjusted, quarterly. Source: Federal Reserve Board CHGDEL (`STFBQCCC%STFBAILCC_MA.Q`) [V].
- **Horizon:** one quarter ahead. A forecast made at **origin quarter `q`** predicts the target of quarter `q+1`.
- **Evaluation target:** the latest-revised value of `q+1` (the only vintage we hold). See section 5.

## 2. Three kinds of dataset

| | A. Retrospective | B'. Estimated availability | C. Genuine point in time |
|---|---|---|---|
| Table | `features_retrospective` | `features_estimated_availability` | **not built** |
| Values | latest revision | latest revision (same as A) | values as published at each origin |
| Timing | none | **assumed** lags, **not verified release dates** | real release dates |
| Revision bias | **present** | **present, not removed** | removed |
| Hindsight bias | present | present for values; timing is made explicit | removed |
| Use | long-sample exploration and models | leakage-aware (purged) back-test splits | needs a permitted vintage source we do not have |

**B' does not fix revision bias.** Its only addition is a stated assumption about when each origin and each label would have been available, so a back-test can purge labels that could not yet exist. Its features are byte-identical to A [V, tested]. Any evaluation on A or B' should be reported as retrospective and likely optimistic.

**C is not built.** No permitted source of historical vintages exists: FRED/ALFRED are excluded, the Fed keeps no archive of past releases [V], and the Philadelphia Fed real-time data, BLS and BEA are unresolved on usage terms. The builder (`processing/pointintime.py`) and its helpers are kept as infrastructure and are tested on synthetic histories [V]. They are not called by the production build.

## 3. Data used (retrospective dataset A)

| Variable | Source | Coverage |
|---|---|---|
| Charge-off rate, delinquency rate | Fed CHGDEL package | 1985Q1 and 1991Q1 to 2026Q3 |
| Prime rate | Fed H.15 package, business days, aggregated by us | 1955-08-04 to 2026-12-03 |
| Unemployment, real GDP growth, real disposable income growth, CPI inflation | Fed stress-test **historical** file (`actual`), as the Fed publishes them. The Fed attributes them to BLS and BEA | 1976Q1 to **2025Q4** |

**Macro variables stop at 2025Q4.** The Fed's historical file is published once a year [V]. The three quarters 2026Q1 to 2026Q3 therefore have charge-offs, delinquency and prime but **no macro variables**. They are left missing, not estimated or carried forward [V].

**Why this route.** The Fed's file already contains the series in the forms we need (annualized growth rates, quarterly unemployment mean) and an earlier comparison against a now-excluded source found them consistent with our own transformations. That comparison is not repeated or quoted [historical]. Using the Fed's file avoids contacting BLS and BEA, whose terms are unresolved.

**What was dropped.** Of 16 variables in the Fed scenario files we keep 10. Six are excluded: BBB corporate yield (ICE Data Indices, "used with permission"), mortgage rate (Freddie Mac), Dow Jones index and VIX (Bloomberg, Cboe), and two Z.1 price indices whose inputs the Fed does not state. They are verified present in the raw file and then dropped before any value is stored [V]. The raw Fed files stay as downloaded and gitignored.

## 4. Forecast origin and information rules

**Dataset A and B' use the same rule.** Features at origin `q` use data for quarter `q` and earlier only. This is verified by a truncation test: recomputing the features on data cut off at `q` must give identical values. Forward shifts, centred windows and full-sample standardization are rejected by that test, and deliberately breaking a real feature makes the tests fail [V].

**Estimated timing (B' only) [A].** Origin date = quarter end + 60 days. Label for row `q` (the value of `q+1`) is treated as available on the origin date of `q+1`. Basis: the Fed's CHGDEL page states data "become available approximately sixty days after the end of the quarter" [V text]. The lags assumed for the other inputs (unemployment, CPI about 35 days; GDP, income about 60; prime 2) are **not verified** against any release calendar [U]. They are in the `availability_assumptions` table with `verified_release_dates = False`.

**Known weaknesses of the estimate.**
- Actual publication of the charge-off rate varied by several weeks across quarters [A, from earlier measurements on a now-excluded source, not re-measured]. A fixed 60 days can place an origin before the real release. Treat B' splits as approximate.
- Estimated lags are not "historical release dates" and must not be described as such.

**Purged training rows.** At origin `q`, row `q'` may be used only if `q' < q` and its estimated label date is not later than the estimated origin date of `q`. Function: `validation.usable_training_rows(df, q, "origin_date_estimated", "label_available_date_estimated")`. Example [V]: at origin 2024Q1 the usable rows are origins 1991Q1 to 2023Q4.

## 5. Evaluation target

Only the latest-revised charge-off rate exists in our data. Past revisions of this series were small relative to its level (earlier measurement on an excluded source: median about 1% relative) [A, not re-verifiable here], but **revision bias has not been eliminated and must not be described as eliminated**. When a permitted vintage source is established, the first-release value can become the primary evaluation target and a point-in-time dataset (C) can be built with the existing infrastructure.

Starting our own vintage archive is possible and compliant: re-running `capitallens-ingest run` each quarter stores a new immutable version of the Fed package when the data change [V, idempotent versioning tested]. This gives genuine vintages only from now forward.

## 6. Transformations and why

| Step | Rule | Reason |
|---|---|---|
| Quarter label | `YYYYQn`, from the quarter start | Sorts as text; matches the Fed |
| Fed quarterly dates | quarter-end day converted to the quarter | The Fed dates quarterly observations at quarter end |
| Daily to quarterly (prime) | mean of the three monthly means of business-day values | The Fed defines its own prime rate as a quarterly average of a monthly series [V]. Our result equals the Fed's own quarterly prime within rounding: 164 quarters, max difference 0.05 [V] |
| Macro variables | taken as published by the Fed | Already quarterly and annualized. Not recomputed |
| Change | `x_t - x_{t-1}`, percentage points | Rates have no meaningful percent change near zero |
| Trailing mean | last 4 quarters including current, all required | Uses only past data |
| Missing | stays missing | No interpolation, forward-fill or dropping of rows |

`transforms.annualized_growth_pct` (`100*((L_t/L_{t-1})**4 - 1)`) is kept and tested but is not used by the production panel, because the Fed supplies growth rates directly.

### Missing, non-business and unpublished observations

| Case | Where | Treatment |
|---|---|---|
| Fed "no data" (`OBS_STATUS=ND`, value `-9999`) on a federal holiday | prime rate (406) | Blank, class `federal_holiday`. The -9999 sentinel is never loaded as a number [V, tested] |
| Fed "no data" on another weekday | prime rate (22, for example Good Friday) | Blank, class `other_non_publication` |
| Quarter in progress at the data end | prime rate 2026Q4 | `status = in_progress`. Not yet published, not "missing". Not in the panel |
| Macro variables after 2025Q4 | panel, 2026Q1 to 2026Q3 | Missing. The Fed's file does not cover them |

The earlier October 2025 gap in unemployment and CPI no longer arises: the Fed publishes 2025Q4 values (unemployment 4.5, inflation 2.8) [V]. How the Fed obtained them is not stated [U]. They are the Fed's figures, not ours.

## 7. Features

Thirteen candidates, in `docs/FEATURE_CATALOG.md`. Chosen from economic reasoning before any model evaluation. **No feature selection has been done, and none may use future evaluation data.** The set was **not** reduced: all 13 are computable for the 139 complete rows.

### Scenario-compatible set

| Status | Features |
|---|---|
| direct | `unemployment_rate`, `real_gdp_growth`, `real_dpi_growth`, `cpi_inflation`, `prime_rate` |
| derived | `unemployment_change_1q`, `real_gdp_growth_mean_4q`, `prime_change_1q` |
| recursive | `nco_rate`, `nco_change_1q`, `nco_mean_4q`: need the model's own earlier forecasts |
| unavailable | `dq_rate`, `dq_change_1q`: delinquency is not in any scenario |

The 8 direct and derived features form `scenario_features` for 2025Q4 to 2028Q4 origins under the baseline and severely adverse scenarios (26 rows). Handling the recursive set is a modelling decision.

## 8. Usable samples [V]

| Dataset | Origins | Labeled | Labeled with all 13 features | Labeled with all 8 scenario-core |
|---|---|---|---|---|
| A retrospective | 143 (1991Q1 to 2026Q3) | 142 | **139** (1991Q2 to 2025Q4) | 140 |
| B' estimated availability | 143 | 142 | **139** | 140 |
| C point in time | not built | | | |

- 1991Q1 lacks the delinquency change (needs a prior quarter). 2026Q1 and 2026Q2 are labeled but lack 6 macro features: **7 of 13 features exist** (charge-off, delinquency and prime based). They are usable only with a reduced feature set. 2026Q3 has no label yet and is the one forecast row.
- Both 2008-09 and 2020-21 are retained. Their influence is to be evaluated separately [D-C].

## 9. Limitations

- **Retrospective data only.** Revision and hindsight bias are present. Results must be labeled retrospective.
- **Estimated timing is an assumption**, not a release calendar.
- **Macro variables end at 2025Q4**, and the most recent labeled origins lose 6 features.
- **Few downturn episodes** (2001 and 2008-09, 2020-21 within the sample from 1991).
- The macro values are taken from the Fed's file. Their provenance (BLS, BEA) is stated by the Fed. Using the Fed's copy rather than BLS or BEA directly is a legal judgment, not a verified permission [L].
- The unresolved legal questions are listed in `DATA_SOURCES.md` section H.

## 10. Modelling (Phase 4/5)

Design, metrics and results are in `docs/RESEARCH_FINDINGS.md` sections 4 and 5 and in decisions P45-1 to P45-8. Backtests use the estimated-availability table, an expanding window from 2003Q1, and training rows whose estimated label date precedes the origin. Results are retrospective.
