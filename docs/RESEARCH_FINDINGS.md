# Research Findings and Model Results

**Data:** Federal Reserve Board only (CHGDEL, H.15, stress-test historical file), 1991Q1 to 2026Q3.
**All results are RETROSPECTIVE:** values are latest revisions, so revision bias is not removed.
Correlations describe co-movement; they are not causal estimates. Regenerate with
`uv run capitallens-model research` and `uv run capitallens-model train` (outputs in `reports/`, gitignored).

Labels: **[V]** computed from the data in this repository. **[H]** interpretation, not tested.

## 1. Charge-off and delinquency history [V]

| | Mean | Min | Max | Latest (2026Q3) |
|---|---|---|---|---|
| Net charge-off rate (%) | 4.44 | 1.63 (2021Q4) | 10.54 (2009Q4) | 3.64 |
| Delinquency rate (%) | 3.68 | 1.53 (2021Q3) | 6.77 (2009Q2) | 2.83 |

| Episode (window) | NCO at start | NCO peak (quarter) | Rise (pp) | Delinquency peak | Unemployment peak | Prime change (pp) |
|---|---|---|---|---|---|---|
| Early 1990s (1991Q1-1993Q4) | 4.18 | 4.91 (1992Q1) | 0.73 | 5.48 (1991Q2) | 7.6 | -3.18 |
| Dot-com (2001Q1-2002Q4) | 4.65 | 7.78 (2002Q1) | 3.13 | 5.00 (2001Q3) | 5.9 | -4.17 |
| Global financial crisis (2007Q3-2011Q4) | 3.90 | 10.54 (2009Q4) | 6.64 | 6.77 (2009Q2) | 9.9 | -4.92 |
| COVID-19 (2020Q1-2021Q4) | 3.75 | 3.84 (2020Q2) | 0.09 | 2.69 (2020Q1) | 13.0 | -1.17 |
| Monetary tightening (2022Q1-2024Q4) | 1.74 | 4.65 (2024Q3) | 2.91 | 3.23 (2024Q2) | 4.2 | +4.53 |

**Findings**
- **The 2008 crisis is the dominant loss episode** [V]. Charge-offs rose 6.6 points to 10.5%. Delinquency peaked two quarters before charge-offs (2009Q2 vs 2009Q4).
- **COVID broke the usual link with unemployment** [V]. Unemployment reached 13.0%, the highest in the sample, yet charge-offs barely rose (peak 3.84%) and then fell to the sample low of 1.63% in 2021Q4. Government income support and payment forbearance are the likely reasons [H, not testable with these data].
- **Post-COVID normalisation, not a recession, drove the 2022-24 rise** [V for the numbers, H for the reading]. Charge-offs rose 2.9 points to 4.65% (2024Q3) while unemployment stayed at or below 4.2% and the prime rate rose 4.5 points.
- **Recent performance is improving** [V]. Charge-offs fell from 4.65% (2024Q3) to 3.64% (2026Q3), 0.53 points below a year earlier. Delinquency fell from 3.23% to 2.83%. The macro series end at 2025Q4 (unemployment 4.5%).

## 2. Relationships with economic indicators [V]

Correlation of the charge-off rate at `t` with each variable at `t-k` (k = 0 to 8), the strongest lag shown.

| Variable | Levels: best lag, corr | Quarterly changes: best lag, corr |
|---|---|---|
| Delinquency rate | 2, **+0.81** | 1, **+0.58** |
| Unemployment rate | 0, +0.50 | 0, +0.19 |
| Prime rate | 8, +0.39 | 7, +0.17 |
| CPI inflation | 2, -0.28 | 2, -0.16 |
| Real GDP growth | 4, -0.23 | 4, -0.11 |
| Real disposable income growth | 5, -0.07 | 4, +0.09 |

- Correlations in **levels** are inflated by shared trends. **Changes** are the fairer measure. On changes, only delinquency is strong. Macro correlations are weak (|r| at most 0.19) in quarterly data that include the COVID distortion.
- Unemployment's link is contemporaneous, so it carries little lead information for a one-quarter-ahead forecast.

## 3. Is delinquency a leading indicator? [V]

Regression of the quarterly change in charge-offs on its own lag, with and without lagged changes in delinquency (OLS, 1991-2026, in-sample).

| Delinquency lag | R² without | R² with | Coefficient | t-stat |
|---|---|---|---|---|
| 1 quarter | 0.009 | **0.344** | 1.58 | 8.4 |
| 2 quarters | 0.009 | 0.275 | 1.63 | 7.1 |
| 3 quarters | 0.009 | 0.099 | 0.88 | 3.7 |
| 4 quarters | 0.009 | 0.180 | 1.12 | 5.3 |

**Yes, in this sample.** A rise in delinquency is followed one to two quarters later by a rise in charge-offs, adding about 0.34 of R² over charge-offs' own history. This is the expected mechanical pipeline: delinquent card balances are typically charged off at 180 days past due [H, industry practice, not tested here]. It is an in-sample association, not a causal or out-of-sample result. The out-of-sample evidence is in section 4.

## 4. Forecasting results (RETROSPECTIVE)

One-quarter-ahead forecasts of the charge-off rate. Expanding window, refit at every origin, 92 forecasts (targets 2003Q2 to 2026Q1). All models are scored on the same rows. Naive persistence: MAE 0.353, RMSE 0.588 points.

**RMSE relative to naive (below 1 is better)**

| Config / model | All | Excl. COVID | GFC | COVID | Tightening |
|---|---|---|---|---|---|
| reduced / **ridge** (selected) | **0.888** | 0.902 | 0.828 | **0.535** | 0.801 |
| reduced / gbt | 0.953 | 0.958 | 0.852 | 0.831 | 0.483 |
| reduced / xgboost | 0.961 | 0.974 | 0.894 | 0.652 | **0.380** |
| full / ridge | 1.173 | **0.871** | 0.659 | 3.782 | 0.709 |
| full / gbt | 0.974 | 0.968 | 0.756 | 1.090 | 0.687 |
| full / **xgboost** (selected, Phase 6) | 0.921 | 0.910 | **0.631** | 1.120 | 0.561 |
| scenario / ridge | 6.648 | 2.592 | 2.428 | 28.806 | 4.683 |
| scenario / gbt | 2.582 | 2.271 | 2.402 | 6.189 | 2.285 |
| scenario / xgboost | 2.473 | 1.959 | 2.085 | 7.338 | 1.969 |

Diebold-Mariano statistic vs naive over all 92 forecasts: reduced/ridge **-1.18**, full/xgboost -0.87, reduced/gbt -0.72, reduced/xgboost -0.68, full/gbt -0.30, full/ridge +0.58. **No improvement is statistically significant at conventional levels** (|DM| < 2). The reduced Ridge gives the most consistent gain: about 11% lower RMSE, and better than naive in every period.

**Findings**
- **Credit-pipeline features beat macro features** [V]. The reduced config (charge-off, delinquency and prime-rate features) beats the full config overall. Adding macro variables helps in the GFC and tightening periods but makes Ridge fail badly in COVID. The record 2020 unemployment spike did not translate into losses (section 1), so a linear macro model over-predicted.
- **Excluding COVID, full Ridge is the best model** (0.871). COVID sensitivity is therefore large and must be stated with any result.
- **Scenario config rejected** [V]. Using only scenario-supplied macro variables, without the current charge-off rate, every model is 2 to 29 times worse than naive. Macro variables alone do not pin down the charge-off level. A scenario model needs the charge-off rate as an input, which needs recursive forecasting, which is out of scope. **No scenario projections are produced.**
- **XGBoost (added in Phase 6, after `libomp` was installed)** is the best model in the full configuration (RMSE 0.921 times naive, best in the GFC at 0.631), but not overall: reduced Ridge remains the most accurate (0.888). Its gain over naive is not significant (DM -0.87). Earlier Ridge and GBT results were unchanged by the rerun (maximum difference 0.0).

## 5. Latest forecast

| Config | Model | Origin | Target | Forecast | 10-90% band | Naive |
|---|---|---|---|---|---|---|
| **reduced** | Ridge | 2026Q3 | **2026Q4** | **3.60%** | 3.25 to 4.10 | 3.64% |
| full | XGBoost | 2025Q4 | 2026Q1 | 4.01% | 3.60 to 4.36 | 4.08% (actual published: 3.84%) |

- **Headline:** the reduced Ridge model forecasts **3.60%** for 2026Q4, slightly below the current 3.64%. The band is the empirical 10th to 90th percentile of past backtest errors. It assumes past errors are representative [A]. This is a **prediction**, retrospective in method.
- The full model cannot forecast past 2026Q1, because the Fed's macro file ends at 2025Q4. Its 2026Q1 value is a check, not a forecast: the published 3.84% lies inside its band.

## 6. Limitations
- **Retrospective data:** latest-revised values, so revision bias is present. The estimated 60-day availability is an assumption, not a verified release date.
- **Small sample:** 92 test forecasts, with two downturns inside the test window. None of the gains over naive is statistically significant.
- **COVID:** it dominates some metrics. Results with and without it are reported.
- **Estimators** are fixed in `models/configs.MODELS` (ridge, gbt, xgboost). If XGBoost cannot load, training fails rather than silently dropping it. Library, class, version and parameters are recorded in `models/registry.json`. Phase 4/5 results are archived in `reports/archive/phase45/`.
- **Fixed hyperparameters:** the tree settings were fixed in advance. Ridge's penalty is chosen by time-ordered cross-validation inside each training window.
