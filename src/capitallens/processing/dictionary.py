"""Column-level data dictionary for every table in ``capitallens.duckdb``.

``docs/DATA_DICTIONARY.md`` is generated from this registry (``scripts/make_docs.py``) and
a test requires it to match the database exactly: every column documented, none invented.
Feature value columns in the two feature tables are described by ``feature_catalog``.
"""

from __future__ import annotations

TABLES: dict[str, tuple[str, dict[str, str]]] = {
    "raw_file_lineage": (
        "One row per stored raw file version (from the ingestion manifests).",
        {
            "provider": "Source family: fed_data (packages) or fed_dfast (stress-test files).",
            "source_id": "Source identifier, for example fed_chgdel or dfast_historic_domestic.",
            "description": "Human description from the manifest.",
            "sha256": "SHA-256 of the raw file. Primary key for lineage.",
            "raw_path": "Path of the immutable raw file relative to data/.",
            "size_bytes": "File size in bytes.",
            "url": "URL requested.",
            "retrieved_at_utc": "Download time (UTC).",
            "validation_passed": "True if the file passed ingestion validation.",
            "vintages_sampled": "Reserved for vintage sources. Always False in this build.",
        },
    ),
    "fed_observations": (
        "Every observation of the Fed package series in native frequency. Blanks are kept.",
        {
            "series_id": "Project series id: FRB_CC_CHARGEOFF_RATE, FRB_CC_DELINQUENCY_RATE or FRB_PRIME_RATE.",
            "observation_date": "Period start date (quarter start for quarterly series, the day for daily).",
            "value": "Numeric value, NaN if blank. The Fed's -9999 'no data' sentinel is never loaded as a number.",
            "is_blank": "True if the source marks the observation as no data.",
            "blank_class": "Why blank: blank_in_source, federal_holiday, other_non_publication, weekend, or empty string.",
            "frequency": "Native frequency: quarterly or daily.",
            "unit": "Unit text from the series configuration.",
            "seasonal_adjustment": "Seasonal adjustment as published.",
            "source_sha256": "SHA-256 of the raw package this row came from (joins to raw_file_lineage).",
        },
    ),
    "fed_quarterly": (
        "Quarterly aggregate of each Fed package series with explicit completeness.",
        {
            "series_id": "Project series id.",
            "quarter": "Quarter label such as 2025Q4.",
            "quarter_start": "First day of the quarter.",
            "quarter_end": "Last day of the quarter.",
            "aggregation": "Rule used: native_quarterly or mean_of_monthly_means_of_daily.",
            "value": "Strict quarterly value. NaN unless the quarter is complete.",
            "value_if_partial": "Mean of the observations that exist, only when status is not complete. Diagnostic: never used in features.",
            "status": "complete, partial_missing or in_progress (data end inside the quarter).",
            "n_observed": "Numeric observations found.",
            "n_expected": "Observations expected (weekday rows for daily series, 1 for quarterly).",
            "n_blank_in_source": "Blank source values in the quarter.",
            "n_blank_federal_holiday": "Daily series: blanks on US federal holidays.",
            "n_blank_other_non_publication": "Daily series: blanks on other weekdays.",
        },
    ),
    "quarterly_economic_panel": (
        "Retrospective quarterly panel from permitted Fed sources. One row per quarter.",
        {
            "quarter": "Quarter label. Primary key.",
            "cc_nco_rate": "Credit card net charge-off rate (Fed CHGDEL), percent, annualized, SA.",
            "cc_delinquency_rate": "Credit card delinquency rate (Fed CHGDEL), percent, SA.",
            "unemployment_rate": "Unemployment rate as published in the Fed stress-test history, quarterly mean, percent. Missing after 2025Q4.",
            "real_gdp_growth": "Real GDP growth, percent annualized, as published in the Fed history. Missing after 2025Q4.",
            "real_dpi_growth": "Real disposable income growth, percent annualized, as published in the Fed history. Missing after 2025Q4.",
            "cpi_inflation": "CPI inflation, percent annualized, as published in the Fed history. Missing after 2025Q4.",
            "prime_rate": "Bank prime rate (Fed H.15), mean of monthly means of business-day values, percent.",
        },
    ),
    "dfast_variables": (
        "Every Fed scenario variable: original name, standard name, unit, the source the Fed states, and whether we keep it.",
        {
            "original_name": "Column header exactly as in the Fed file.",
            "standard_name": "Name used in this project.",
            "unit": "Unit or convention.",
            "our_counterpart": "Matching column in quarterly_economic_panel, if any.",
            "fed_stated_source": "Source the Fed's definitions document states for the variable.",
            "permitted": "True if kept. False means third-party or unstated inputs: dropped, never stored in processed tables.",
        },
    ),
    "dfast_scenarios": (
        "Fed historical (actual) values and the baseline and severely adverse scenarios. Permitted variables only.",
        {
            "scenario_id": "actual, baseline or severely_adverse.",
            "scenario_name": "Scenario name exactly as in the Fed file.",
            "quarter": "Quarter label (from the Fed's '2026 Q1').",
            "real_gdp_growth": "Real GDP growth, percent annualized.",
            "nominal_gdp_growth": "Nominal GDP growth, percent annualized.",
            "real_dpi_growth": "Real disposable income growth, percent annualized.",
            "nominal_dpi_growth": "Nominal disposable income growth, percent annualized.",
            "unemployment_rate": "Unemployment rate, quarterly average, percent.",
            "cpi_inflation": "CPI inflation, percent annualized.",
            "treasury_3m_rate": "3-month Treasury rate (H.15), percent.",
            "treasury_5y_yield": "5-year Treasury yield (Fed-constructed), percent.",
            "treasury_10y_yield": "10-year Treasury yield (Fed-constructed), percent.",
            "prime_rate": "Prime rate (H.15), quarterly average, percent.",
            "source_sha256": "SHA-256 of the raw Fed CSV.",
        },
    ),
    "source_consistency": (
        "Independent check: our quarterly prime rate from H.15 versus the Fed's own quarterly prime rate.",
        {
            "variable": "Variable name.",
            "n_compared": "Quarters with both values.",
            "first_quarter": "First compared quarter.",
            "last_quarter": "Last compared quarter.",
            "mean_abs_diff": "Mean absolute difference.",
            "median_abs_diff": "Median absolute difference.",
            "max_abs_diff": "Largest absolute difference.",
            "worst_quarter": "Quarter of the largest difference.",
            "share_within_rounding": "Share of quarters within 0.051 (the Fed rounds to one decimal).",
            "share_within_0_25": "Share of quarters within 0.25.",
        },
    ),
    "availability_assumptions": (
        "Assumed publication lags used for the estimated-availability dataset. NOT verified release dates.",
        {
            "source": "Series or Fed variable.",
            "assumed_lag_days": "Assumed days after period end until the data are available.",
            "basis": "Why this lag was assumed, and whether any source states it.",
            "verified_release_dates": "Always False: no historical release calendar was checked.",
            "fits_before_origin_offset": "True if the assumed lag is not later than the origin offset (60 days).",
        },
    ),
    "feature_catalog": (
        "Definition of each candidate feature. Source of truth is the code.",
        {
            "feature": "Feature name.",
            "description": "What it measures.",
            "formula": "Formula at origin quarter q.",
            "unit": "Unit.",
            "source_series": "Source variable(s). DFAST: prefix means the Fed stress-test historical file.",
            "quarters_of_history_needed": "Consecutive quarters of source history up to and including q.",
            "scenario_status": "direct, derived, recursive or unavailable under a Fed scenario.",
            "in_ordinary_set": "In the ordinary credit-risk set (all candidate features).",
            "in_scenario_core_set": "In the scenario-compatible set (direct or derived).",
            "rationale": "Economic reason for including the feature.",
        },
    ),
    "features_retrospective": (
        "Dataset A. One row per origin quarter from 1991Q1, latest-revised values. Hindsight bias. No timing.",
        {
            "origin_quarter": "Quarter q at which the forecast is made. Primary key.",
            "target_quarter": "q+1, the quarter being predicted.",
            "target_latest": "Latest-revised charge-off rate for q+1. Null for the last row.",
            "has_label": "True if target_latest exists.",
            "features_complete_ordinary": "All 13 features present.",
            "features_complete_scenario_core": "All 8 scenario-core features present.",
            "dataset": "Constant: retrospective_latest_revised.",
            "bias_warning": "Text warning about hindsight bias.",
        },
    ),
    "features_estimated_availability": (
        "Dataset B'. The retrospective rows plus ASSUMED timing for purged splits. Not verified release dates. Revision bias remains.",
        {
            "origin_quarter": "Quarter q at which the forecast is made. Primary key.",
            "origin_date_estimated": "ESTIMATED date the forecast is made: quarter end + 60 days.",
            "target_quarter": "q+1.",
            "label_available_date_estimated": "ESTIMATED date the label for q+1 becomes available (equals the next origin date).",
            "target_latest": "Latest-revised charge-off rate for q+1. Null for the last row.",
            "has_label": "True if target_latest exists.",
            "features_complete_ordinary": "All 13 features present.",
            "features_complete_scenario_core": "All 8 scenario-core features present.",
            "all_assumed_lags_fit_origin": "True if every assumed input lag is not later than the origin offset.",
            "dataset": "Constant: estimated_availability.",
            "timing_note": "Text stating that dates are estimated and revision bias is not removed.",
        },
    ),
    "scenario_features": (
        "Scenario-compatible features for each Fed scenario, origins 2025Q4 to 2028Q4.",
        {
            "scenario_id": "baseline or severely_adverse.",
            "origin_quarter": "Origin quarter.",
            "target_quarter": "origin + 1.",
            "origin_is_actual_history": "True for 2025Q4, the last actual quarter shared by both scenarios.",
        },
    ),
    "dataset_summary": (
        "Row counts and usable sample sizes.",
        {
            "dataset": "Dataset name.",
            "metric": "What is counted.",
            "value": "Numeric result, null for text results.",
            "text": "Text result (for example first origin), null for numeric results.",
        },
    ),
}

# Feature value columns are documented in feature_catalog. The scenario table holds only the
# scenario-core features; the two origin tables hold all of them.
FEATURE_TABLES = {
    "features_retrospective": "all",
    "features_estimated_availability": "all",
    "scenario_features": "scenario_core",
}
