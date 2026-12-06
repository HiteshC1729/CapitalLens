# Database Schema and Relationships

Database: `data/processed/capitallens.duckdb`. Rebuilt from the Parquet files in `data/processed/` by
`uv run capitallens-process build`. It is derived data and is gitignored. Column definitions are in
`docs/DATA_DICTIONARY.md`. Feature definitions are in `docs/FEATURE_CATALOG.md`.

**Sources: Federal Reserve Board only.** FRED and ALFRED are not used (see `DATA_SOURCES.md`).

DuckDB does not enforce foreign keys in this build. The relationships below are checked by tests
(`tests/integration/test_processing_realdata.py`).

## Layers

```
RAW (immutable files, data/raw/)            lineage
  fed_data/  (CHGDEL, H.15 packages) ─────► raw_file_lineage  (sha256)
  fed_dfast/ (stress-test files)
        │
        ▼ standardize (no value changes; restricted columns dropped)
STANDARDIZED
  fed_observations ──aggregate──► fed_quarterly ──┐
  dfast_variables   dfast_scenarios (permitted) ──┴──► quarterly_economic_panel
        │
        ▼ features (code in features/definitions.py)
ANALYTICAL
  features_retrospective (A)      features_estimated_availability (B')      scenario_features
  feature_catalog                 availability_assumptions
        │
        ▼ checks
VALIDATION / SUMMARY
  source_consistency   dataset_summary

NOT BUILT: a genuine point-in-time dataset (no permitted vintage source).
```

## Three kinds of dataset (kept apart on purpose)

| Kind | Table | Timing | Revision bias |
|---|---|---|---|
| Retrospective | `features_retrospective` | none | present (latest revisions) |
| Estimated availability | `features_estimated_availability` | **assumed** lags, not verified release dates | **present** (not removed) |
| Genuine point in time | not built | would use real release dates | would be removed |

## Tables and keys

| Table | Grain (primary key) | Joins to |
|---|---|---|
| `raw_file_lineage` | `sha256` | `fed_observations.source_sha256`, `dfast_scenarios.source_sha256` |
| `fed_observations` | `series_id`, `observation_date` | `fed_quarterly` by `series_id` and quarter of `observation_date` |
| `fed_quarterly` | `series_id`, `quarter` | `quarterly_economic_panel` (pivot of `value`) |
| `quarterly_economic_panel` | `quarter` | `features_retrospective` by `origin_quarter = quarter` |
| `dfast_variables` | `original_name` | `dfast_scenarios` columns (by `standard_name`, permitted rows only) |
| `dfast_scenarios` | `scenario_id`, `quarter` | `scenario_features`, `quarterly_economic_panel` (actual rows) |
| `features_retrospective` | `origin_quarter` | `features_estimated_availability` (same keys and features) |
| `features_estimated_availability` | `origin_quarter` | `features_retrospective` |
| `availability_assumptions` | `source` | feature source names in `feature_catalog` |
| `scenario_features` | `scenario_id`, `origin_quarter` | `dfast_scenarios` |
| `feature_catalog` | `feature` | column names of the feature tables |
| `source_consistency` | `variable` | `quarterly_economic_panel`, `dfast_scenarios` |
| `dataset_summary` | `dataset`, `metric` | none |

## Views

| View | Purpose |
|---|---|
| `v_missing_observations` | Every blank source row with its explanation |
| `v_incomplete_quarters` | Quarters not complete: `partial_missing` or `in_progress` |
| `v_feature_values` | Long form (dataset, origin, feature, value) of both feature tables |
| `v_variable_permissions` | Fed scenario variables kept or excluded, with the Fed's stated source |

## Lineage

1. Each raw file is identified by SHA-256 in `data/manifests/<provider>/<source_id>.json`.
2. `data/manifests/processed/processing_manifest.json` lists the SHA-256 of every raw input used
   (the two Fed packages and the Fed stress-test files), the parameters, and the SHA-256 of every
   Parquet output. It contains no timestamps, so identical inputs give an identical manifest.
3. `fed_observations.source_sha256` and `dfast_scenarios.source_sha256` link rows to their raw file.

## Inspection queries (`sql/queries/`)

| File | Question |
|---|---|
| `01_historical_observations.sql` | What does each series cover? |
| `02_missing_values.sql` | Which blanks exist and why? |
| `03_incomplete_quarters.sql` | Which quarters are not complete? |
| `04_feature_availability.sql` | When does each feature have values, per dataset? |
| `05_source_consistency.sql` | Does our quarterly prime rate match the Fed's own? |
| `06_raw_vs_transformed.sql` | Raw daily prime rate next to its quarterly value |
| `07_estimated_availability.sql` | The assumed (not verified) timing for the latest origins |
| `08_usable_samples.sql` | Row counts and usable sample sizes |
| `09_lineage.sql` | Where every raw file came from |
| `10_variable_permissions.sql` | Which Fed scenario variables are kept or excluded |

Run one with: `uv run python -c "import duckdb;print(duckdb.connect('data/processed/capitallens.duckdb',read_only=True).execute(open('sql/queries/08_usable_samples.sql').read()).fetchdf())"`.

## Reproducibility

Parquet files are written with fixed options, so identical data gives identical bytes. A DuckDB file is
not byte-reproducible, so reproducibility is checked through the Parquet SHA-256 values and an
order-independent content hash of every table. A second build leaves all 13 Parquet files and the
processing manifest byte-identical.
