# Ingestion Specification

> **Updated in Phase 3.2.** This pipeline now fetches **Federal Reserve Board files only**: the CHGDEL and H.15
> data packages and the stress-test files. FRED and ALFRED acquisition, ALFRED chunked vintage download and the
> vintage report were removed (terms of use). Sections below that describe FRED or ALFRED are historical.

## Current sources
| Group | Source id | What |
|---|---|---|
| `fed_data` | `fed_chgdel` | Charge-off and delinquency rates (zip with SDMX XML) |
| `fed_data` | `fed_h15` | H.15 selected interest rates (zip with SDMX XML, 70 MB uncompressed) |
| `dfast` | 12 ids | Stress-test CSV files and PDF documentation |

Packages are validated per series (header attributes, observation count, first date, gaps, duplicates, order, numeric values).
A series missing from a package fails validation. Raw files are the zips exactly as downloaded.

# Pipeline specification
Status: implemented in `src/capitallens/ingestion/`. Evidence labels: **[V]** verified, **[A]** assumption.

The Phase 2 version of this pipeline also acquired FRED series and ALFRED vintages. That acquisition code and its findings were removed in Phase 3.2 because of the FRED terms of use (see `DATA_SOURCES.md`, section 5).

## Goal
Download Federal Reserve Board files into immutable raw storage. Record where each file came from, when, and what it contains. Validate structure and quality without altering the data.

## Access policy
- Federal Reserve Board: content is public domain unless otherwise indicated; cite the Board [V]. No robots restriction was found on the file paths used [V].
- Only hosts listed in `configs/sources.toml` are contacted. Redirects to other hosts are refused.
- User-Agent: the Board returns HTTP 403 for Python's default agent, so the pipeline sends an honest identifying string (configurable via `CAPITALLENS_USER_AGENT`).

## Storage layout
```
data/raw/<provider>/<source_id>/<UTC time>__<sha12>.<ext>   read-only, never overwritten
data/manifests/<provider>/<source_id>.json                   one record per distinct content version
data/manifests/reports/                                       derived metadata (source catalogue)
data/manifests/runs/<run_id>.json                             per-run log (gitignored)
data/processed/                                               built by capitallens-process
```

## ALFRED findings (verified 2026-12-06)
- `alfredgraph.csv?vintage_date=` returns one vintage per request and ignores `realtime_start`. It is useful for spot checks, not bulk history.
- `series/downloaddata` (form POST) returns every vintage in one zip. `file_type=1` gives (period, value, realtime_start, realtime_end). `file_type=4` gives the initial release with its first publication date.
- Requests selecting too many vintages fail. ALFRED's own message: "You may only download 450 vintages at one time for a frequency of Daily". DPRIME (4,673 vintages) is therefore fetched in 11 consecutive blocks (`daily_chunk_size = 450`) and stitched. **Updated in Phase 3:** the earlier approach of sampling vintages gave incomplete history.
- Real-time history exists only from each series' first vintage. Stored real-time files reproduced ALFRED's own single-vintage answers for 7 series/date pairs (live tests).

## Behaviour
1. **Fetch** with timeout, bounded retries with exponential backoff (network errors, HTTP 429 and 5xx), per-host rate limit, size limit, host allowlist.
2. **Validate** the bytes (schema, duplicates, ordering, gaps, missing values, coverage). Validation never changes the data.
3. **Store**: if the SHA-256 matches a stored version, nothing is written (idempotent). Otherwise the bytes are written once, read-only.
4. **Record** URL, final URL, retrieval timestamp, HTTP status, content type, size, SHA-256, coverage and validation result in the manifest.
5. **Failure isolation**: one failing source does not stop the others. Invalid content is stored and flagged `passed: false`; downstream code must use only versions that passed.

## Acceptance criteria
- Rerunning without upstream changes creates no new raw files and leaves manifests byte-identical.
- `verify` recomputes every stored file's SHA-256 and compares it to its manifest.
- Header changes, duplicates, unsorted or missing periods, non-numeric values and HTML-instead-of-data are detected by tests.
- Tests do not touch the network except those marked `live`.

## Command
```bash
uv run capitallens-ingest run            # all groups
uv run capitallens-ingest run --groups fed_data --only fed_h15
uv run capitallens-ingest verify         # offline integrity check
uv run capitallens-ingest list           # summary of stored versions
```
