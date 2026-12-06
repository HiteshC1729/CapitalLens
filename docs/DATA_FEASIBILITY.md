# Data Feasibility Assessment (historical)

> **Superseded in Phase 3.2.** This assessment was made with FRED/ALFRED data, which the project no longer uses
> (see `DATA_SOURCES.md`, section 5). Its FRED/ALFRED-derived figures have been removed. Only the qualitative conclusions are kept.

Date: 2026-12-06. No model was trained and no forecast skill was claimed in this assessment.

## Conclusions that still hold
- **Aggregate quarterly data are sufficient for a one-quarter-ahead model**, but only just. Roughly 140 labelled quarters from 1991 support a regularised linear model and a shallow tree-based challenger, not deep models.
- **Delinquency and the prime rate are the most useful credit inputs.** Macro variables add little and are available only to the end of the Fed's historical file.
- **Revisions and publication lags matter.** Charge-off figures are published after quarter end and later revised. Without a permitted vintage source, a back-test cannot be strictly point in time.
- **The Fed's 2026 stress-test scenarios** supply macro paths, but not card loss paths that a macro-only model could reproduce. The macro-only model was later rejected.
- **Bank-level data** (FFIEC Call Reports) and **borrower-level or regional data** (New York Fed, Philadelphia Fed) were sampled but not adopted: their terms were unresolved and the scope stayed aggregate.

## Decisions this assessment raised
Recorded and resolved in `DECISIONS.md` (D-A to D-I and the Phase 3.1 and 3.2 entries).
