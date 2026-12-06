# Capital Sensitivity Engine

**ILLUSTRATIVE CAPITAL SENSITIVITY. NOT A REGULATORY STRESS TEST.** It is not equivalent to DFAST or CCAR. All bank inputs are hypothetical. Code: `src/capitallens/stress/`. Regenerate the results with `uv run python -m capitallens.stress.report` (outputs in `reports/stress/`, gitignored).

## Modes

| Mode | Stressed path | Baseline | Source label |
|---|---|---|---|
| `forecast_baseline` | the model forecast, **one quarter only** | same | our forecast (reduced Ridge), retrospective |
| `user_scenario` | user-defined annualized charge-off rates | forecast held constant (**assumption**) or a user path | hypothetical |
| `fed_benchmark` | **benchmark-inspired illustrative sensitivity**: the Fed's published 2026 severely adverse card loss rates (aggregate of 32 banks) applied to a hypothetical bank. Loss definitions not verified as comparable | forecast held constant over 9 quarters (**assumption**) | Federal Reserve rates, our calculation |

The rejected scenario (macro-only) model is never used. The one-quarter forecast is never extended over several quarters unless the result says so in its assumptions.

**What the results are.** Every result is *incremental capital sensitivity*: the change in CET1 from card losses above a stated baseline, with everything else held fixed. It is **not** a forecast of any bank's future capital ratio.

## Formulas (money in USD billions, rates in percent)

- **Quarterly rate** = annualized rate / 4. The Fed's CHGDEL rate (our target) is annualized. The Fed's nine-quarter stress-test card rates are quarterly, so they are converted with ×4 to annualized.
- **Quarterly loss** = exposure × (annualized rate / 4) / 100, with fixed exposure.
- **Incremental loss** for quarter `t` = stressed loss − baseline loss.
- **CET1** at `t` = CET1 at `t−1` − incremental loss × `capital_pass_through` (default 1.0).
- **CET1 ratio** = 100 × CET1 / RWA, with RWA fixed.
- **Impact (bps)** = (ratio at the horizon end − starting ratio) × 100. The minimum over the horizon is also reported.
- **Cumulative loss rate** = sum of quarterly rates. Compare it only at the same horizon.

Only incremental losses hit capital. Baseline losses are assumed covered by baseline earnings and existing allowances, so they are not deducted twice.

## Omitted effects (assumptions)
- Exposure and RWA are fixed. There is no balance growth, run-off or RWA change.
- No provisions or CECL allowance build. A real bank reserves for lifetime losses up front, so capital hits come earlier than charge-offs.
- No pre-provision net revenue, taxes (unless `capital_pass_through` < 1), dividends or buybacks.
- Card losses only. No other loan books, no market or operational losses.
- The Fed benchmark rates are an aggregate for 32 large banks. The population differs from all commercial banks and from any single bank. Whether the Fed's "loan losses" equal net charge-offs exactly is **not verified**.

## Worked example: Hypothetical Bank A
Inputs: card exposure $100bn, CET1 $60bn, RWA $500bn, so the starting CET1 ratio is 12.00%.

**By hand, two quarters.** Baseline 4% annualized; stressed 8% then 12%.
- **Q1:** baseline loss 100 × 1% = 1.0; stressed loss 2.0; incremental 1.0. CET1 59.0, ratio 11.80%.
- **Q2:** baseline loss 1.0; stressed loss 3.0; incremental 2.0. CET1 57.0, ratio 11.40%.
- **Impact:** −60 bps. Cumulative stressed loss rate 5%. This case is a unit test.

**Engine results.** Baseline: the 2026Q4 forecast of 3.595% annualized, held constant where stated.

| Scenario | Quarters | Baseline loss | Stressed loss | Incremental | CET1 end | Impact |
|---|---|---|---|---|---|---|
| Forecast baseline (2026Q4) | 1 | $0.90bn | $0.90bn | 0 | 12.00% | 0 bps |
| Moderate: rise to 6.0% over 4 quarters, hold (assumption) | 8 | $7.19bn | $11.10bn | $3.91bn | 11.22% | **−78 bps** |
| Severe, GFC-like: rise to the 2009Q4 peak of 10.54% (assumption) | 9 | $8.09bn | $18.71bn | $10.62bn | 9.88% | **−212 bps** |
| Fed-benchmark-inspired: 2026 severely adverse card rates (definitions not verified comparable) | 9 | $8.09bn | $17.10bn | $9.01bn | 10.20% | **−180 bps** |

**Fed's own published figures, shown separately.** These are not our calculation and not comparable with it.
- 32-bank aggregate card losses: $202.9bn over 9 quarters, a cumulative rate of 17.1%.
- Aggregate CET1 ratio: 11.5% in PQ1, a minimum of 11.2% in PQ4, and 12.7% in PQ9.
- The Fed's ratio includes all loan losses, revenue, provisions, taxes and balance-sheet changes. Ours covers card losses only.

**Consistency check.** With fixed exposure, our cumulative stressed rate under the Fed path (17.10%) reproduces the Fed's published cumulative card loss rate (17.1%). This is tested.

## Integration (`capitallens.stress.api`)
Every function returns a JSON-serializable dict with inputs, paths and provenance, per-quarter rows, summary, assumptions, limitations, units and sources.

- `get_forecast(config="reduced")`: the forecast, band, estimator identity and backtest metrics. It refuses rejected configurations.
- `make_bank(card_exposure_bn, cet1_bn, rwa_bn, name, capital_pass_through)`: validated, always hypothetical.
- `run_baseline(bank)`, `run_user_scenario(stressed_annualized_pct, bank, description, baseline_annualized_pct)`, `run_fed_benchmark(bank)`, `run_example_scenarios(bank)`.
