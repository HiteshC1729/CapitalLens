"""The three analytical modes, plus the hypothetical example bank and example scenarios.

1. ``forecast_baseline``: expected card losses at the selected model's next-quarter forecast.
2. ``user_scenario``: a user-defined stressed path against a stated baseline.
3. ``fed_benchmark``: BENCHMARK-INSPIRED illustrative sensitivity. The Federal Reserve's
   published 2026 severely adverse aggregate card loss rates applied to the hypothetical bank.
   Loss definitions and populations are not verified as comparable. The Fed's own published
   capital figures are shown separately and never mixed with our calculation.
"""

from __future__ import annotations

import csv
import io

from capitallens.config.settings import Settings
from capitallens.ingestion.store import RawStore
from capitallens.models.train import forecast as model_forecast
from capitallens.stress import engine as eng

EXAMPLE_BANK = eng.BankInputs(
    name="Hypothetical Bank A (illustrative inputs, not a real bank)",
    hypothetical=True,
    card_exposure_bn=100.0,
    cet1_bn=60.0,
    rwa_bn=500.0,
)
FORECAST_SOURCE = (
    "CapitalLens reduced Ridge model, one-quarter-ahead forecast (retrospective; Fed CHGDEL data)"
)
FED_SOURCE = "Board of Governors of the Federal Reserve System, 2026 Stress Test, Detailed Nine-Quarter Paths (severely adverse, aggregate of 32 participating banks)"
FED_LABEL = (
    "BENCHMARK-INSPIRED ILLUSTRATIVE SENSITIVITY - Fed published loss rates applied to a hypothetical bank; "
    "loss definitions and populations not verified as comparable. NOT A REGULATORY STRESS TEST."
)
CONSTANT_RATE = "Baseline holds the one-quarter model forecast constant for every quarter of the horizon (ASSUMPTION, not a multi-quarter forecast)."


def _forecast() -> tuple[float, str]:
    f = model_forecast("reduced")
    return f.forecast, f.target_quarter


def baseline_path(quarters: int) -> tuple[eng.LossPath, str]:
    rate, start = _forecast()
    return (
        eng.LossPath(
            annualized_rates_pct=[rate] * quarters,
            kind="model_forecast",
            source=FORECAST_SOURCE,
            assumption=CONSTANT_RATE if quarters > 1 else None,
        ),
        start,
    )


def forecast_baseline(bank: eng.BankInputs = EXAMPLE_BANK) -> eng.StressResult:
    """One quarter only: the forecast is never extrapolated in this mode."""
    path, start = baseline_path(1)
    return eng.run(bank, path, path, start, "forecast_baseline", [FORECAST_SOURCE])


def user_scenario(
    stressed_annualized_pct: list[float],
    bank: eng.BankInputs = EXAMPLE_BANK,
    description: str = "User-defined stressed charge-off path",
    baseline_annualized_pct: list[float] | None = None,
) -> eng.StressResult:
    n = len(stressed_annualized_pct)
    if baseline_annualized_pct is None:
        base, start = baseline_path(n)
    else:
        _, start = _forecast()
        base = eng.LossPath(annualized_rates_pct=baseline_annualized_pct, kind="user_assumption",
                            source="user", assumption="User-defined baseline path (ASSUMPTION).")  # fmt: skip
    stressed = eng.LossPath(annualized_rates_pct=stressed_annualized_pct, kind="user_assumption",
                            source="user", assumption=f"{description} (ASSUMPTION, hypothetical).")  # fmt: skip
    return eng.run(bank, base, stressed, start, "user_scenario", [FORECAST_SOURCE, "user input"])


def fed_published_card_path() -> dict:
    """The Fed's published aggregate card loss path, as published (quarterly, non-annualized)."""
    s = RawStore(Settings().data_path)
    v = s.load_manifest("fed_dfast", "dfast_nine_quarter_paths", "").latest_passed()
    rows = list(csv.reader(io.StringIO(s.read_version_bytes(v).decode("utf-8-sig"))))
    get = {r[0]: [float(x) for x in r[1:10]] for r in rows if r and r[0] in (
        "Loan loss rate, credit cards", "Loan losses, credit cards",
        "Common equity tier 1 capital ratio", "Common equity tier 1 capital", "Risk-weighted assets")}  # fmt: skip
    q = get["Loan loss rate, credit cards"]
    return {
        "scenario": "2026 supervisory severely adverse",
        "population": "aggregate of 32 participating banks (not all commercial banks)",
        "horizon": "9 projection quarters (PQ1-PQ9), from 2026Q1",
        "quarterly_loss_rate_pct": q,
        "cumulative_loss_rate_pct": round(sum(q), 2),
        "card_losses_bn": get["Loan losses, credit cards"],
        "published_cet1_ratio_pct": get["Common equity tier 1 capital ratio"],
        "source": FED_SOURCE,
        "raw_sha256": v.sha256,
        "definition_note": "Fed rate = projected card loan losses / average card balances, per quarter, "
        "not annualized. Whether Fed 'loan losses' equal net charge-offs exactly is NOT verified.",
    }


def fed_benchmark(bank: eng.BankInputs = EXAMPLE_BANK) -> tuple[eng.StressResult, dict]:
    """Apply the Fed's published severely adverse card loss path to the hypothetical bank.

    Converted from quarterly to annualized (x4) so both paths share one convention. Baseline =
    our forecast held constant over the same 9 quarters (stated assumption).
    """
    fed = fed_published_card_path()
    stressed = eng.LossPath(
        annualized_rates_pct=[eng.annualized_rate(q) for q in fed["quarterly_loss_rate_pct"]],
        kind="fed_published_benchmark",
        source=fed["source"],
        assumption="Fed aggregate severely adverse card loss rates (32 large banks) applied to the "
        "hypothetical bank; quarterly rates converted to annualized x4. Population differs from ours.",
    )
    base, _ = baseline_path(9)
    result = eng.run(
        bank, base, stressed, "2026Q1", "fed_benchmark", [FED_SOURCE, FORECAST_SOURCE],
        ["The Fed path starts 2026Q1; our forecast is for a later quarter and is used only as a level.",
         "Loss definitions are NOT verified as comparable: Fed 'loan losses' (32 large banks, Fed models) vs "
         "our CHGDEL net charge-off rate (all commercial banks)."],
        label=FED_LABEL,
    )  # fmt: skip
    published = {
        "label": "PUBLISHED BY THE FEDERAL RESERVE (aggregate, Fed models). Not our calculation.",
        "cet1_ratio_pq1_to_pq9_pct": fed["published_cet1_ratio_pct"],
        "cet1_ratio_min_pct": min(fed["published_cet1_ratio_pct"]),
        "card_losses_9q_bn": round(sum(fed["card_losses_bn"]), 1),
        "cumulative_card_loss_rate_pct": fed["cumulative_loss_rate_pct"],
        "comparability": "Fed capital ratios include all loan losses, revenue, taxes, provisions and "
        "balance-sheet changes for 32 banks. Not comparable with our card-only incremental calculation.",
    }
    return result, published


EXAMPLE_SCENARIOS = {
    # Stated assumptions for illustration; the peak levels reference verified history.
    "moderate": ("Rise to 6.0% annualized over 4 quarters, then hold for 4 quarters",
                 [4.2, 4.8, 5.4, 6.0, 6.0, 6.0, 6.0, 6.0]),
    "severe_gfc_like": ("Rise to the 2009Q4 historical peak of 10.54% over 6 quarters, then ease",
                        [4.8, 6.0, 7.5, 9.0, 10.0, 10.54, 10.0, 9.0, 8.0]),
}  # fmt: skip
