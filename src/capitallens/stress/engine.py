"""Capital sensitivity engine. ILLUSTRATIVE, NOT A REGULATORY STRESS TEST.

Deterministic pure functions. Units: money in USD billions, rates in percent.

Rate conventions (do not mix):
* ``annualized``: the Fed CHGDEL convention used by our forecast: quarterly net charge-offs x 4
  divided by average loans. One quarter's loss rate = annualized / 4.
* ``quarterly``: share of average balance lost in one quarter (the Fed stress-test
  nine-quarter tables use this). quarterly x 4 = annualized.
* ``cumulative``: sum of quarterly rates over a horizon. Only comparable at the same horizon.

Simplifications (each is an assumption, listed in every result):
1. Exposure (card balances) is fixed over the horizon, so average balance = exposure.
2. RWA is fixed.
3. Only INCREMENTAL losses (stressed minus baseline) reduce CET1, one for one, scaled by
   ``capital_pass_through``. Baseline losses are assumed absorbed by baseline earnings and
   existing allowances, so they are not deducted again (no double counting).
4. Omitted: provisions and allowance build (CECL), pre-provision net revenue, taxes (unless
   ``capital_pass_through`` < 1 is set as an assumption), dividends and buybacks, RWA changes,
   balance growth or run-off, recoveries timing, other loan books, market and operational losses.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from capitallens.processing.calendar import add_quarters

PathKind = Literal["model_forecast", "user_assumption", "fed_published_benchmark"]

BASE_ASSUMPTIONS = [
    "Exposure (credit card balances) is fixed over the horizon; average balance equals exposure.",
    "Risk-weighted assets are fixed over the horizon.",
    "Only incremental losses (stressed minus baseline) reduce CET1; baseline losses are assumed "
    "absorbed by baseline earnings and existing allowances.",
    "Incremental losses reduce CET1 one for one times capital_pass_through (1.0 = no tax shield).",
]
LIMITATIONS = [
    "Illustrative capital sensitivity, not a regulatory stress test and not equivalent to DFAST or CCAR.",
    "Incremental sensitivity only: it isolates card losses above the baseline with everything else fixed. "
    "It is not a forecast of any bank's future CET1 ratio.",
    "Hypothetical bank inputs; not a forecast of any actual bank's regulatory capital.",
    "Omits provisions and CECL allowance build, pre-provision net revenue, taxes (unless pass-through < 1), "
    "dividends and buybacks, RWA and balance changes, and all non-card losses.",
    "The charge-off forecast is retrospective (latest-revised data); revision bias is not removed.",
]
UNITS = {
    "money": "USD billions",
    "annualized_rate": "percent per year (quarterly net charge-offs x 4 / average balance)",
    "quarterly_rate": "percent of average balance lost in the quarter",
    "ratio": "percent",
    "impact": "basis points (1 bp = 0.01 percentage point)",
}


class BankInputs(BaseModel):
    """Balance-sheet inputs. Must be explicitly marked hypothetical."""

    model_config = ConfigDict(extra="forbid")

    name: str
    hypothetical: bool = Field(description="Must be True: results are illustrative")
    card_exposure_bn: float = Field(gt=0)
    cet1_bn: float = Field(gt=0)
    rwa_bn: float = Field(gt=0)
    capital_pass_through: float = Field(default=1.0, gt=0, le=1.0)

    @field_validator("hypothetical")
    @classmethod
    def _must_be_hypothetical(cls, v: bool) -> bool:
        if not v:
            raise ValueError("only clearly hypothetical bank inputs are supported")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> BankInputs:
        if self.cet1_bn >= self.rwa_bn:
            raise ValueError("CET1 must be smaller than RWA")
        if self.card_exposure_bn > self.rwa_bn * 2:
            raise ValueError("card exposure is implausibly large relative to RWA")
        return self


class LossPath(BaseModel):
    """Annualized charge-off rates by quarter, with their provenance."""

    model_config = ConfigDict(extra="forbid")

    annualized_rates_pct: list[float] = Field(min_length=1, max_length=40)
    kind: PathKind
    source: str
    assumption: str | None = None

    @field_validator("annualized_rates_pct")
    @classmethod
    def _rates(cls, v: list[float]) -> list[float]:
        for r in v:
            if not 0 <= r <= 100:
                raise ValueError(f"annualized charge-off rate {r} outside 0-100%")
        return v

    @model_validator(mode="after")
    def _multi_quarter_needs_label(self) -> LossPath:
        if (
            self.kind == "model_forecast"
            and len(self.annualized_rates_pct) > 1
            and not self.assumption
        ):
            raise ValueError(
                "a multi-quarter path built from a one-quarter forecast must state its assumption"
            )
        return self


class QuarterRow(BaseModel):
    quarter: str
    baseline_rate_annualized_pct: float
    stressed_rate_annualized_pct: float
    baseline_loss_bn: float
    stressed_loss_bn: float
    incremental_loss_bn: float
    cumulative_incremental_loss_bn: float
    cet1_bn: float
    cet1_ratio_pct: float


class StressResult(BaseModel):
    mode: str
    label: str = "ILLUSTRATIVE CAPITAL SENSITIVITY - NOT A REGULATORY STRESS TEST"
    result_type: str = (
        "incremental capital sensitivity: change in CET1 from losses above a stated baseline, all else "
        "held fixed. NOT a forecast of the bank's future capital ratio."
    )
    bank: BankInputs
    baseline_path: LossPath
    stressed_path: LossPath
    start_quarter: str
    quarters: list[QuarterRow]
    summary: dict[str, float]
    assumptions: list[str]
    limitations: list[str]
    units: dict[str, str]
    sources: list[str]


# ----- pure calculations -----
def quarterly_rate(annualized_pct: float) -> float:
    return annualized_pct / 4.0


def annualized_rate(quarterly_pct: float) -> float:
    return quarterly_pct * 4.0


def quarterly_loss(exposure_bn: float, annualized_pct: float) -> float:
    """Loss in one quarter with fixed exposure: exposure x (annualized / 4) / 100."""
    return exposure_bn * quarterly_rate(annualized_pct) / 100.0


def cet1_ratio(cet1_bn: float, rwa_bn: float) -> float:
    return 100.0 * cet1_bn / rwa_bn


def run(
    bank: BankInputs,
    baseline: LossPath,
    stressed: LossPath,
    start_quarter: str,
    mode: str,
    sources: list[str],
    extra_assumptions: list[str] | None = None,
    label: str | None = None,
) -> StressResult:
    if len(baseline.annualized_rates_pct) != len(stressed.annualized_rates_pct):
        raise ValueError("baseline and stressed paths must have the same horizon")
    cet1 = bank.cet1_bn
    cum_inc = 0.0
    rows = []
    for i, (b, s) in enumerate(
        zip(baseline.annualized_rates_pct, stressed.annualized_rates_pct, strict=True)
    ):
        bl = quarterly_loss(bank.card_exposure_bn, b)
        sl = quarterly_loss(bank.card_exposure_bn, s)
        inc = sl - bl
        cum_inc += inc
        cet1 -= inc * bank.capital_pass_through  # an incremental gain (inc < 0) adds back
        rows.append(
            QuarterRow(
                quarter=add_quarters(start_quarter, i),
                baseline_rate_annualized_pct=b,
                stressed_rate_annualized_pct=s,
                baseline_loss_bn=bl,
                stressed_loss_bn=sl,
                incremental_loss_bn=inc,
                cumulative_incremental_loss_bn=cum_inc,
                cet1_bn=cet1,
                cet1_ratio_pct=cet1_ratio(cet1, bank.rwa_bn),
            )
        )
    start = cet1_ratio(bank.cet1_bn, bank.rwa_bn)
    ratios = [r.cet1_ratio_pct for r in rows]
    n = len(rows)
    summary = {
        "horizon_quarters": float(n),
        "card_exposure_bn": bank.card_exposure_bn,
        "baseline_loss_bn": sum(r.baseline_loss_bn for r in rows),
        "stressed_loss_bn": sum(r.stressed_loss_bn for r in rows),
        "incremental_loss_bn": cum_inc,
        "baseline_cumulative_loss_rate_pct": sum(
            map(quarterly_rate, baseline.annualized_rates_pct)
        ),
        "stressed_cumulative_loss_rate_pct": sum(
            map(quarterly_rate, stressed.annualized_rates_pct)
        ),
        "cet1_start_bn": bank.cet1_bn,
        "cet1_end_bn": rows[-1].cet1_bn,
        "cet1_ratio_start_pct": start,
        "cet1_ratio_end_pct": ratios[-1],
        "cet1_ratio_min_pct": min(ratios),
        "impact_end_bps": (ratios[-1] - start) * 100.0,
        "impact_max_bps": (min(ratios) - start) * 100.0,
    }
    return StressResult(
        mode=mode,
        label=label or StressResult.model_fields["label"].default,
        bank=bank,
        baseline_path=baseline,
        stressed_path=stressed,
        start_quarter=start_quarter,
        quarters=rows,
        summary=summary,
        assumptions=[
            *BASE_ASSUMPTIONS,
            *(a for a in (baseline.assumption, stressed.assumption) if a),
            *(extra_assumptions or []),
        ],
        limitations=LIMITATIONS,
        units=UNITS,
        sources=sources,
    )
