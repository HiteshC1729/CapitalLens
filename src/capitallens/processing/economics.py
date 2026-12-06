"""Level-based quarterly panel for the point-in-time infrastructure (no data source).

The MVP does NOT use this module's series ids to fetch anything: FRED is excluded. The ids
(CORCCACBS, UNRATE, ...) are labels used by ``pointintime.py`` and its synthetic tests. The
production panel is built in ``direct.py`` from Federal Reserve Board sources.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from capitallens.processing import transforms as tf
from capitallens.processing.calendar import quarter_range


@dataclass(frozen=True)
class Variable:
    series_id: str
    name: str
    description: str
    unit: str


VARIABLES: dict[str, Variable] = {
    v.series_id: v
    for v in [
        Variable("CORCCACBS", "cc_nco_rate", "Credit card net charge-off rate, SA, annualized, all commercial banks", "percent"),
        Variable("DRCCLACBS", "cc_delinquency_rate", "Credit card delinquency rate, SA, all commercial banks", "percent"),
        Variable("UNRATE", "unemployment_rate", "Civilian unemployment rate, SA, quarterly mean of monthly values", "percent"),
        Variable("GDPC1", "real_gdp", "Real GDP, chained 2017 dollars, SAAR (quarterly native)", "billions of chained 2017 USD, annual rate"),
        Variable("DSPIC96", "real_dpi", "Real disposable personal income, SAAR, quarterly mean of monthly values", "billions of chained 2017 USD, annual rate"),
        Variable("CPIAUCSL", "cpi", "CPI-U all items, SA, quarterly mean of monthly index", "index 1982-84=100"),
        Variable("DPRIME", "prime_rate", "Bank prime loan rate, mean of monthly means of daily values", "percent"),
    ]
}  # fmt: skip

LEVEL_COLUMNS = [v.name for v in VARIABLES.values()]
DERIVED_COLUMNS = ["real_gdp_growth", "real_dpi_growth", "cpi_inflation"]


def quarterly_panel(long: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    """Wide levels with standard names on a gap-free quarter index, plus growth rates.

    Quarters without a complete aggregate are NaN. Derived growth is NaN whenever either
    quarter it needs is NaN.
    """
    labels = quarter_range(first, last)
    wide = long.pivot(index="quarter", columns="series_id", values="value").reindex(labels)
    wide = wide.rename(columns={sid: v.name for sid, v in VARIABLES.items()})
    wide = wide.reindex(columns=LEVEL_COLUMNS).astype("float64")
    wide.index.name = "quarter"
    return add_growth(wide)


def add_growth(levels: pd.DataFrame) -> pd.DataFrame:
    out = levels.copy()
    out["real_gdp_growth"] = tf.annualized_growth_pct(out["real_gdp"])
    out["real_dpi_growth"] = tf.annualized_growth_pct(out["real_dpi"])
    out["cpi_inflation"] = tf.annualized_growth_pct(out["cpi"])
    return out
