"""Pure financial transformations on quarterly series.

Every function is deterministic, takes a pandas Series indexed by quarter label (sorted,
consecutive) and returns a Series on the same index. Missing inputs give missing outputs.
No interpolation, no forward-fill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from capitallens.processing.calendar import add_quarters


def require_consecutive_quarters(s: pd.Series) -> None:
    """Growth and lag arithmetic is only valid on a gap-free quarterly index."""
    idx = list(s.index)
    if idx != sorted(idx):
        raise ValueError("quarter index must be sorted")
    for a, b in zip(idx, idx[1:], strict=False):
        if add_quarters(a, 1) != b:
            raise ValueError(f"quarter index has a gap between {a} and {b}")


def annualized_growth_pct(level: pd.Series) -> pd.Series:
    """Quarter-on-quarter percent change expressed at an annual rate.

    ``100 * ((L_t / L_{t-1}) ** 4 - 1)``. This is the convention of BEA for real GDP, and
    the Federal Reserve uses it for GDP, income and CPI inflation in its scenarios.
    Compounding (not ``4 * pct``) keeps it consistent with an annual rate.
    """
    require_consecutive_quarters(level)
    ratio = level / level.shift(1)
    out = 100.0 * (ratio**4 - 1.0)
    return out.where(level.notna() & level.shift(1).notna())


def change(s: pd.Series, periods: int = 1) -> pd.Series:
    """Simple difference ``s_t - s_{t-periods}`` (percentage points for rates)."""
    require_consecutive_quarters(s)
    return s - s.shift(periods)


def trailing_mean(s: pd.Series, window: int) -> pd.Series:
    """Mean of the last ``window`` quarters *including* the current one.

    Requires every quarter in the window to be present; otherwise missing. Using only
    current and past values makes the statistic safe from look-ahead.
    """
    require_consecutive_quarters(s)
    return s.rolling(window=window, min_periods=window).mean()


def trailing_std(s: pd.Series, window: int) -> pd.Series:
    require_consecutive_quarters(s)
    return s.rolling(window=window, min_periods=window).std(ddof=1)


def lag(s: pd.Series, periods: int) -> pd.Series:
    if periods < 0:
        raise ValueError("negative lag would use future values")
    require_consecutive_quarters(s)
    return s.shift(periods)


def reindex_quarters(s: pd.Series, labels: list[str]) -> pd.Series:
    """Align to a complete quarter index. New quarters are NaN (explicitly absent)."""
    return s.reindex(labels).astype(float)


def to_float(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="raise").astype(np.float64)
