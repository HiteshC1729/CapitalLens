"""Descriptive financial research on the permitted Federal Reserve panel.

Pure functions over the quarterly panel (index = quarter label). Results are descriptive:
correlations and episode statistics, not causal estimates. All values are latest-revised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from capitallens.processing.inspection import connect

# Episodes are defined by calendar windows chosen before looking at the results [A].
EPISODES = {
    "Early-1990s recession": ("1991Q1", "1993Q4"),
    "Dot-com recession": ("2001Q1", "2002Q4"),
    "Global financial crisis": ("2007Q3", "2011Q4"),
    "COVID-19": ("2020Q1", "2021Q4"),
    "Monetary tightening": ("2022Q1", "2024Q4"),
}

MACRO = ["unemployment_rate", "real_gdp_growth", "real_dpi_growth", "cpi_inflation", "prime_rate"]


def load_panel() -> pd.DataFrame:
    con = connect()
    df = con.execute("SELECT * FROM quarterly_economic_panel ORDER BY quarter").fetchdf()
    return df.set_index("quarter")


def to_dates(index: pd.Index) -> pd.DatetimeIndex:
    return pd.PeriodIndex(index, freq="Q").to_timestamp()


def descriptive_stats(panel: pd.DataFrame, start: str = "1991Q1") -> pd.DataFrame:
    p = panel.loc[start:]
    out = p.describe().T[["count", "mean", "std", "min", "max"]]
    out["min_quarter"] = p.idxmin()
    out["max_quarter"] = p.idxmax()
    out["latest"] = p.ffill().iloc[-1]  # display only: latest non-missing value
    out["latest_quarter"] = p.apply(lambda s: s.last_valid_index())
    return out


def episode_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Charge-off and delinquency behaviour inside each episode window."""
    rows = []
    for name, (a, b) in EPISODES.items():
        w = panel.loc[a:b]
        nco, dq = w["cc_nco_rate"], w["cc_delinquency_rate"]
        rows.append(
            {
                "episode": name,
                "window": f"{a}-{b}",
                "nco_start": nco.iloc[0],
                "nco_peak": nco.max(),
                "nco_peak_quarter": nco.idxmax(),
                "nco_rise_pp": nco.max() - nco.iloc[0],
                "dq_peak": dq.max(),
                "dq_peak_quarter": dq.idxmax(),
                "unemployment_peak": w["unemployment_rate"].max(),
                "unemployment_peak_quarter": w["unemployment_rate"].idxmax(),
                "prime_change_pp": w["prime_rate"].iloc[-1] - w["prime_rate"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def lagged_correlations(
    panel: pd.DataFrame,
    target: str = "cc_nco_rate",
    candidates: list[str] | None = None,
    lags: range = range(0, 9),
    start: str = "1991Q1",
    differenced: bool = False,
) -> pd.DataFrame:
    """corr(target_t, x_{t-k}) for k in ``lags``. Positive k means x leads the target.

    ``differenced=True`` uses quarter-on-quarter changes, which removes shared trends and
    avoids spurious correlation between persistent series.
    """
    candidates = candidates or ["cc_delinquency_rate", *MACRO]
    p = panel.loc[start:, [target, *candidates]]
    if differenced:
        p = p.diff()
    rows = []
    for c in candidates:
        for k in lags:
            pair = pd.concat([p[target], p[c].shift(k)], axis=1).dropna()
            rows.append(
                {
                    "variable": c,
                    "lag_quarters": k,
                    "corr": pair.iloc[:, 0].corr(pair.iloc[:, 1]),
                    "n": len(pair),
                }
            )
    return pd.DataFrame(rows)


@dataclass
class LeadTest:
    lag: int
    n: int
    r2_ar_only: float
    r2_with_dq: float
    dq_coef: float
    dq_t_stat: float


def delinquency_lead_test(
    panel: pd.DataFrame, max_lag: int = 4, start: str = "1991Q1"
) -> list[LeadTest]:
    """Does lagged delinquency add explanatory power beyond lagged charge-offs?

    Regress the change in charge-offs on its own lag and on the lag-k change in delinquency
    (OLS with an intercept). An in-sample test of incremental association, Granger-style.
    It is not a causal test and not an out-of-sample forecast test.
    """
    p = panel.loc[start:, ["cc_nco_rate", "cc_delinquency_rate"]].diff()
    out = []
    for k in range(1, max_lag + 1):
        d = pd.DataFrame(
            {
                "y": p["cc_nco_rate"],
                "y_lag": p["cc_nco_rate"].shift(1),
                "dq_lag": p["cc_delinquency_rate"].shift(k),
            }
        ).dropna()
        y = d["y"].to_numpy()
        x0 = np.column_stack([np.ones(len(d)), d["y_lag"]])
        x1 = np.column_stack([x0, d["dq_lag"]])
        r2_0 = _r2(y, x0)
        beta, se = _ols(y, x1)
        out.append(LeadTest(k, len(d), r2_0, _r2(y, x1), float(beta[-1]), float(beta[-1] / se[-1])))
    return out


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    sigma2 = resid @ resid / (len(y) - x.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(x.T @ x)))
    return beta, se


def _r2(y: np.ndarray, x: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    return float(1 - resid @ resid / ((y - y.mean()) @ (y - y.mean())))


def recent_performance(panel: pd.DataFrame, quarters: int = 12) -> pd.DataFrame:
    p = panel[["cc_nco_rate", "cc_delinquency_rate", "unemployment_rate", "prime_rate"]].iloc[
        -quarters:
    ]
    return p.assign(nco_yoy_change_pp=panel["cc_nco_rate"].diff(4).iloc[-quarters:])
