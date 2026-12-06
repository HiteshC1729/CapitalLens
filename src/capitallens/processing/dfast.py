"""Normalize Federal Reserve stress-test scenario files and check them against FRED.

Original definitions are preserved in ``VARIABLE_DICTIONARY`` (original column name, the
source the Fed states, units, and whether we keep it). Standardization renames columns,
converts ``'2026 Q1'`` to ``'2026Q1'`` and drops restricted third-party columns. Retained
values are not changed.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

from capitallens.config.sources import SourcesConfig
from capitallens.ingestion.store import RawStore
from capitallens.processing.calendar import add_quarters, dfast_to_label

PCT_ANNUALIZED = "percent, annualized quarterly change"
PCT = "percent"
LEVEL = "index level"

# (original header, standard name, unit, our counterpart, source stated by the Fed, permitted)
# Source text is quoted from the Fed's own definitions PDF (domestic-data-definitions-2025.pdf).
# permitted=True: the Fed attributes the series to BEA, BLS or to the Board itself (H.15 or
# Board-staff constructed). permitted=False: third-party proprietary data, or inputs the Fed
# does not state (excluded conservatively). Excluded columns are checked for presence in the
# raw file (schema check) and then dropped. They are never stored in processed tables.
_ROWS: list[tuple[str, str, str, str | None, str, bool]] = [
    ("Real GDP growth", "real_gdp_growth", PCT_ANNUALIZED, "real_gdp_growth",
     "Bureau of Economic Analysis (NIPA table 1.1.6, line 1)", True),
    ("Nominal GDP growth", "nominal_gdp_growth", PCT_ANNUALIZED, None,
     "Bureau of Economic Analysis (NIPA table 1.1.5, line 1)", True),
    ("Real disposable income growth", "real_dpi_growth", PCT_ANNUALIZED, "real_dpi_growth",
     "Bureau of Economic Analysis (NIPA table 2.1, line 27, and table 1.1.4, line 2)", True),
    ("Nominal disposable income growth", "nominal_dpi_growth", PCT_ANNUALIZED, None,
     "Bureau of Economic Analysis (NIPA table 2.1, line 27)", True),
    ("Unemployment rate", "unemployment_rate", PCT, "unemployment_rate",
     "Bureau of Labor Statistics (series LNS14000000), quarterly average of SA monthly rates", True),
    ("CPI inflation rate", "cpi_inflation", PCT_ANNUALIZED, "cpi_inflation",
     "Bureau of Labor Statistics (series CUSR0000SA0), annualized", True),
    ("3-month Treasury rate", "treasury_3m_rate", PCT, None,
     "Federal Reserve Board H.15 (series RIFSGFSM03_N.B), quarterly average", True),
    ("5-year Treasury yield", "treasury_5y_yield", PCT, None,
     "Constructed for the FRB/U.S. model (Svensson method), quarterly average", True),
    ("10-year Treasury yield", "treasury_10y_yield", PCT, None,
     "Constructed by Federal Reserve staff (Svensson method), quarterly average", True),
    ("BBB corporate yield", "bbb_corporate_yield", PCT, None,
     "ICE Data Indices, LLC, used with permission (C4A4 series)", False),
    ("Mortgage rate", "mortgage_rate", PCT, None,
     "Federal Home Loan Mortgage Corporation Primary Mortgage Market Survey", False),
    ("Prime rate", "prime_rate", PCT, "prime_rate",
     "Federal Reserve Board H.15, quarterly average of monthly series", True),
    ("Dow Jones Total Stock Market Index (Level)", "dow_jones_total_stock_market_index", LEVEL, None,
     "End-of-quarter value via Bloomberg Finance L.P.", False),
    ("House Price Index (Level)", "house_price_index", LEVEL, None,
     "Z.1 Financial Accounts (series FL075035243.Q). Underlying inputs not stated by the Fed", False),
    ("Commercial Real Estate Price Index (Level)", "cre_price_index", LEVEL, None,
     "Z.1 Financial Accounts (series FL075035503.Q). Underlying inputs not stated by the Fed", False),
    ("Market Volatility Index (Level)", "market_volatility_index", LEVEL, None,
     "Chicago Board Options Exchange via Bloomberg Finance L.P.", False),
]  # fmt: skip

VARIABLE_DICTIONARY = pd.DataFrame(
    _ROWS,
    columns=[
        "original_name",
        "standard_name",
        "unit",
        "our_counterpart",
        "fed_stated_source",
        "permitted",
    ],
)
RENAME = dict(
    zip(VARIABLE_DICTIONARY["original_name"], VARIABLE_DICTIONARY["standard_name"], strict=True)
)
ALL_FED_VARIABLES = list(VARIABLE_DICTIONARY["standard_name"])
SCENARIO_VARIABLES = list(
    VARIABLE_DICTIONARY.loc[VARIABLE_DICTIONARY["permitted"], "standard_name"]
)
RESTRICTED_VARIABLES = [v for v in ALL_FED_VARIABLES if v not in SCENARIO_VARIABLES]
COMPARABLE = [c for c in VARIABLE_DICTIONARY["our_counterpart"].dropna()]

FILES = {
    "actual": ("dfast_historic_domestic", "Actual"),
    "baseline": ("dfast_baseline_domestic", "Supervisory Baseline"),
    "severely_adverse": ("dfast_severely_adverse_domestic", "Supervisory Severely Adverse"),
}


@dataclass(frozen=True)
class ScenarioData:
    table: pd.DataFrame
    source_sha256: dict[str, str]


def normalize_scenario_csv(content: bytes, scenario_id: str, expected_name: str) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", dtype={"Date": str})
    if (raw["Scenario Name"] != expected_name).any():
        raise ValueError(
            f"{scenario_id}: unexpected scenario name(s) {raw['Scenario Name'].unique()}"
        )
    missing = set(RENAME) - set(raw.columns)
    extra = set(raw.columns) - set(RENAME) - {"Scenario Name", "Date"}
    if missing or extra:
        raise ValueError(
            f"{scenario_id}: schema differs from dictionary (missing={missing}, extra={extra})"
        )
    out = raw.rename(columns=RENAME)
    out.insert(0, "quarter", out.pop("Date").map(dfast_to_label))
    out.insert(0, "scenario_name", out.pop("Scenario Name"))
    out.insert(0, "scenario_id", scenario_id)
    out[SCENARIO_VARIABLES] = (
        out[SCENARIO_VARIABLES].apply(pd.to_numeric, errors="raise").astype("float64")
    )
    return out[["scenario_id", "scenario_name", "quarter", *SCENARIO_VARIABLES]]


def load_scenarios(store: RawStore, config: SourcesConfig) -> ScenarioData:
    del config
    frames, shas = [], {}
    for scenario_id, (source_id, name) in FILES.items():
        version = store.load_manifest("fed_dfast", source_id, "").latest_passed()
        if version is None:
            raise FileNotFoundError(f"no validated file for {source_id}; run capitallens-ingest")
        df = normalize_scenario_csv(store.read_version_bytes(version), scenario_id, name)
        df["source_sha256"] = version.sha256
        shas[scenario_id] = version.sha256
        frames.append(df)
    table = pd.concat(frames, ignore_index=True)
    check_scenario_structure(table)
    return ScenarioData(table, shas)


def check_scenario_structure(table: pd.DataFrame) -> None:
    """The scenarios must continue the historical file by exactly one quarter."""
    actual = table[table["scenario_id"] == "actual"]["quarter"].tolist()
    if actual != sorted(actual) or len(set(actual)) != len(actual):
        raise ValueError("actual history is not strictly increasing")
    for sid in ("baseline", "severely_adverse"):
        q = table[table["scenario_id"] == sid]["quarter"].tolist()
        if not q:
            raise ValueError(f"scenario {sid} is empty")
        if add_quarters(actual[-1], 1) != q[0]:
            raise ValueError(f"{sid} starts at {q[0]}, expected {add_quarters(actual[-1], 1)}")
        for a, b in zip(q, q[1:], strict=False):
            if add_quarters(a, 1) != b:
                raise ValueError(f"{sid} has a gap between {a} and {b}")


def compatibility_report(
    actual: pd.DataFrame,
    panel: pd.DataFrame,
    rounding_tolerance: float = 0.051,
    variables: list[str] | None = None,
) -> pd.DataFrame:
    """Compare the Fed's published quarterly values with our own quarterly aggregation.

    ``actual`` has a ``quarter`` column. ``panel`` is indexed by quarter. The Fed rounds to
    one decimal, so differences up to ``rounding_tolerance`` count as agreement. Larger
    differences are expected when the Fed used an earlier data vintage.
    """
    a = actual.set_index("quarter")
    rows = []
    for var in variables or COMPARABLE:
        both = pd.concat({"fed": a[var], "ours": panel[var]}, axis=1).dropna()
        d = (both["ours"] - both["fed"]).abs()
        worst = d.idxmax() if len(d) else None
        rows.append(
            {
                "variable": var,
                "n_compared": len(d),
                "first_quarter": both.index.min() if len(d) else None,
                "last_quarter": both.index.max() if len(d) else None,
                "mean_abs_diff": float(d.mean()) if len(d) else np.nan,
                "median_abs_diff": float(d.median()) if len(d) else np.nan,
                "max_abs_diff": float(d.max()) if len(d) else np.nan,
                "worst_quarter": worst,
                "share_within_rounding": float((d <= rounding_tolerance).mean())
                if len(d)
                else np.nan,
                "share_within_0_25": float((d <= 0.25).mean()) if len(d) else np.nan,
            }
        )
    return pd.DataFrame(rows)
