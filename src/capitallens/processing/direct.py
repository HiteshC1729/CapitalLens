"""Build the MVP quarterly panel from permitted Federal Reserve Board sources only.

Sources and what each supplies:

* CHGDEL package: credit card charge-off rate and delinquency rate (quarterly, 1985 and 1991 on).
* H.15 package: bank prime loan rate (daily). Aggregated to quarters here.
* DFAST ``actual`` file: unemployment, real GDP growth, real disposable income growth and
  CPI inflation as the Fed publishes them (quarterly, to 2025Q4). The Fed attributes these
  to BLS and BEA. We take them from the Fed's file, never from BLS or BEA directly.

The panel is **retrospective**: every value is the latest one in the file we hold. The
macro variables stop at the last quarter of the Fed's historical file, so later quarters
are missing (not estimated).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from capitallens.config.sources import SeriesSpec, SourcesConfig
from capitallens.ingestion.fedpackage import read_series
from capitallens.ingestion.store import RawStore
from capitallens.processing.aggregate import ObservationFrame, aggregate_quarterly
from capitallens.processing.calendar import (
    classify_blank_weekday,
    federal_holidays,
    quarter_range,
)

# series id (config) -> standard panel column
PACKAGE_COLUMNS = {
    "FRB_CC_CHARGEOFF_RATE": "cc_nco_rate",
    "FRB_CC_DELINQUENCY_RATE": "cc_delinquency_rate",
    "FRB_PRIME_RATE": "prime_rate",
}
# panel column -> variable name in the Fed's historical (actual) scenario file
DFAST_COLUMNS = ["unemployment_rate", "real_gdp_growth", "real_dpi_growth", "cpi_inflation"]
PANEL_COLUMNS = [
    "cc_nco_rate",
    "cc_delinquency_rate",
    "unemployment_rate",
    "real_gdp_growth",
    "real_dpi_growth",
    "cpi_inflation",
    "prime_rate",
]
OBS_COLUMNS = [
    "series_id",
    "observation_date",
    "value",
    "is_blank",
    "blank_class",
    "frequency",
    "unit",
    "seasonal_adjustment",
    "source_sha256",
]


def _classify_blanks(df: pd.DataFrame, frequency: str) -> pd.Series:
    blank = df["value"].isna()
    if frequency != "daily":
        return pd.Series(np.where(blank, "blank_in_source", ""), index=df.index)
    holidays = federal_holidays(
        str(df["observation_date"].min().date()), str(df["observation_date"].max().date())
    )
    return pd.Series(
        [
            ("weekend" if d.weekday() >= 5 else classify_blank_weekday(d, holidays)) if b else ""
            for d, b in zip(df["observation_date"], blank, strict=True)
        ],
        index=df.index,
    )


def _to_start(dates: pd.Series, frequency: str) -> pd.Series:
    """Fed quarterly dates are quarter-end days. Convert to the quarter's first day."""
    ts = pd.to_datetime(dates, format="%Y-%m-%d")
    if frequency == "quarterly":
        return ts.dt.to_period("Q").dt.start_time
    return ts


def observations_from_package(
    zip_bytes: bytes, member: str, spec: SeriesSpec, series_name: str, max_member_bytes: int,
    source_sha256: str,
) -> pd.DataFrame:  # fmt: skip
    found = read_series(zip_bytes, member, [series_name], max_member_bytes)
    if series_name not in found:
        raise KeyError(f"{series_name} not in package")
    rows = found[series_name]
    df = pd.DataFrame(
        {
            "observation_date": _to_start(pd.Series([p for p, _ in rows]), spec.frequency),
            "value": pd.to_numeric(pd.Series([v for _, v in rows], dtype="object"), errors="raise"),
        }
    ).astype({"value": "float64"})
    df.insert(0, "series_id", spec.id)
    df["is_blank"] = df["value"].isna()
    df["blank_class"] = _classify_blanks(df, spec.frequency)
    df["frequency"] = spec.frequency
    df["unit"] = spec.units
    df["seasonal_adjustment"] = spec.seasonal_adjustment
    df["source_sha256"] = source_sha256
    return df[OBS_COLUMNS]


def load_observations(store: RawStore, config: SourcesConfig) -> pd.DataFrame:
    """All Fed-package series as one standardized long table with lineage."""
    frames = []
    for pkg in config.fed_packages:
        version = store.load_manifest("fed_data", pkg.id, "").latest_passed()
        if version is None:
            raise FileNotFoundError(f"no validated file for {pkg.id}; run capitallens-ingest")
        content = store.read_version_bytes(version)
        for spec in pkg.series:
            frames.append(
                observations_from_package(
                    content,
                    pkg.data_member,
                    spec,
                    spec.series_name,
                    pkg.max_member_bytes,
                    version.sha256,
                )  # fmt: skip
            )
    return pd.concat(frames, ignore_index=True)


def quarterly_long(obs: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for sid, grp in obs.groupby("series_id", sort=True):
        frame = ObservationFrame(
            sid, str(grp["frequency"].iloc[0]), grp[["observation_date", "value"]]
        )
        parts.append(aggregate_quarterly(frame))
    return pd.concat(parts, ignore_index=True)


def build_panel(qlong: pd.DataFrame, actual: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    """Combine package series and Fed historical macro series on a gap-free quarter index.

    ``actual`` is the Fed's historical scenario table (columns ``quarter`` + variables).
    Quarters outside a source's coverage are NaN. Nothing is filled.
    """
    labels = quarter_range(first, last)
    wide = qlong.pivot(index="quarter", columns="series_id", values="value").reindex(labels)
    panel = pd.DataFrame(index=pd.Index(labels, name="quarter"))
    for sid, col in PACKAGE_COLUMNS.items():
        panel[col] = wide[sid].astype("float64")
    macro = actual.set_index("quarter")[DFAST_COLUMNS].reindex(labels)
    for col in DFAST_COLUMNS:
        panel[col] = macro[col].astype("float64")
    return panel[PANEL_COLUMNS]
