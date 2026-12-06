"""Synthetic stand-ins for source files. NOTHING here is real data.

Values are simple deterministic formulas so tests can state exact expectations. The shapes
(headers, SDMX layout, sentinel for missing values) copy the real formats.
"""

from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta

import numpy as np

from capitallens.processing.calendar import add_quarters, quarter_end, quarter_range

# Same 16 headers as the Fed scenario files. Four are the third-party columns we exclude.
DFAST_HEADER = [
    "Scenario Name", "Date", "Real GDP growth", "Nominal GDP growth",
    "Real disposable income growth", "Nominal disposable income growth", "Unemployment rate",
    "CPI inflation rate", "3-month Treasury rate", "5-year Treasury yield",
    "10-year Treasury yield", "BBB corporate yield", "Mortgage rate", "Prime rate",
    "Dow Jones Total Stock Market Index (Level)", "House Price Index (Level)",
    "Commercial Real Estate Price Index (Level)", "Market Volatility Index (Level)",
]  # fmt: skip
SENTINEL_COLUMNS = {
    "BBB corporate yield": "9999.1",
    "Mortgage rate": "9999.2",
    "Dow Jones Total Stock Market Index (Level)": "9999.3",
    "Market Volatility Index (Level)": "9999.4",
    "House Price Index (Level)": "9999.5",
    "Commercial Real Estate Price Index (Level)": "9999.6",
}


def _label(q: str) -> str:
    return f"{q[:4]} {q[4:]}"


def dfast_csv(name: str, first: str, last: str, *, seed: int = 0) -> bytes:
    """Synthetic scenario file. Restricted columns hold unmistakable sentinels (9999.x)."""
    rng = np.random.default_rng(seed)
    out = io.StringIO()
    out.write(",".join(DFAST_HEADER) + "\n")
    for i, q in enumerate(quarter_range(first, last)):
        row = {
            "Scenario Name": name,
            "Date": _label(q),
            "Real GDP growth": f"{2.0 + 0.1 * (i % 7) - 0.3:.1f}",
            "Nominal GDP growth": f"{4.0 + 0.1 * (i % 5):.1f}",
            "Real disposable income growth": f"{1.5 + 0.2 * (i % 6) - 0.4:.1f}",
            "Nominal disposable income growth": f"{3.5 + 0.1 * (i % 4):.1f}",
            "Unemployment rate": f"{4.0 + 0.1 * (i % 9):.1f}",
            "CPI inflation rate": f"{2.5 + 0.1 * (i % 5):.1f}",
            "3-month Treasury rate": f"{3.0 + 0.05 * (i % 8):.1f}",
            "5-year Treasury yield": f"{3.5 + 0.05 * (i % 8):.1f}",
            "10-year Treasury yield": f"{4.0 + 0.05 * (i % 8):.1f}",
            "Prime rate": f"{6.0 + 0.25 * (i % 6):.2f}",
            **SENTINEL_COLUMNS,
        }
        row["Real GDP growth"] = f"{float(row['Real GDP growth']) + float(rng.normal(0, 0.05)):.1f}"
        out.write(",".join(row[c] for c in DFAST_HEADER) + "\n")
    return out.getvalue().encode()


def sdmx_package(
    series: dict[str, list[tuple[str, str | None]]], member: str = "TEST_data.xml"
) -> bytes:
    """A zip holding an SDMX-like data file. ``None`` becomes the Fed's missing sentinel."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        '<message:MessageGroup xmlns:message="urn:m" xmlns:kf="urn:k" xmlns:frb="urn:f">',
        "<frb:DataSet>",
    ]
    for name, obs in series.items():
        lines.append(f'<kf:Series SERIES_NAME="{name}" UNIT="Percent">')
        lines.append("<frb:Annotations><frb:Note>ignored</frb:Note></frb:Annotations>")
        for period, value in obs:
            if value is None:
                lines.append(
                    f'<frb:Obs OBS_STATUS="ND" OBS_VALUE="-9999" TIME_PERIOD="{period}" />'
                )
            else:
                lines.append(
                    f'<frb:Obs OBS_STATUS="A" OBS_VALUE="{value}" TIME_PERIOD="{period}" />'
                )
        lines.append("</kf:Series>")
    lines += ["</frb:DataSet>", "</message:MessageGroup>"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member, "\n".join(lines))
        zf.writestr("TEST_struct.xml", "<structure/>")
    return buf.getvalue()


def quarterly_obs(first: str, last: str, f) -> list[tuple[str, str]]:
    """Quarter-end dated observations with value ``f(i)`` formatted to 2 decimals."""
    return [
        (quarter_end(q).isoformat(), f"{f(i):.2f}")
        for i, q in enumerate(quarter_range(first, last))
    ]


def daily_obs(
    start: date, end: date, rate, blanks: set[date] | None = None
) -> list[tuple[str, str | None]]:
    """Weekday observations. ``rate(d)`` gives the value. Dates in ``blanks`` are missing."""
    out: list[tuple[str, str | None]] = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            out.append((d.isoformat(), None if blanks and d in blanks else f"{rate(d):.2f}"))
        d += timedelta(days=1)
    return out


__all__ = [
    "DFAST_HEADER", "SENTINEL_COLUMNS", "add_quarters", "daily_obs",
    "dfast_csv", "quarterly_obs", "sdmx_package",
]  # fmt: skip
