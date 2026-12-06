"""Quarter arithmetic and business-day classification.

A quarter is identified by its start date (e.g. 2026-07-01 is
2026Q3) and by a label such as ``2026Q3``. Labels sort correctly as strings.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

QUARTER_LABEL_RE = re.compile(r"^(\d{4})Q([1-4])$")
DFAST_QUARTER_RE = re.compile(r"^(\d{4}) Q([1-4])$")


def quarter_label(d: date | pd.Timestamp) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def quarter_start(label: str) -> date:
    m = QUARTER_LABEL_RE.match(label)
    if not m:
        raise ValueError(f"invalid quarter label: {label!r}")
    return date(int(m.group(1)), 3 * (int(m.group(2)) - 1) + 1, 1)


def quarter_end(label: str) -> date:
    return next_quarter_start(label) - timedelta(days=1)


def next_quarter_start(label: str) -> date:
    start = quarter_start(label)
    month = start.month + 3
    return date(start.year + (month > 12), month - 12 if month > 12 else month, 1)


def add_quarters(label: str, n: int) -> str:
    m = QUARTER_LABEL_RE.match(label)
    if not m:
        raise ValueError(f"invalid quarter label: {label!r}")
    index = int(m.group(1)) * 4 + int(m.group(2)) - 1 + n
    return f"{index // 4}Q{index % 4 + 1}"


def quarter_range(first: str, last: str) -> list[str]:
    out, cur = [], first
    while cur <= last:
        out.append(cur)
        cur = add_quarters(cur, 1)
    return out


def dfast_to_label(text: str) -> str:
    """``'2026 Q1'`` (Federal Reserve style) -> ``'2026Q1'``."""
    m = DFAST_QUARTER_RE.match(text)
    if not m:
        raise ValueError(f"invalid DFAST quarter: {text!r}")
    return f"{m.group(1)}Q{m.group(2)}"


def quarter_labels(dates: pd.Series) -> pd.Series:
    ts = pd.to_datetime(dates)
    return ts.dt.year.astype(str) + "Q" + ts.dt.quarter.astype(str)


_CAL = USFederalHolidayCalendar()


def federal_holidays(start: str, end: str) -> frozenset[pd.Timestamp]:
    return frozenset(_CAL.holidays(start, end))


def classify_blank_weekday(d: pd.Timestamp, holidays: frozenset[pd.Timestamp]) -> str:
    """Why is a weekday value blank? Only the *calendar* explanation is asserted.

    ``federal_holiday``: a US federal holiday, when no rate is normally published.
    ``other_non_publication``: any other weekday (for example Good Friday). The source
    does not say why the value is blank, so it is not called an error and not filled.
    """
    return "federal_holiday" if d in holidays else "other_non_publication"
