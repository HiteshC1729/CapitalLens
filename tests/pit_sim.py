"""Synthetic ALFRED-style histories with fully known publication dates.

Each series gets values that are a simple function of the period, published
``LAG[series]`` days after the period ends, and revised exactly once, 120 days after the
first publication (new value = first value + REVISION). Because everything is known in
advance, tests can assert exact point-in-time results.
"""

from __future__ import annotations

from datetime import date, timedelta

from capitallens.ingestion.realtime import RealtimeHistory
from capitallens.processing.calendar import add_quarters, quarter_end, quarter_range
from capitallens.processing.pointintime import PointInTimeInputs

FREQ = {
    "CORCCACBS": "quarterly",
    "DRCCLACBS": "quarterly",
    "UNRATE": "monthly",
    "GDPC1": "quarterly",
    "DSPIC96": "monthly",
    "CPIAUCSL": "monthly",
    "DPRIME": "daily",
}
LAG = {
    "CORCCACBS": 50,
    "DRCCLACBS": 50,
    "UNRATE": 5,
    "GDPC1": 29,
    "DSPIC96": 30,
    "CPIAUCSL": 17,
    "DPRIME": 1,
}
REVISION = 0.5
REVISION_AFTER_DAYS = 120
FIRST_VINTAGE = date(2009, 1, 2)
FIRST = "2009Q1"
LAST = "2014Q4"


def base_value(series: str, period: date) -> float:
    n = period.year * 12 + period.month
    return {
        "CORCCACBS": 4.0 + 0.01 * n % 3,
        "DRCCLACBS": 3.0 + 0.02 * n % 2,
        "UNRATE": 5.0 + 0.001 * (n - 24100),
        "GDPC1": 18000.0 + 25.0 * (n // 3 - 8000),
        "DSPIC96": 15000.0 + 10.0 * (n - 24100),
        "CPIAUCSL": 250.0 + 0.2 * (n - 24100),
        "DPRIME": 3.25 + 0.0001 * (period - date(2009, 1, 1)).days,
    }[series]


def _periods(series: str) -> list[date]:
    out: list[date] = []
    if FREQ[series] == "quarterly":
        for q in quarter_range(FIRST, LAST):
            out.append(date(int(q[:4]), 3 * (int(q[-1]) - 1) + 1, 1))
    elif FREQ[series] == "monthly":
        for q in quarter_range(FIRST, LAST):
            y, m0 = int(q[:4]), 3 * (int(q[-1]) - 1) + 1
            out += [date(y, m0 + k, 1) for k in range(3)]
    else:
        d = date(2009, 1, 1)
        while d <= quarter_end(LAST):
            if d.weekday() < 5:
                out.append(d)
            d += timedelta(days=1)
    return out


def period_end_of(series: str, period: date) -> date:
    if FREQ[series] == "daily":
        return period
    months = 3 if FREQ[series] == "quarterly" else 1
    m = period.month + months
    nxt = date(period.year + (m > 12), (m - 1) % 12 + 1, 1)
    return nxt - timedelta(days=1)


def make_history(series: str, *, extra_revision_value: float | None = None) -> RealtimeHistory:
    rows = []
    for p in _periods(series):
        pub = period_end_of(series, p) + timedelta(days=LAG[series])
        v1 = base_value(series, p)
        if series == "DPRIME":  # a policy rate is never revised
            rows.append((p, f"{v1:.4f}", max(pub, FIRST_VINTAGE + timedelta(days=1)), None))
            continue
        rev = pub + timedelta(days=REVISION_AFTER_DAYS)
        rows.append((p, f"{v1:.4f}", pub, rev - timedelta(days=1)))
        rows.append((p, f"{v1 + REVISION:.4f}", rev, None))
    if extra_revision_value is not None:  # inject a value that is only published in 2030
        p0 = rows[0][0]
        last = max(i for i, r in enumerate(rows) if r[0] == p0 and r[3] is None)
        p, v, s, _e = rows[last]
        rows[last] = (p, v, s, date(2029, 12, 31))  # close the current interval first
        rows.append((p0, f"{extra_revision_value:.4f}", date(2030, 1, 1), None))
    return RealtimeHistory(
        series_id=series,
        rows=rows,
        first_vintage=FIRST_VINTAGE,
        last_vintage=date(2015, 6, 1),
        chunked=False,
        vintages_sampled=False,
        source_sha256=("synthetic",),
    )


def make_inputs() -> PointInTimeInputs:
    return PointInTimeInputs({s: make_history(s) for s in FREQ}, dict(FREQ))


def origin_date(quarter: str) -> date:
    return quarter_end(quarter) + timedelta(days=LAG["CORCCACBS"])


__all__ = ["FREQ", "LAG", "add_quarters", "make_inputs", "make_history", "origin_date"]
