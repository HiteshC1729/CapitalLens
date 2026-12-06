"""Generic real-time (vintage) helpers. No network access and no source-specific code.

Kept as reusable point-in-time infrastructure. A history is a list of rows
``(period, value, realtime_start, realtime_end)``: the value was published on
``realtime_start`` and stayed current until ``realtime_end`` (inclusive; ``None`` means
still current). No permitted vintage source exists for the MVP, so this is exercised by
synthetic data in the tests. When a permitted vintage source is established it plugs in
here.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

RealtimeRow = tuple[date, str, date, date | None]


def chunk_vintages(dates: list[str], size: int) -> list[list[str]]:
    """Consecutive, non-overlapping blocks of at most ``size`` vintage dates."""
    return [dates[i : i + size] for i in range(0, len(dates), size)]


def merge_realtime_chunks(chunks: list[list[RealtimeRow]]) -> list[RealtimeRow]:
    """Stitch real-time rows fetched in consecutive vintage blocks into one history.

    Within a block a vintage source reports, per observation, the first selected vintage at which
    each distinct value appeared. Blocks tile the full vintage list, so the first block
    containing an observation gives its true first-publication date. For each observation
    we sort events by start date, merge consecutive events with an equal value (this joins
    the artificial split at block boundaries) and close every interval the day before the
    next one starts. The last interval keeps the source's own end (open = still current).
    Verified earlier against a vintage source at 6 dates; tested on random synthetic histories.
    """

    events: dict[date, list[tuple[date, str, date | None, int]]] = defaultdict(list)
    for k, rows in enumerate(chunks):
        for period, value, start, end in rows:
            events[period].append((start, value, end, k))
    merged: list[RealtimeRow] = []
    for period in sorted(events):
        evs: list[tuple[date, str, date | None]] = []
        for start, value, end, _k in sorted(events[period], key=lambda e: (e[0], e[3])):
            if evs and evs[-1][1] == value:
                evs[-1] = (evs[-1][0], value, end)
            else:
                evs.append((start, value, end))
        for i, (start, value, end) in enumerate(evs):
            closed = evs[i + 1][0] - timedelta(days=1) if i + 1 < len(evs) else end
            merged.append((period, value, start, closed))
    return merged


def rows_as_of(realtime_rows: list[RealtimeRow], as_of: date) -> list[RealtimeRow]:
    """The real-time rows whose interval contains ``as_of`` (both ends inclusive)."""
    return [r for r in realtime_rows if r[2] <= as_of and (r[3] is None or as_of <= r[3])]


def values_as_of(
    realtime_rows: list[tuple[date, str, date, date | None]], as_of: date
) -> dict[date, str]:
    """Values that were published and valid on ``as_of``.

    ``realtime_rows`` are (period, value, realtime_start, realtime_end) tuples where an
    empty ``realtime_end`` (None) means "still current". Both ends are inclusive.
    Point-in-time correctness depends on the source's own history: before a series' first
    vintage there is no real-time record.
    """
    return {period: value for period, value, _start, _end in rows_as_of(realtime_rows, as_of)}
