"""Tiny simulator of a vintage source real-time output, used to test chunk stitching.

Truth is a list of (period, value, first_vintage_where_this_value_is_current). Given a set
of *selected* vintage dates, a vintage source reports for each period the first selected vintage at
which each distinct value was current, with the interval closed the day before the next
reported change (open for the last one).
"""

from __future__ import annotations

from datetime import date, timedelta

Truth = dict[date, list[tuple[str, date]]]  # period -> [(value, effective_from)], ascending


def value_at(history: list[tuple[str, date]], when: date) -> str | None:
    current = None
    for value, start in history:
        if start <= when:
            current = value
    return current


def simulate(truth: Truth, selected: list[date]) -> list[tuple[date, str, date, date | None]]:
    selected = sorted(selected)
    rows: list[tuple[date, str, date, date | None]] = []
    for period, history in truth.items():
        events: list[tuple[date, str]] = []
        for v in selected:
            val = value_at(history, v)
            if val is not None and (not events or events[-1][1] != val):
                events.append((v, val))
        for i, (start, val) in enumerate(events):
            end = events[i + 1][0] - timedelta(days=1) if i + 1 < len(events) else None
            rows.append((period, val, start, end))
    return rows


def true_intervals(truth: Truth) -> list[tuple[date, str, date, date | None]]:
    """The exact history: each value valid from its effective date until the next change."""
    out = []
    for period, history in truth.items():
        for i, (val, start) in enumerate(history):
            end = history[i + 1][1] - timedelta(days=1) if i + 1 < len(history) else None
            out.append((period, val, start, end))
    return out
