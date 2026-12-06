"""Real-time history container and first-release derivation (source independent).

No permitted vintage source is wired in for the MVP (FRED/ALFRED are excluded). This
module only defines the data shape and pure functions, used by the point-in-time
infrastructure and tested with synthetic histories.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date

from capitallens.ingestion.vintages import RealtimeRow


@dataclass(frozen=True)
class RealtimeHistory:
    series_id: str
    rows: list[RealtimeRow]
    first_vintage: date
    last_vintage: date
    chunked: bool
    vintages_sampled: bool
    source_sha256: tuple[str, ...]


def parse_realtime_csv(content: bytes) -> list[RealtimeRow]:
    text = content.decode("utf-8-sig")
    rows: list[RealtimeRow] = []
    for period, value, start, end in list(csv.reader(io.StringIO(text)))[1:]:
        rows.append(
            (
                date.fromisoformat(period),
                value,
                date.fromisoformat(start),
                date.fromisoformat(end) if end else None,
            )
        )
    return rows


def initial_releases(history: RealtimeHistory) -> dict[date, tuple[str, date]]:
    """First value and first-publication date for each period.

    A first-seen date is a real publication date only for periods *after* the latest
    period that already existed in the first vintage of the source. Earlier periods are either
    present from the start (true release date unknown) or were added to the series later
    by back-extension, which is not a publication of that period. Both are left out.
    Rule verified earlier against a vintage source's own initial-release files.
    """
    horizon = max(
        (p for p, _v, start, _e in history.rows if start == history.first_vintage), default=None
    )
    first: dict[date, tuple[str, date]] = {}
    for period, value, start, _end in history.rows:
        if period not in first or start < first[period][1]:
            first[period] = (value, start)
        elif start == first[period][1] and value != first[period][0]:
            first[period] = (value, start)
    return {
        p: v
        for p, v in first.items()
        if v[1] > history.first_vintage and (horizon is None or p > horizon)
    }
