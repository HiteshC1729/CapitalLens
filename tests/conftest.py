from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from capitallens.config.sources import FileSource, SeriesSpec

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


def make_series(
    sid: str = "S1",
    frequency: str = "quarterly",
    start: str = "2021-09-30",
    min_obs: int = 5,
) -> SeriesSpec:
    return SeriesSpec(
        id=sid,
        title=sid,
        publisher="test",
        frequency=frequency,  # type: ignore[arg-type]
        units="u",
        seasonal_adjustment="SA",
        expected_start=date.fromisoformat(start),
        min_observations=min_obs,
    )


def make_file(**kw) -> FileSource:  # type: ignore[no-untyped-def]
    base = {
        "id": "f",
        "url": "https://www.federalreserve.gov/x.csv",
        "kind": "csv",
        "description": "d",
    }
    base.update(kw)
    return FileSource(**base)
