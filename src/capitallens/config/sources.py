"""Typed, validated source configuration loaded from ``configs/sources.toml``."""

from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

Frequency = Literal["quarterly", "monthly", "daily"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HttpPolicy(_Strict):
    timeout_seconds: float = 45.0
    max_retries: int = Field(default=4, ge=0, le=10)
    backoff_base_seconds: float = 2.0
    backoff_max_seconds: float = 60.0
    max_bytes: int = 100 * 1024 * 1024


class HostPolicy(_Strict):
    min_interval_seconds: float = Field(default=1.0, ge=0)
    # None keeps the Python default. The Fed rejects Python's default agent.
    user_agent: str | None = None


class SeriesSpec(_Strict):
    """One time series: identity, definition and the checks its data must pass."""

    id: str
    title: str
    publisher: str
    frequency: Frequency
    units: str
    seasonal_adjustment: str
    expected_start: date
    min_observations: int = Field(gt=0)


class FedSeries(SeriesSpec):
    """A series inside a Fed package, identified by its SERIES_NAME attribute."""

    series_name: str


class FedPackage(_Strict):
    """A Federal Reserve Board SDMX data package (zip) and the series we take from it."""

    id: str
    url: HttpUrl
    description: str
    data_member: str
    max_bytes: int = 20 * 1024 * 1024
    max_member_bytes: int = 200 * 1024 * 1024
    series: list[FedSeries]


class FileSource(_Strict):
    id: str
    url: HttpUrl
    kind: Literal["csv", "pdf"]
    description: str
    schema_kind: Literal["dfast_scenario", "dfast_nine_quarter", "dfast_results", "none"] = "none"
    scenario_name: str | None = None
    expected_header: list[str] | None = None
    min_rows: int = 0
    max_bytes: int | None = None


class SourcesConfig(_Strict):
    http: HttpPolicy = HttpPolicy()
    hosts: dict[str, HostPolicy]
    fed_packages: list[FedPackage]
    dfast_files: list[FileSource]

    @model_validator(mode="after")
    def _check(self) -> SourcesConfig:
        ids = [p.id for p in self.fed_packages] + [f.id for f in self.dfast_files]
        ids += [s.id for p in self.fed_packages for s in p.series]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate source ids: {sorted(dupes)}")
        urls = [str(p.url) for p in self.fed_packages] + [str(f.url) for f in self.dfast_files]
        for url in urls:
            parsed = urlparse(url)
            if parsed.scheme != "https":
                raise ValueError(f"only https sources are allowed: {url}")
            if parsed.hostname not in self.hosts:
                raise ValueError(f"host not in [hosts] allowlist: {parsed.hostname}")
        return self

    @property
    def allowed_hosts(self) -> set[str]:
        return set(self.hosts)


def load_sources(path: Path) -> SourcesConfig:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return SourcesConfig.model_validate(raw)
