"""Ingestion pipeline behaviour with a fake HTTP client serving SYNTHETIC files."""

from __future__ import annotations

import csv
import io
import json
from datetime import date
from pathlib import Path

import pytest

from capitallens.config.sources import (
    FedPackage,
    FedSeries,
    FileSource,
    HostPolicy,
    HttpPolicy,
    SourcesConfig,
)
from capitallens.ingestion.http import FetchError, FetchResult
from capitallens.ingestion.pipeline import IngestionPipeline
from capitallens.ingestion.reports import write_reports
from capitallens.ingestion.store import RawStore
from tests.synthetic import DFAST_HEADER, dfast_csv, quarterly_obs, sdmx_package

FED = "https://www.federalreserve.gov/"
PKG_URL = FED + "releases/test/FRB_TEST_xml.zip"
SCEN_URL = FED + "supervisionreg/files/test_baseline.csv"
PDF_URL = FED + "supervisionreg/files/doc.pdf"
PDF_BYTES = b"%PDF-1.6\n" + b"x" * 2000 + b"\n%%EOF\n"
MEMBER = "TEST_data.xml"


def package_bytes(extra: int = 0) -> bytes:
    return sdmx_package(
        {"Q.SERIES": quarterly_obs("2021Q1", "2022Q4", lambda i: 3.0 + 0.1 * i)[: 8 + extra]}
        if extra == 0
        else {"Q.SERIES": quarterly_obs("2021Q1", "2023Q1", lambda i: 3.0 + 0.1 * i)}
    )


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.responses: dict[str, bytes] = {
            PKG_URL: package_bytes(),
            SCEN_URL: dfast_csv("Supervisory Baseline", "2026Q1", "2029Q1"),
            PDF_URL: PDF_BYTES,
        }
        self.failing: set[str] = set()

    def get(self, url: str, *, max_bytes: int | None = None) -> FetchResult:
        self.calls.append(url)
        if url in self.failing:
            raise FetchError(f"simulated outage: {url}")
        return FetchResult(url, url, 200, "application/octet-stream", self.responses[url])


@pytest.fixture
def config() -> SourcesConfig:
    series = FedSeries(
        id="TEST_Q", series_name="Q.SERIES", title="t", publisher="Fed", frequency="quarterly",
        units="u", seasonal_adjustment="SA", expected_start=date(2021, 3, 31), min_observations=5,
    )  # fmt: skip
    return SourcesConfig(
        http=HttpPolicy(),
        hosts={"www.federalreserve.gov": HostPolicy(min_interval_seconds=0)},
        fed_packages=[
            FedPackage(
                id="fed_test", url=PKG_URL, description="package",  # type: ignore[arg-type]
                data_member=MEMBER, series=[series],
            )  # fmt: skip
        ],
        dfast_files=[
            FileSource(
                id="baseline", url=SCEN_URL, kind="csv", description="baseline",  # type: ignore[arg-type]
                schema_kind="dfast_scenario", scenario_name="Supervisory Baseline",
                expected_header=DFAST_HEADER, min_rows=13,
            ),
            FileSource(
                id="doc", url=PDF_URL, kind="pdf", description="pdf",  # type: ignore[arg-type]
                max_bytes=10_000_000,
            ),
        ],
    )  # fmt: skip


def snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "runs" not in p.parts
    }


def build(config, tmp_path):
    client = FakeClient()
    store = RawStore(tmp_path / "data")
    return IngestionPipeline(config, store, client), client, store  # type: ignore[arg-type]


def test_first_run_stores_everything_and_verifies(config, tmp_path):
    pipe, _, store = build(config, tmp_path)
    rec = pipe.run()
    assert rec.ok and {r.outcome for r in rec.results} == {"new"}
    assert len(rec.results) == 3
    assert store.verify() == []
    v = store.load_manifest("fed_data", "fed_test", "").versions[0]
    assert v.validation.passed and v.validation.coverage["TEST_Q"]["observations"] == 8
    assert v.retrieval.url == PKG_URL and v.retrieval.http_status == 200 and len(v.sha256) == 64
    assert v.extra == {"series": ["Q.SERIES"]}


def test_second_run_is_idempotent(config, tmp_path):
    pipe, _, store = build(config, tmp_path)
    pipe.run()
    write_reports(store, config)
    before = snapshot(store.data_dir)
    rec2 = pipe.run()
    write_reports(store, config)
    assert {r.outcome for r in rec2.results} == {"unchanged"}
    assert snapshot(store.data_dir) == before  # no new files; manifests and catalog byte-identical


def test_upstream_change_adds_version_and_preserves_old(config, tmp_path):
    pipe, client, store = build(config, tmp_path)
    pipe.run(["fed_data"])
    old = store.load_manifest("fed_data", "fed_test", "").versions[0]
    old_bytes = (store.data_dir / old.raw_path).read_bytes()
    client.responses[PKG_URL] = package_bytes(extra=1)  # one more quarter published
    rec = pipe.run(["fed_data"])
    assert rec.results[0].outcome == "new"
    m = store.load_manifest("fed_data", "fed_test", "")
    assert (
        len(m.versions) == 2
        and m.latest_passed().validation.coverage["TEST_Q"]["observations"] == 9
    )
    assert (store.data_dir / old.raw_path).read_bytes() == old_bytes  # original untouched
    assert store.verify() == []


def test_html_error_page_is_quarantined_not_recorded(config, tmp_path):
    pipe, client, store = build(config, tmp_path)
    client.responses[PKG_URL] = b"<html>access denied</html>"
    rec = pipe.run(["fed_data"])
    assert rec.results[0].outcome == "quarantined" and not rec.ok
    assert store.load_manifest("fed_data", "fed_test", "").versions == []
    assert list((store.raw_dir / "_quarantine" / "fed_data" / "fed_test").glob("*.zip"))
    assert not (store.raw_dir / "fed_data" / "fed_test").exists()


def test_package_with_missing_series_is_quarantined(config, tmp_path):
    pipe, client, _ = build(config, tmp_path)
    client.responses[PKG_URL] = sdmx_package(
        {"OTHER": quarterly_obs("2021Q1", "2022Q4", lambda i: 1.0)}
    )
    rec = pipe.run(["fed_data"])
    assert rec.results[0].outcome == "quarantined"
    assert "not found in package" in (rec.results[0].detail or "")


def test_dfast_schema_change_is_quarantined(config, tmp_path):
    pipe, client, _ = build(config, tmp_path)
    client.responses[SCEN_URL] = client.responses[SCEN_URL].replace(
        b"Unemployment rate", b"Joblessness"
    )
    rec = pipe.run(["dfast"], only={"baseline"})
    assert rec.results[0].outcome == "quarantined" and "schema change" in (
        rec.results[0].detail or ""
    )


def test_one_failed_source_does_not_stop_the_others(config, tmp_path):
    pipe, client, _ = build(config, tmp_path)
    client.failing.add(PKG_URL)
    rec = pipe.run()
    outcomes = {r.source_id: r.outcome for r in rec.results}
    assert (
        outcomes["fed_test"] == "failed"
        and outcomes["baseline"] == "new"
        and outcomes["doc"] == "new"
    )
    client.failing.clear()
    rec2 = pipe.run()
    assert {r.source_id: r.outcome for r in rec2.results}["fed_test"] == "new"
    assert {r.outcome for r in rec2.results if r.source_id != "fed_test"} == {"unchanged"}


def test_only_filter_unknown_group_and_old_groups_gone(config, tmp_path):
    pipe, _, _ = build(config, tmp_path)
    assert [r.source_id for r in pipe.run(["dfast"], only={"doc"}).results] == ["doc"]
    for bad in ("fred", "alfred", "nope"):
        with pytest.raises(ValueError):
            pipe.run([bad])


def test_run_log_written_and_catalog_has_definitions(config, tmp_path):
    pipe, _, store = build(config, tmp_path)
    rec = pipe.run(["dfast"])
    log = json.loads((store.manifest_dir / "runs" / f"{rec.run_id}.json").read_text())
    assert log["groups"] == ["dfast"] and len(log["results"]) == 2
    cat = json.loads(write_reports(store, config).read_text())
    s = cat["federal_reserve_packages"][0]["series"][0]
    assert s["units"] == "u" and s["frequency"] == "quarterly" and s["series_name"] == "Q.SERIES"


def test_no_network_host_other_than_the_fed_is_configured(config):
    assert config.allowed_hosts == {"www.federalreserve.gov"}
    assert not any("fred" in str(p.url).lower() for p in config.fed_packages)
    assert csv  # keep import used by header checks elsewhere
    assert io
