from __future__ import annotations

import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from capitallens.config.sources import SourcesConfig, load_sources
from capitallens.ingestion.models import ManifestVersion, Retrieval, ValidationResult
from capitallens.ingestion.store import RawStore, sha256_hex

TS = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
REPO = Path(__file__).resolve().parents[2]


def version(store: RawStore, content: bytes, stored_path: Path) -> ManifestVersion:
    return ManifestVersion(
        sha256=sha256_hex(content),
        raw_path=store.relative(stored_path),
        size_bytes=len(content),
        retrieval=Retrieval(
            method="GET",
            url="https://x",
            final_url="https://x",
            http_status=200,
            content_type="text/csv",
            retrieved_at_utc="2026-12-06T12:00:00Z",
        ),
        validation=ValidationResult(passed=True),
    )


def test_write_raw_is_read_only_and_idempotent(tmp_path):
    store = RawStore(tmp_path)
    a = store.write_raw("fred", "S", b"abc", "csv", TS)
    assert a.created and a.path.read_bytes() == b"abc"
    assert not a.path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    later = datetime(2026, 12, 7, tzinfo=UTC)
    b = store.write_raw("fred", "S", b"abc", "csv", later)
    assert not b.created and b.path == a.path
    assert len(list(a.path.parent.iterdir())) == 1


def test_write_raw_never_overwrites_different_content(tmp_path):
    store = RawStore(tmp_path)
    a = store.write_raw("fred", "S", b"one", "csv", TS)
    b = store.write_raw("fred", "S", b"two", "csv", TS)
    assert a.path != b.path and a.path.read_bytes() == b"one"


def test_manifest_roundtrip_and_verify_detects_tampering(tmp_path):
    store = RawStore(tmp_path)
    content = b"hello"
    f = store.write_raw("fred", "S", content, "csv", TS)
    m = store.load_manifest("fred", "S", "desc")
    m.versions.append(version(store, content, f.path))
    store.save_manifest(m)
    assert store.load_manifest("fred", "S", "").find(sha256_hex(content)) is not None
    assert store.verify() == []

    f.path.chmod(0o644)
    f.path.write_bytes(b"HELLO")  # tamper
    problems = store.verify()
    assert any("checksum mismatch" in p for p in problems)
    assert any("writable" in p for p in problems)

    f.path.unlink()
    assert any("missing raw file" in p for p in store.verify())


def test_verify_ignores_run_and_report_json(tmp_path):
    store = RawStore(tmp_path)
    (tmp_path / "manifests" / "runs").mkdir(parents=True)
    (tmp_path / "manifests" / "runs" / "r.json").write_text("{}")
    (tmp_path / "manifests" / "reports").mkdir()
    (tmp_path / "manifests" / "reports" / "x.json").write_text("{}")
    assert store.verify() == []


def test_quarantine_is_separate_from_raw(tmp_path):
    store = RawStore(tmp_path)
    q = store.write_raw("fred", "S", b"bad", "csv", TS, quarantine=True)
    assert "_quarantine" in q.path.parts
    assert store.load_manifest("fred", "S", "d").versions == []


# ----- config -----
def test_real_config_loads_federal_reserve_only():
    cfg = load_sources(REPO / "configs" / "sources.toml")
    assert [p.id for p in cfg.fed_packages] == ["fed_chgdel", "fed_h15"]
    assert [s.id for p in cfg.fed_packages for s in p.series] == [
        "FRB_CC_CHARGEOFF_RATE",
        "FRB_CC_DELINQUENCY_RATE",
        "FRB_PRIME_RATE",
    ]
    assert cfg.allowed_hosts == {"www.federalreserve.gov"}
    assert all(str(p.url).startswith("https://www.federalreserve.gov/") for p in cfg.fed_packages)
    assert not any("stlouisfed" in str(f.url) for f in cfg.dfast_files)


def _pkg(url: str) -> dict:
    return {
        "id": "p",
        "url": url,
        "description": "d",
        "data_member": "x.xml",
        "series": [],
    }


def _base() -> dict:
    return {
        "hosts": {"www.federalreserve.gov": {}},
        "fed_packages": [_pkg("https://www.federalreserve.gov/x.zip")],
        "dfast_files": [],
    }


def test_config_rejects_http_unlisted_host_and_unknown_keys():
    SourcesConfig.model_validate(_base())
    bad = _base() | {"fed_packages": [_pkg("http://www.federalreserve.gov/x.zip")]}
    with pytest.raises(ValidationError):
        SourcesConfig.model_validate(bad)
    bad = _base() | {"fed_packages": [_pkg("https://fred.stlouisfed.org/graph/fredgraph.csv")]}
    with pytest.raises(ValidationError):
        SourcesConfig.model_validate(bad)
    bad = _base() | {"surprise": 1}
    with pytest.raises(ValidationError):
        SourcesConfig.model_validate(bad)


def test_verify_and_listing_ignore_processed_lineage_manifest(tmp_path):
    store = RawStore(tmp_path)
    (tmp_path / "manifests" / "processed").mkdir(parents=True)
    (tmp_path / "manifests" / "processed" / "processing_manifest.json").write_text(
        '{"outputs": {}}'
    )
    assert store.verify() == []
    assert store.iter_manifest_files() == []
