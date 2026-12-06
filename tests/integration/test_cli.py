from __future__ import annotations

import pytest

from capitallens.config.settings import Settings
from capitallens.ingestion import cli
from capitallens.ingestion.pipeline import IngestionPipeline
from capitallens.ingestion.store import RawStore
from tests.integration.test_pipeline import PKG_URL, FakeClient, config  # noqa: F401


@pytest.fixture
def wired(monkeypatch, tmp_path, config):  # noqa: F811
    data = tmp_path / "data"
    client = FakeClient()

    def fake_build(settings: Settings):
        store = RawStore(settings.data_path)
        return IngestionPipeline(config, store, client), store  # type: ignore[arg-type]

    monkeypatch.setenv("CAPITALLENS_DATA_DIR", str(data))
    monkeypatch.setattr(cli, "_build", fake_build)
    monkeypatch.setattr(cli, "load_sources", lambda _path: config)
    return data, client


def test_run_verify_list_report_roundtrip(wired, capsys):
    data, _ = wired
    assert cli.main(["run"]) == 0
    assert "'new': 3" in capsys.readouterr().out
    assert cli.main(["verify"]) == 0
    assert cli.main(["list"]) == 0
    listing = capsys.readouterr().out
    assert "fed_test" in listing and "TEST_Q" in listing and "n=8" in listing
    assert cli.main(["report"]) == 0
    assert (data / "manifests" / "reports" / "source_catalog.json").exists()
    assert cli.main(["run"]) == 0
    assert "'unchanged': 3" in capsys.readouterr().out


def test_run_returns_nonzero_when_a_source_fails(wired, capsys):
    _, client = wired
    client.failing.add(PKG_URL)
    assert cli.main(["run"]) == 1
    assert "FAILED" in capsys.readouterr().err


def test_verify_fails_after_tampering(wired, capsys):
    data, _ = wired
    cli.main(["run"])
    target = next((data / "raw" / "fed_data" / "fed_test").glob("*.zip"))
    target.chmod(0o644)
    target.write_bytes(b"tampered")
    assert cli.main(["verify"]) == 1
    assert "checksum mismatch" in capsys.readouterr().err


def test_groups_and_only_options(wired, capsys):
    assert cli.main(["run", "--groups", "dfast", "--only", "doc"]) == 0
    assert "'new': 1" in capsys.readouterr().out
