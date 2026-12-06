"""Derived metadata kept next to the manifests: the source catalog.

The catalog records each series' definition, units and frequency exactly as configured. It
contains no timestamps, so rerunning it on an unchanged configuration writes an identical
file.
"""

from __future__ import annotations

import json
from pathlib import Path

from capitallens.config.sources import SourcesConfig
from capitallens.ingestion.store import RawStore

REPORT_DIR = "reports"


def source_catalog(config: SourcesConfig) -> dict:
    return {
        "note": "Source-specific definitions as recorded in configs/sources.toml. Not transformed.",
        "federal_reserve_packages": [
            {
                "id": p.id,
                "url": str(p.url),
                "description": p.description,
                "series": [s.model_dump(mode="json") for s in p.series],
            }
            for p in config.fed_packages
        ],
        "federal_reserve_files": [
            {
                "id": f.id,
                "url": str(f.url),
                "kind": f.kind,
                "description": f.description,
                "scenario_name": f.scenario_name,
            }
            for f in config.dfast_files
        ],
    }


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def write_reports(store: RawStore, config: SourcesConfig) -> Path:
    path = store.manifest_dir / REPORT_DIR / "source_catalog.json"
    _write_json(path, source_catalog(config))
    return path
