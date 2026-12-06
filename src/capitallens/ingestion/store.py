"""Immutable raw storage and manifests.

Layout (relative to the data directory)::

    raw/<provider>/<source_id>/<UTC timestamp>__<sha256[:12]>.<ext>   read-only
    raw/_quarantine/<provider>/<source_id>/...                        failed validation
    manifests/<provider>/<source_id>.json                             validated versions
    manifests/runs/<run_id>.json                                      per-run log

A manifest only changes when new content appears, so re-running the pipeline against
unchanged sources leaves every file byte-identical.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from capitallens.ingestion.models import ManifestVersion, RunRecord, SourceManifest

READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


def sha256_hex(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def utc_now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def iso(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class StoredFile:
    path: Path
    sha256: str
    created: bool


class RawStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.raw_dir = data_dir / "raw"
        self.manifest_dir = data_dir / "manifests"

    # ----- paths -----
    def manifest_path(self, provider: str, source_id: str) -> Path:
        return self.manifest_dir / provider / f"{source_id}.json"

    def relative(self, path: Path) -> str:
        return path.relative_to(self.data_dir).as_posix()

    # ----- manifests -----
    def load_manifest(self, provider: str, source_id: str, description: str) -> SourceManifest:
        path = self.manifest_path(provider, source_id)
        if path.exists():
            return SourceManifest.model_validate_json(path.read_text(encoding="utf-8"))
        return SourceManifest(source_id=source_id, provider=provider, description=description)

    def save_manifest(self, manifest: SourceManifest) -> None:
        path = self.manifest_path(manifest.provider, manifest.source_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, _dump(manifest.model_dump(mode="json")).encode("utf-8"), writable=True)

    # ----- raw files -----
    def write_raw(
        self,
        provider: str,
        source_id: str,
        content: bytes,
        ext: str,
        retrieved_at: datetime,
        *,
        quarantine: bool = False,
    ) -> StoredFile:
        digest = sha256_hex(content)
        base = self.raw_dir / ("_quarantine" if quarantine else "") / provider / source_id
        base.mkdir(parents=True, exist_ok=True)
        existing = sorted(base.glob(f"*__{digest[:12]}.{ext}"))
        if existing:
            return StoredFile(existing[0], digest, created=False)
        stamp = retrieved_at.strftime("%Y%m%dT%H%M%SZ")
        path = base / f"{stamp}__{digest[:12]}.{ext}"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite immutable raw file: {path}")
        _atomic_write(path, content, writable=False)
        return StoredFile(path, digest, created=True)

    def iter_manifest_files(self) -> list[Path]:
        """Source manifests only. ``runs``, ``reports`` and ``processed`` hold other JSON."""
        skip = {"runs", "reports", "processed"}
        return sorted(
            p
            for p in self.manifest_dir.glob("*/*.json")
            if p.parent.name not in skip and not p.name.startswith(".")
        )

    # ----- verification -----
    def verify(self) -> list[str]:
        """Recompute every stored file's SHA-256 and compare with its manifest."""
        problems: list[str] = []
        for manifest_file in self.iter_manifest_files():
            manifest = SourceManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
            for version in manifest.versions:
                path = self.data_dir / version.raw_path
                if not path.is_file():
                    problems.append(f"missing raw file: {version.raw_path}")
                    continue
                data = path.read_bytes()
                if sha256_hex(data) != version.sha256:
                    problems.append(f"checksum mismatch: {version.raw_path}")
                if len(data) != version.size_bytes:
                    problems.append(f"size mismatch: {version.raw_path}")
                if path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                    problems.append(f"raw file is writable: {version.raw_path}")
        return problems

    # ----- run logs -----
    def save_run(self, record: RunRecord) -> Path:
        path = self.manifest_dir / "runs" / f"{record.run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, _dump(record.model_dump(mode="json")).encode("utf-8"), writable=True)
        return path

    def read_version_bytes(self, version: ManifestVersion) -> bytes:
        return (self.data_dir / version.raw_path).read_bytes()


def _dump(obj: object) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _atomic_write(path: Path, content: bytes, *, writable: bool) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(content)
    if not writable:
        tmp.chmod(READ_ONLY)
    os.replace(tmp, path)
