"""Ingestion orchestration: fetch, validate, store, record.

Sources: Federal Reserve Board data packages (charge-offs, delinquency, prime rate) and the
Federal Reserve stress-test files. FRED and ALFRED are deliberately not used (see
docs/DATA_SOURCES.md).

Idempotency: content is identified by SHA-256. If a download matches a stored version, no
raw file is written and no manifest changes. Content that fails validation is quarantined
and never enters a manifest.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from capitallens.config.sources import FedPackage, FileSource, SourcesConfig
from capitallens.ingestion import validators
from capitallens.ingestion.http import FetchError, FetchResult, HttpClient
from capitallens.ingestion.models import (
    ManifestVersion,
    Retrieval,
    RunRecord,
    SourceRun,
    ValidationResult,
)
from capitallens.ingestion.store import RawStore, iso, sha256_hex, utc_now

log = logging.getLogger(__name__)

GROUPS = ("fed_data", "dfast")


@dataclass
class Fetched:
    result: FetchResult
    content: bytes
    method: str
    note: str | None = None
    extra: dict | None = None


class IngestionPipeline:
    def __init__(self, config: SourcesConfig, store: RawStore, client: HttpClient) -> None:
        self.config = config
        self.store = store
        self.client = client

    # ----- public -----
    def run(self, groups: list[str] | None = None, only: set[str] | None = None) -> RunRecord:
        groups = groups or list(GROUPS)
        unknown = set(groups) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown groups: {sorted(unknown)}")
        started = utc_now()
        record = RunRecord(
            run_id=f"{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}",
            started_at_utc=iso(started),
            groups=groups,
        )
        for task in self._tasks(groups, only):
            record.results.append(task())
        record.finished_at_utc = iso(utc_now())
        self.store.save_run(record)
        return record

    def _tasks(self, groups: list[str], only: set[str] | None) -> list[Callable[[], SourceRun]]:
        tasks: list[Callable[[], SourceRun]] = []

        def wanted(source_id: str) -> bool:
            return only is None or source_id in only

        if "fed_data" in groups:
            for p in self.config.fed_packages:
                if wanted(p.id):
                    tasks.append(lambda p=p: self._run_package(p))
        if "dfast" in groups:
            for f in self.config.dfast_files:
                if wanted(f.id):
                    tasks.append(lambda f=f: self._run_file(f))
        return tasks

    # ----- sources -----
    def _run_package(self, p: FedPackage) -> SourceRun:
        def fetch() -> Fetched:
            r = self.client.get(str(p.url), max_bytes=p.max_bytes)
            return Fetched(r, r.body, "GET", extra={"series": [s.series_name for s in p.series]})

        return self._ingest(
            "fed_data", p.id, p.description, "zip", fetch,
            lambda c: validators.validate_fed_package(c, p),
        )  # fmt: skip

    def _run_file(self, f: FileSource) -> SourceRun:
        url = str(f.url)

        def fetch() -> Fetched:
            r = self.client.get(url, max_bytes=f.max_bytes)
            return Fetched(r, r.body, "GET")

        return self._ingest(
            "fed_dfast", f.id, f.description, f.kind, fetch,
            lambda c: validators.validate_file_source(c, f),
        )  # fmt: skip

    # ----- core -----
    def _ingest(
        self,
        provider: str,
        source_id: str,
        description: str,
        ext: str,
        fetch: Callable[[], Fetched],
        validate: Callable[[bytes], ValidationResult],
    ) -> SourceRun:
        label = f"{provider}/{source_id}"
        retrieved_at = utc_now()
        try:
            fetched = fetch()
        except (FetchError, OSError) as exc:
            log.error("%s: download failed: %s", label, exc)
            return SourceRun(
                source_id=source_id, provider=provider, outcome="failed", detail=str(exc)
            )

        validation = validate(fetched.content)
        if not validation.passed:
            stored = self.store.write_raw(
                provider, source_id, fetched.content, ext, retrieved_at, quarantine=True
            )
            log.error(
                "%s: validation FAILED, quarantined %s: %s",
                label, stored.path.name, validation.errors,
            )  # fmt: skip
            return SourceRun(
                source_id=source_id,
                provider=provider,
                outcome="quarantined",
                sha256=stored.sha256,
                raw_path=self.store.relative(stored.path),
                detail="; ".join(validation.errors)[:500],
            )

        manifest = self.store.load_manifest(provider, source_id, description)
        digest = sha256_hex(fetched.content)
        existing = manifest.find(digest)
        if existing is not None:
            log.info("%s: unchanged (%s)", label, digest[:12])
            return SourceRun(
                source_id=source_id,
                provider=provider,
                outcome="unchanged",
                sha256=digest,
                raw_path=existing.raw_path,
            )

        stored = self.store.write_raw(provider, source_id, fetched.content, ext, retrieved_at)
        r = fetched.result
        manifest.versions.append(
            ManifestVersion(
                sha256=stored.sha256,
                raw_path=self.store.relative(stored.path),
                size_bytes=len(fetched.content),
                retrieval=Retrieval(
                    method=fetched.method,  # type: ignore[arg-type]
                    url=r.url,
                    final_url=r.final_url,
                    http_status=r.status,
                    content_type=r.content_type,
                    retrieved_at_utc=iso(retrieved_at),
                    request_note=fetched.note,
                ),
                validation=validation,
                extra=fetched.extra or {},
            )
        )
        self.store.save_manifest(manifest)
        log.info("%s: NEW version %s (%d bytes)", label, digest[:12], len(fetched.content))
        return SourceRun(
            source_id=source_id,
            provider=provider,
            outcome="new",
            sha256=digest,
            raw_path=self.store.relative(stored.path),
        )
