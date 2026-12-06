"""Pydantic models for manifests, validation results and run logs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidationResult(_Model):
    """Outcome of validating raw bytes. Validation never changes the data."""

    passed: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    coverage: dict[str, Any] = Field(default_factory=dict)


class Retrieval(_Model):
    method: Literal["GET", "POST"]
    url: str
    final_url: str
    http_status: int
    content_type: str | None
    retrieved_at_utc: str
    request_note: str | None = None


class ManifestVersion(_Model):
    """One distinct content version of a source. Never mutated after it is written."""

    sha256: str
    raw_path: str = Field(description="Path relative to the data directory")
    size_bytes: int
    retrieval: Retrieval
    validation: ValidationResult
    extra: dict[str, Any] = Field(default_factory=dict)


class SourceManifest(_Model):
    source_id: str
    provider: str
    description: str
    versions: list[ManifestVersion] = Field(default_factory=list)

    def find(self, sha256: str) -> ManifestVersion | None:
        return next((v for v in self.versions if v.sha256 == sha256), None)

    def latest_passed(self) -> ManifestVersion | None:
        passed = [v for v in self.versions if v.validation.passed]
        return passed[-1] if passed else None


Outcome = Literal["new", "unchanged", "quarantined", "failed"]


class SourceRun(_Model):
    source_id: str
    provider: str
    outcome: Outcome
    sha256: str | None = None
    raw_path: str | None = None
    detail: str | None = None


class RunRecord(_Model):
    run_id: str
    started_at_utc: str
    finished_at_utc: str | None = None
    groups: list[str]
    results: list[SourceRun] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.outcome in ("new", "unchanged") for r in self.results)
