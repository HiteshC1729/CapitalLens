"""Runtime settings: paths and operational options.

Values come from environment variables prefixed ``CAPITALLENS_`` (for example
``CAPITALLENS_DATA_DIR``) and from the gitignored project ``.env`` file. The only secret is
``GEMINI_API_KEY``. It is held as a ``SecretStr`` and never printed or logged.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest parent directory that contains ``pyproject.toml``."""
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Could not locate project root (pyproject.toml not found)")


def _env_file() -> Path:
    return find_project_root() / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CAPITALLENS_", extra="ignore", env_file=_env_file(), env_file_encoding="utf-8"
    )

    data_dir: Path | None = Field(default=None, description="Defaults to <project>/data")
    config_path: Path | None = Field(default=None, description="Defaults to configs/sources.toml")
    user_agent: str | None = Field(
        default=None,
        description="HTTP User-Agent override for all hosts. None uses each host's setting.",
    )
    log_level: str = "INFO"
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias="GEMINI_API_KEY", repr=False
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini model code. Default chosen from Google's model docs (Dec 2026): stable "
        "model with function calling and structured outputs, free of charge on the free tier.",
    )
    gemini_thinking_level: str | None = Field(
        default="medium",
        description="minimal | low | medium | high, or None for the model default. Google "
        "recommends medium or high for multi-step tool use on Flash-Lite.",
    )
    gemini_rpm: float = Field(default=6.0, gt=0, le=60, description="Client-side request pacing")
    gemini_tpm: int = Field(default=150_000, gt=0)
    gemini_max_requests: int = Field(
        default=120, ge=1, description="Hard cap on API requests per process (retries included)"
    )
    agent_max_iterations: int = Field(default=4, ge=1, le=8)
    agent_max_tool_calls: int = Field(default=8, ge=1, le=16)

    @property
    def project_root(self) -> Path:
        return find_project_root()

    @property
    def data_path(self) -> Path:
        return (self.data_dir or self.project_root / "data").resolve()

    @property
    def raw_dir(self) -> Path:
        return self.data_path / "raw"

    @property
    def manifest_dir(self) -> Path:
        return self.data_path / "manifests"

    @property
    def processed_dir(self) -> Path:
        return self.data_path / "processed"

    @property
    def sources_path(self) -> Path:
        return (self.config_path or self.project_root / "configs" / "sources.toml").resolve()
