"""Configuration schema.

Design rules:
    * Every model forbids unknown fields (typos fail loudly).
    * Strict typing: YAML ``"1"`` is not accepted where an int is required.
    * No defaults: the version-controlled YAML file is the single source of truth.
    * Paths are project-relative POSIX strings. Absolute paths, drive letters,
      ``~`` and ``..`` are rejected; backslashes are normalised to ``/``. The
      configuration (and therefore its hash) is identical on Windows and Linux.
      Conversion to absolute paths happens only at runtime (``resolve_paths``)
      and absolute paths are never hashed.
    * Credentials are never part of the configuration.
"""

from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

CONFIG_SCHEMA_VERSION = 1

#: Top-level sections excluded from the configuration hash because they do not
#: influence computed results (presentation only).
HASH_EXCLUDED_SECTIONS: frozenset[str] = frozenset({"logging"})


def _validate_relative_path(value: str) -> str:
    if not value or value != value.strip():
        raise ValueError("path must be a non-empty string without surrounding whitespace")
    normalized = value.replace("\\", "/")
    windows = PureWindowsPath(value)
    if windows.drive or normalized.startswith("/") or normalized.startswith("~"):
        raise ValueError(
            f"path must be relative to the project root, got {value!r}; "
            "machine-specific absolute paths are not allowed in configuration"
        )
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        raise ValueError(f"path must not contain '..' components, got {value!r}")
    result = PurePosixPath(*parts).as_posix() if parts else "."
    if result == ".":
        raise ValueError("path must name a subdirectory of the project root, not the root itself")
    return result


ProjectRelativePath = Annotated[str, AfterValidator(_validate_relative_path)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PathsConfig(_Section):
    """Project-relative locations of data and generated artifacts."""

    data_dir: ProjectRelativePath
    artifacts_dir: ProjectRelativePath
    runs_dir: ProjectRelativePath


class SeedsConfig(_Section):
    """Master seed from which all component seeds are derived."""

    master_seed: int = Field(ge=0, le=2**32 - 1)


class ResourcesConfig(_Section):
    """Explicit resource limits. There is no "use everything" option."""

    n_jobs: int = Field(ge=1, le=64, description="joblib worker processes")
    blas_threads: int = Field(ge=1, le=64, description="BLAS/OpenMP threads per process")
    memory_guard_gb: float = Field(
        ge=0, le=1024, description="minimum available RAM (GB) before heavy stages; 0 disables"
    )
    device: Literal["cpu", "cuda"]


class LoggingConfig(_Section):
    """Logging verbosity and outputs (excluded from the configuration hash)."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    json_logs: bool


class ProjectConfig(_Section):
    """Root configuration object."""

    schema_version: Literal[1]
    paths: PathsConfig
    seeds: SeedsConfig
    resources: ResourcesConfig
    logging: LoggingConfig
