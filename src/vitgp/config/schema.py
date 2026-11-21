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

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

#: Version 2 (PHASE 2) added the required `dataset`, `audit` and `cv` sections.
CONFIG_SCHEMA_VERSION = 2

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


_NAME = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
_FORMATS = Literal["JPEG", "PNG", "BMP", "WEBP", "TIFF"]


class SplitCounts(_Section):
    """Expected number of images per class in one split."""

    REAL: int = Field(ge=1)
    FAKE: int = Field(ge=1)


class ExpectedCounts(_Section):
    train: SplitCounts
    test: SplitCounts


class SplitDirs(_Section):
    """Directory names of the official partitions inside the dataset root."""

    train: str = Field(pattern=_NAME)
    test: str = Field(pattern=_NAME)


class DatasetConfig(_Section):
    """Official dataset identity, layout expectations and acquisition limits."""

    name: str = Field(pattern=_NAME)
    kaggle_ref: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    source_url: str = Field(
        pattern=r"^https://www\.kaggle\.com/datasets/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"
    )
    split_dirs: SplitDirs
    #: class directory name -> numeric label. Must be exactly {REAL: 0, FAKE: 1}.
    label_map: dict[str, int]
    expected_counts: ExpectedCounts
    expected_image_size: list[int] = Field(min_length=2, max_length=2)
    allowed_formats: list[_FORMATS] = Field(min_length=1)
    #: file names tolerated as warnings (OS metadata files), never as images.
    ignored_names: list[str]
    required_free_disk_gb: float = Field(gt=0, le=1024)
    max_uncompressed_gb: float = Field(gt=0, le=1024)
    max_archive_members: int = Field(ge=1, le=10_000_000)

    @field_validator("label_map")
    @classmethod
    def _label_map_fixed(cls, value: dict[str, int]) -> dict[str, int]:
        if value != {"REAL": 0, "FAKE": 1}:
            raise ValueError("label_map must be exactly {REAL: 0, FAKE: 1} (approved mapping)")
        return value

    @field_validator("expected_image_size")
    @classmethod
    def _positive_size(cls, value: list[int]) -> list[int]:
        if any(v < 1 for v in value):
            raise ValueError("expected_image_size values must be positive")
        return value


class AuditConfig(_Section):
    """Training-only audit parameters, fixed before results are inspected."""

    #: Perceptual hash (64-bit DCT pHash) Hamming distance at or below which two
    #: images are *candidate* near-duplicates. Pre-registered; not tuned on results.
    phash_hamming_threshold: int = Field(ge=0, le=16)
    preview_pairs: int = Field(ge=0, le=200)


class CVConfig(_Section):
    """Stratified K-fold assignment over the official training split."""

    n_splits: Literal[5]
    #: Name used for seed derivation; changing it creates a different fold artifact.
    seed_name: str = Field(pattern=_NAME)


class ProjectConfig(_Section):
    """Root configuration object."""

    schema_version: Literal[2]
    paths: PathsConfig
    seeds: SeedsConfig
    resources: ResourcesConfig
    dataset: DatasetConfig
    audit: AuditConfig
    cv: CVConfig
    logging: LoggingConfig
