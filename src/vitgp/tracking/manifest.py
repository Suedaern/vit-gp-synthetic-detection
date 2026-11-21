"""Run manifest schema (``manifest.json`` inside every run directory)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"


class RunStatus(StrEnum):
    """Run lifecycle states.

    ``RUNNING`` -> exactly one of the terminal states:
        * ``COMPLETED``   - the run body finished without an exception.
        * ``FAILED``      - the run body raised an ``Exception``.
        * ``INTERRUPTED`` - ``KeyboardInterrupt``/``SystemExit`` was raised, or the
          owning process vanished (detected later by ``reconcile_stale_runs``).
    Terminal states are final; terminal manifests are never modified.
    """

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"

    @property
    def is_terminal(self) -> bool:
        return self is not RunStatus.RUNNING


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArtifactEntry(_Model):
    """A file produced by a run, stored inside the run directory."""

    name: str
    relpath: str = Field(description="POSIX path relative to the run directory")
    sha256: str
    size_bytes: int
    recorded_at: str


class ErrorInfo(_Model):
    """Details of a failure or interruption."""

    type: str
    message: str
    traceback: str | None = None


class ExternalArtifactEntry(_Model):
    """A file produced or used by a run that lives outside the run directory
    (e.g. a dataset artifact), referenced by project-relative path and digest."""

    name: str
    relpath: str = Field(description="POSIX path relative to the project root")
    sha256: str
    size_bytes: int
    recorded_at: str


class ProcessInfo(_Model):
    """Identity of the process that owns a RUNNING run (used for stale-run detection)."""

    pid: int
    hostname: str
    create_time: float | None = None


class RunManifest(_Model):
    """Provenance record of a single run."""

    schema_version: Literal[1]
    run_id: str
    name: str
    status: RunStatus
    started_at: str
    finished_at: str | None = None
    config: dict[str, Any]
    config_hash: str
    seed: int | None = None
    seed_scheme: str | None = None
    git: dict[str, Any] | None = None
    environment: dict[str, Any] | None = None
    process: ProcessInfo
    metrics: dict[str, float] = Field(default_factory=dict)
    artifacts: list[ArtifactEntry] = Field(default_factory=list)
    external_artifacts: list[ExternalArtifactEntry] = Field(default_factory=list)
    error: ErrorInfo | None = None
