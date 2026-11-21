"""Filesystem run tracker.

Layout::

    <runs_dir>/<run_id>/
        manifest.json   # RunManifest, rewritten atomically on every update
        log.jsonl       # optional JSON-lines log captured during the run
        ...             # artifacts registered via log_artifact()

Lifecycle and recovery semantics:
    * ``start()`` creates a *new* directory exclusively (never reuses one) and
      writes a RUNNING manifest with the owning process identity.
    * Leaving the ``with`` block normally -> COMPLETED; an ``Exception`` -> FAILED;
      ``KeyboardInterrupt``/``SystemExit`` -> INTERRUPTED. Exceptions are re-raised.
    * If the process is killed (power loss, ``kill -9``) the manifest stays
      RUNNING. ``reconcile_stale_runs`` later marks such runs INTERRUPTED when the
      owning process (same host, same pid and creation time) no longer exists.
      A crashed run is therefore never reported as COMPLETED.
    * Terminal manifests are immutable: any further mutation raises
      ``RunStateError``. Artifacts and metric keys cannot be silently overwritten.
    * Completed runs are never re-executed in place; a retry is a new run.
"""

from __future__ import annotations

import logging
import math
import re
import secrets
import socket
import traceback
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import psutil
from pydantic import ValidationError

from vitgp.errors import IntegrityError, RunStateError
from vitgp.tracking.manifest import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    ArtifactEntry,
    ErrorInfo,
    ExternalArtifactEntry,
    ProcessInfo,
    RunManifest,
    RunStatus,
)
from vitgp.utils.fileio import atomic_write_json, ensure_dir
from vitgp.utils.hashing import file_digest, verify_file
from vitgp.utils.log import add_json_file_handler, remove_handler
from vitgp.utils.seeding import SEED_SCHEME

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_METRIC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _current_process() -> ProcessInfo:
    proc = psutil.Process()
    return ProcessInfo(pid=proc.pid, hostname=socket.gethostname(), create_time=proc.create_time())


class RunTracker:
    """Record one run's provenance, metrics and artifacts in its own directory.

    Example::

        with RunTracker(runs_dir, name="smoke", config=cfg_dict, config_hash=h, seed=s) as run:
            run.log_metrics({"accuracy": 0.9})
    """

    def __init__(
        self,
        runs_dir: str | Path,
        *,
        name: str,
        config: Mapping[str, Any],
        config_hash: str,
        seed: int | None = None,
        git: Mapping[str, Any] | None = None,
        environment: Mapping[str, Any] | None = None,
        capture_log: bool = True,
    ) -> None:
        if not _NAME_RE.match(name):
            raise ValueError(
                f"invalid run name {name!r}: use 1-64 chars of letters, digits, '_', '.', '-'"
            )
        if not _HASH_RE.match(config_hash):
            raise ValueError("config_hash must be a 64-character lowercase hex SHA-256 digest")
        self._runs_dir = Path(runs_dir)
        self._name = name
        self._config = dict(config)
        self._config_hash = config_hash
        self._seed = seed
        self._git = dict(git) if git is not None else None
        self._environment = dict(environment) if environment is not None else None
        self._capture_log = capture_log
        self._manifest: RunManifest | None = None
        self._run_dir: Path | None = None
        self._log_handler: logging.Handler | None = None

    # ------------------------------------------------------------------ properties
    @property
    def run_id(self) -> str:
        return self._require_started().run_id

    @property
    def run_dir(self) -> Path:
        self._require_started()
        assert self._run_dir is not None
        return self._run_dir

    @property
    def status(self) -> RunStatus:
        return self._require_started().status

    @property
    def manifest(self) -> RunManifest:
        """A deep copy of the current manifest."""
        return self._require_started().model_copy(deep=True)

    # ------------------------------------------------------------------- lifecycle
    def start(self) -> Self:
        if self._manifest is not None:
            raise RunStateError("run already started")
        ensure_dir(self._runs_dir)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"{stamp}-{self._name}-{self._config_hash[:8]}-{secrets.token_hex(3)}"
        run_dir = self._runs_dir / run_id
        run_dir.mkdir(exist_ok=False)  # never reuse an existing directory
        self._run_dir = run_dir
        self._manifest = RunManifest(
            schema_version=MANIFEST_SCHEMA_VERSION,
            run_id=run_id,
            name=self._name,
            status=RunStatus.RUNNING,
            started_at=_now(),
            config=self._config,
            config_hash=self._config_hash,
            seed=self._seed,
            seed_scheme=SEED_SCHEME if self._seed is not None else None,
            git=self._git,
            environment=self._environment,
            process=_current_process(),
        )
        self._write()
        if self._capture_log:
            self._log_handler = add_json_file_handler(run_dir / "log.jsonl")
        logger.info("run started", extra={"run_id": run_id})
        return self

    def complete(self) -> None:
        self._finish(RunStatus.COMPLETED, None)

    def fail(self, exc: BaseException) -> None:
        self._finish(RunStatus.FAILED, exc)

    def interrupt(self, exc: BaseException | None = None) -> None:
        self._finish(RunStatus.INTERRUPTED, exc)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._manifest is None or self._manifest.status.is_terminal:
            self._detach_log()
            return
        if exc is None:
            self.complete()
        elif isinstance(exc, Exception):
            self.fail(exc)
        else:  # KeyboardInterrupt, SystemExit, GeneratorExit
            self.interrupt(exc)
        # returning None re-raises any exception

    # --------------------------------------------------------------------- records
    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Record finite numeric metrics. Re-logging an existing key is an error."""
        manifest = self._require_running()
        validated: dict[str, float] = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not _METRIC_RE.match(key):
                raise ValueError(f"invalid metric name {key!r}")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"metric {key!r} must be int or float, got {type(value).__name__}")
            if not math.isfinite(value):
                raise ValueError(f"metric {key!r} is not finite: {value}")
            if key in manifest.metrics or key in validated:
                raise RunStateError(f"metric {key!r} already recorded; refusing to overwrite")
            validated[key] = float(value)
        manifest.metrics.update(validated)
        self._write()

    def artifact_path(self, relpath: str) -> Path:
        """Return a path inside the run directory (parents created) for a new artifact."""
        self._require_running()
        path = self._inside_run_dir(Path(relpath))
        ensure_dir(path.parent)
        return path

    def log_artifact(self, name: str, path: str | Path) -> ArtifactEntry:
        """Register an existing file inside the run directory and record its digest."""
        manifest = self._require_running()
        if not _NAME_RE.match(name):
            raise ValueError(f"invalid artifact name {name!r}")
        if any(entry.name == name for entry in manifest.artifacts):
            raise RunStateError(f"artifact {name!r} already recorded; refusing to overwrite")
        resolved = self._inside_run_dir(Path(path))
        if not resolved.is_file():
            raise FileNotFoundError(f"artifact file does not exist: {resolved}")
        digest = file_digest(resolved)
        entry = ArtifactEntry(
            name=name,
            relpath=resolved.relative_to(self.run_dir.resolve()).as_posix(),
            sha256=digest.sha256,
            size_bytes=digest.size_bytes,
            recorded_at=_now(),
        )
        manifest.artifacts.append(entry)
        self._write()
        return entry

    def log_external_artifact(
        self, name: str, path: str | Path, project_root: str | Path
    ) -> ExternalArtifactEntry:
        """Reference a file outside the run directory by project-relative path and digest."""
        manifest = self._require_running()
        if not _NAME_RE.match(name):
            raise ValueError(f"invalid artifact name {name!r}")
        if any(entry.name == name for entry in manifest.external_artifacts):
            raise RunStateError(f"external artifact {name!r} already recorded")
        root = Path(project_root).resolve()
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"external artifact {resolved} is outside the project root")
        if not resolved.is_file():
            raise FileNotFoundError(f"external artifact does not exist: {resolved}")
        digest = file_digest(resolved)
        entry = ExternalArtifactEntry(
            name=name,
            relpath=resolved.relative_to(root).as_posix(),
            sha256=digest.sha256,
            size_bytes=digest.size_bytes,
            recorded_at=_now(),
        )
        manifest.external_artifacts.append(entry)
        self._write()
        return entry

    # ------------------------------------------------------------------- internals
    def _require_started(self) -> RunManifest:
        if self._manifest is None:
            raise RunStateError("run has not been started")
        return self._manifest

    def _require_running(self) -> RunManifest:
        manifest = self._require_started()
        if manifest.status.is_terminal:
            raise RunStateError(f"run {manifest.run_id} is {manifest.status}; it is immutable")
        return manifest

    def _inside_run_dir(self, path: Path) -> Path:
        base = self.run_dir.resolve()
        candidate = (path if path.is_absolute() else base / path).resolve()
        if not candidate.is_relative_to(base):
            raise ValueError(f"artifact path {path} is outside the run directory {base}")
        if candidate.name == MANIFEST_FILENAME and candidate.parent == base:
            raise ValueError("the manifest cannot be registered or replaced as an artifact")
        return candidate

    def _finish(self, status: RunStatus, exc: BaseException | None) -> None:
        manifest = self._require_running()
        manifest.status = status
        manifest.finished_at = _now()
        if exc is not None:
            manifest.error = ErrorInfo(
                type=type(exc).__name__,
                message=str(exc),
                traceback="".join(traceback.format_exception(exc)),
            )
        self._write()
        log = logger.info if status is RunStatus.COMPLETED else logger.error
        log("run finished", extra={"run_id": manifest.run_id, "status": str(status)})
        self._detach_log()

    def _detach_log(self) -> None:
        if self._log_handler is not None:
            remove_handler(self._log_handler)
            self._log_handler = None

    def _write(self) -> None:
        assert self._manifest is not None
        assert self._run_dir is not None
        atomic_write_json(self._run_dir / MANIFEST_FILENAME, self._manifest.model_dump(mode="json"))


# ------------------------------------------------------------------ run inspection
def load_manifest(run_dir: str | Path) -> RunManifest:
    """Load and validate a run manifest.

    Raises:
        IntegrityError: if the manifest is missing, not valid JSON, or fails the schema.
    """
    path = Path(run_dir) / MANIFEST_FILENAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise IntegrityError(f"run manifest missing: {path}") from exc
    try:
        return RunManifest.model_validate_json(text)
    except ValidationError as exc:
        raise IntegrityError(f"run manifest {path} is corrupted or invalid: {exc}") from exc


def verify_run_artifacts(run_dir: str | Path) -> RunManifest:
    """Verify every registered artifact against its recorded SHA-256 and size."""
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    for entry in manifest.artifacts:
        verify_file(run_dir / entry.relpath, entry.sha256, entry.size_bytes)
    return manifest


def list_runs(runs_dir: str | Path) -> list[RunManifest]:
    """Return manifests of all runs under ``runs_dir`` (sorted by run id).

    Raises:
        IntegrityError: if any run directory has a corrupted manifest.
    """
    return [manifest for _, manifest in _iter_runs(runs_dir)]


def _iter_runs(runs_dir: str | Path) -> list[tuple[Path, RunManifest]]:
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    return [
        (child, load_manifest(child))
        for child in sorted(runs_dir.iterdir())
        if child.is_dir() and (child / MANIFEST_FILENAME).exists()
    ]


def _process_alive(info: ProcessInfo) -> bool:
    try:
        proc = psutil.Process(info.pid)
    except psutil.NoSuchProcess:
        return False
    if info.create_time is None:
        return True  # cannot disambiguate pid reuse; assume alive (conservative)
    return abs(proc.create_time() - info.create_time) < 1e-3


def reconcile_stale_runs(
    runs_dir: str | Path,
    *,
    is_alive: Callable[[ProcessInfo], bool] = _process_alive,
) -> list[str]:
    """Mark RUNNING runs whose owning process no longer exists as INTERRUPTED.

    Runs owned by another host are left untouched (their liveness is unknowable).

    Returns:
        The run ids that were marked INTERRUPTED.
    """
    hostname = socket.gethostname()
    reconciled: list[str] = []
    for run_dir, manifest in _iter_runs(runs_dir):
        if manifest.status is not RunStatus.RUNNING:
            continue
        if manifest.process.hostname != hostname:
            logger.warning(
                "run owned by another host left RUNNING", extra={"run_id": manifest.run_id}
            )
            continue
        if is_alive(manifest.process):
            continue
        manifest.status = RunStatus.INTERRUPTED
        manifest.finished_at = _now()
        manifest.error = ErrorInfo(
            type="ProcessVanished",
            message=(
                f"owning process pid={manifest.process.pid} no longer exists; "
                "run marked INTERRUPTED by reconcile_stale_runs"
            ),
        )
        atomic_write_json(run_dir / MANIFEST_FILENAME, manifest.model_dump(mode="json"))
        reconciled.append(manifest.run_id)
    return reconciled
