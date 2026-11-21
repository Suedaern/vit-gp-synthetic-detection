"""Versioned, hash-verified manifests for derived dataset artifacts.

An artifact is a directory. Its files are written into a *staging* sibling
directory; ``manifest.json`` (listing every file with SHA-256 and size) is
written last, then the staging directory is renamed to its final name. A final
directory therefore always contains a complete, verifiable artifact. An
interrupted run leaves only a staging directory, which is removed on the next
attempt. Existing artifacts are never overwritten.
"""

from __future__ import annotations

import contextlib
import secrets
import shutil
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vitgp.errors import DataError, IntegrityError
from vitgp.utils.fileio import atomic_write_json, ensure_dir, replace_with_retry
from vitgp.utils.hashing import file_digest, sha256_file, verify_file

ARTIFACT_MANIFEST_SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
_STAGING_MARK = ".staging-"


class FileRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relpath: str
    sha256: str
    size_bytes: int


class ArtifactManifest(BaseModel):
    """Provenance of one derived artifact directory."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    kind: str
    dataset_id: str
    created_at: str
    git: dict[str, Any] | None = None
    config_hash: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, str] = Field(default_factory=dict)
    files: list[FileRecord] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


def _staging_dirs(final_dir: Path) -> list[Path]:
    parent = final_dir.parent
    if not parent.is_dir():
        return []
    prefix = f".{final_dir.name}{_STAGING_MARK}"
    return [p for p in parent.iterdir() if p.is_dir() and p.name.startswith(prefix)]


def remove_stale_staging(final_dir: Path) -> int:
    """Delete leftover staging directories of an interrupted run; return how many."""
    stale = _staging_dirs(final_dir)
    for path in stale:
        shutil.rmtree(path)
    return len(stale)


@contextlib.contextmanager
def staged_artifact(final_dir: Path) -> Iterator[Path]:
    """Yield a staging directory that becomes ``final_dir`` only on success.

    The caller must write ``manifest.json`` (:func:`write_manifest`) into the
    staging directory before the block ends.

    Raises:
        DataError: if ``final_dir`` already exists (artifacts are never overwritten).
    """
    if final_dir.exists():
        raise DataError(f"artifact already exists and is never overwritten: {final_dir}")
    ensure_dir(final_dir.parent)
    remove_stale_staging(final_dir)
    staging = final_dir.parent / f".{final_dir.name}{_STAGING_MARK}{secrets.token_hex(4)}"
    staging.mkdir()
    try:
        yield staging
        if not (staging / MANIFEST_NAME).is_file():
            raise DataError(f"internal error: no manifest written for {final_dir.name}")
        replace_with_retry(staging, final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_manifest(
    directory: Path,
    *,
    kind: str,
    dataset_id: str,
    config_hash: str,
    git: Mapping[str, Any] | None,
    parameters: Mapping[str, Any] | None = None,
    inputs: Mapping[str, str] | None = None,
    summary: Mapping[str, Any] | None = None,
) -> ArtifactManifest:
    """Create a manifest listing every file currently under ``directory``."""
    files = []
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        if path.name == MANIFEST_NAME and path.parent == directory:
            continue
        digest = file_digest(path)
        files.append(
            FileRecord(
                relpath=path.relative_to(directory).as_posix(),
                sha256=digest.sha256,
                size_bytes=digest.size_bytes,
            )
        )
    return ArtifactManifest(
        schema_version=ARTIFACT_MANIFEST_SCHEMA_VERSION,
        kind=kind,
        dataset_id=dataset_id,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        git=dict(git) if git is not None else None,
        config_hash=config_hash,
        parameters=dict(parameters or {}),
        inputs=dict(inputs or {}),
        files=files,
        summary=dict(summary or {}),
    )


def write_manifest(directory: Path, manifest: ArtifactManifest) -> Path:
    payload = manifest.model_dump(mode="json")
    return atomic_write_json(directory / MANIFEST_NAME, payload, overwrite=False)


def load_artifact_manifest(directory: Path) -> ArtifactManifest:
    path = directory / MANIFEST_NAME
    try:
        return ArtifactManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IntegrityError(f"artifact manifest missing: {path}") from exc
    except ValidationError as exc:
        raise IntegrityError(f"artifact manifest {path} is corrupted or invalid: {exc}") from exc


def verify_artifact(
    directory: Path, *, kind: str | None = None, dataset_id: str | None = None
) -> ArtifactManifest:
    """Verify every file of an artifact against its manifest; reject unlisted files."""
    manifest = load_artifact_manifest(directory)
    if kind is not None and manifest.kind != kind:
        raise IntegrityError(
            f"{directory}: expected artifact kind {kind!r}, found {manifest.kind!r}"
        )
    if dataset_id is not None and manifest.dataset_id != dataset_id:
        raise IntegrityError(
            f"{directory}: artifact belongs to dataset {manifest.dataset_id}, expected {dataset_id}"
        )
    listed = set()
    for record in manifest.files:
        verify_file(directory / record.relpath, record.sha256, record.size_bytes)
        listed.add(record.relpath)
    present = {
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*")
        if p.is_file() and not (p.name == MANIFEST_NAME and p.parent == directory)
    }
    unlisted = sorted(present - listed)
    if unlisted:
        raise IntegrityError(f"{directory}: files not listed in the manifest: {unlisted[:5]}")
    return manifest


def manifest_sha256(directory: Path) -> str:
    """SHA-256 of an artifact's manifest file (identifies the whole artifact)."""
    return sha256_file(directory / MANIFEST_NAME)
