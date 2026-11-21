"""Dataset acquisition: Kaggle API or manual archive import.

Guarantees:
    * Acquisition is always an explicit operation (``vitgp data acquire``).
    * The original archive is preserved byte-for-byte (``data/archives/<sha256>.zip``);
      a manually supplied archive is copied, never moved or modified.
    * The archive SHA-256, source, acquisition date and any available Kaggle
      metadata are recorded in ``data/<name>_acquisition.json``.
    * An existing verified copy is never overwritten and never re-downloaded.
    * Credentials are never read, printed, logged or persisted. Only their
      *presence* is checked; the Kaggle CLI reads them itself. Tool output is
      redacted before it is shown.
    * Free disk space is checked before downloading and before extracting.
    * Interrupted operations leave only staging files, which are cleaned up and
      redone on the next attempt; an incomplete download is detected by a CRC
      check and downloaded again.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from vitgp.config.schema import DatasetConfig
from vitgp.data.archive import (
    ArchiveInspection,
    extraction_bytes_needed,
    inspect_zip,
    normalise_member_name,
    remove_stale_extractions,
    safe_extract_zip,
    verify_zip_crc,
)
from vitgp.data.layout import DataPaths
from vitgp.errors import AcquisitionError, IntegrityError
from vitgp.utils.fileio import atomic_write_json, ensure_dir, replace_with_retry
from vitgp.utils.hashing import sha256_file

ACQUISITION_SCHEMA_VERSION = 1
CREDENTIAL_ENV_VARS = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
_GIB = 1024**3
_MARGIN_BYTES = 256 * 1024**2
_KAGGLE_METADATA_FIELDS = (
    "id",
    "id_no",
    "datasetId",
    "title",
    "subtitle",
    "licenses",
    "currentVersionNumber",
    "versionNumber",
    "lastUpdated",
)

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess]


class ArchiveInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relpath: str
    original_filename: str
    sha256: str
    size_bytes: int


class ExtractionInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_relpath: str
    n_files: int
    total_uncompressed_bytes: int
    members_sha256: str


class AcquisitionRecord(BaseModel):
    """Contents of ``data/<name>_acquisition.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    dataset_name: str
    dataset_id: str
    source: Literal["kaggle_api", "manual_archive"]
    kaggle_ref: str
    source_url: str
    acquired_at: str
    version_info: str
    kaggle_metadata: dict[str, Any] | None = None
    archive: ArchiveInfo
    extraction: ExtractionInfo


# --------------------------------------------------------------------- credentials
def kaggle_config_dir() -> Path:
    configured = os.environ.get("KAGGLE_CONFIG_DIR")
    return Path(configured) if configured else Path.home() / ".kaggle"


def credentials_status() -> dict[str, Any]:
    """Report whether Kaggle credentials are *present* (never reads their values)."""
    env = {name: bool(os.environ.get(name)) for name in CREDENTIAL_ENV_VARS}
    directory = kaggle_config_dir()
    files = {
        "kaggle.json": (directory / "kaggle.json").is_file(),
        "access_token": (directory / "access_token").is_file(),
    }
    available = (
        (env["KAGGLE_USERNAME"] and env["KAGGLE_KEY"])
        or env["KAGGLE_API_TOKEN"]
        or files["kaggle.json"]
        or files["access_token"]
    )
    return {"available": bool(available), "env": env, "files": files}


_SECRET_PATTERNS = (
    re.compile(r"\b[0-9a-f]{32}\b", re.IGNORECASE),  # legacy Kaggle API keys
    re.compile(r"\bKGAT_[A-Za-z0-9_\-]+"),  # Kaggle access tokens
    re.compile(r'("key"\s*:\s*")[^"]*(")'),
)


def redact(text: str) -> str:
    """Remove credential values and key-like tokens from tool output."""
    for name in CREDENTIAL_ENV_VARS:
        value = os.environ.get(name)
        if value and len(value) >= 4:
            text = text.replace(value, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(
            lambda m: f"{m.group(1)}[REDACTED]{m.group(2)}" if m.lastindex else "[REDACTED]", text
        )
    return text


def missing_credentials_message(dataset: DatasetConfig) -> str:
    return (
        "Kaggle credentials not found, so the dataset cannot be downloaded automatically.\n"
        "Option A (Kaggle API):\n"
        "  1. Sign in at kaggle.com > Settings > API > 'Create New Token'.\n"
        f"  2. Save the downloaded kaggle.json to {kaggle_config_dir()} (keep it private;\n"
        "     never copy it into this repository).\n"
        "  3. pip install kaggle   (inside the project virtual environment)\n"
        "  4. vitgp data acquire --kaggle\n"
        "Option B (manual download):\n"
        f"  1. Open {dataset.source_url} and click 'Download'.\n"
        "  2. vitgp data acquire --archive PATH/TO/archive.zip\n"
        "No other dataset will be substituted."
    )


# ---------------------------------------------------------------------- disk space
def check_disk_space(directory: Path, needed_bytes: int, *, minimum_gb: float) -> int:
    ensure_dir(directory)
    free = shutil.disk_usage(directory).free
    required = max(needed_bytes + _MARGIN_BYTES, int(minimum_gb * _GIB))
    if free < required:
        raise AcquisitionError(
            f"insufficient disk space in {directory}: {free / _GIB:.2f} GiB free, "
            f"{required / _GIB:.2f} GiB required"
        )
    return free


# ------------------------------------------------------------------ records/verify
def load_acquisition(paths: DataPaths) -> AcquisitionRecord | None:
    path = paths.acquisition_manifest
    if not path.exists():
        return None
    try:
        return AcquisitionRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise IntegrityError(f"acquisition manifest {path} is corrupted or invalid: {exc}") from exc


def require_acquisition(paths: DataPaths) -> AcquisitionRecord:
    record = load_acquisition(paths)
    if record is None:
        raise AcquisitionError(
            "dataset not acquired yet; run 'vitgp data acquire --kaggle' or "
            "'vitgp data acquire --archive PATH' first"
        )
    return record


def verify_acquisition(
    paths: DataPaths, record: AcquisitionRecord, *, deep: bool = False
) -> dict[str, Any]:
    """Verify the preserved archive and the extracted files.

    Always: archive SHA-256 and size; every archive member exists in the
    extraction with the recorded size; no unexpected extra files.
    ``deep=True`` additionally compares the CRC-32 of every extracted file.
    """
    import zlib

    archive_path = paths.project_root / record.archive.relpath
    if not archive_path.is_file():
        raise IntegrityError(f"preserved archive missing: {record.archive.relpath}")
    if archive_path.stat().st_size != record.archive.size_bytes:
        raise IntegrityError("preserved archive size differs from the acquisition manifest")
    if sha256_file(archive_path) != record.archive.sha256:
        raise IntegrityError("preserved archive SHA-256 differs from the acquisition manifest")
    root = paths.project_root / record.extraction.root_relpath
    if not root.is_dir():
        raise IntegrityError(f"extracted dataset missing: {record.extraction.root_relpath}")
    with zipfile.ZipFile(archive_path) as archive:
        members = {
            normalise_member_name(i.filename): i for i in archive.infolist() if not i.is_dir()
        }
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    missing = sorted(set(members) - present)
    extra = sorted(present - set(members))
    if missing:
        raise IntegrityError(f"{len(missing)} extracted files missing, e.g. {missing[:3]}")
    for name, info in members.items():
        target = root / name
        if target.stat().st_size != info.file_size:
            raise IntegrityError(f"extracted file size differs from archive: {name}")
        if deep:
            crc = 0
            with target.open("rb") as handle:
                while chunk := handle.read(1 << 20):
                    crc = zlib.crc32(chunk, crc)
            if crc != info.CRC:
                raise IntegrityError(f"extracted file content differs from archive (CRC): {name}")
    if extra:
        raise IntegrityError(
            f"{len(extra)} files in the extraction are not in the archive, e.g. {extra[:3]}"
        )
    return {"archive_sha256": record.archive.sha256, "n_files": len(members), "deep": deep}


# --------------------------------------------------------------------- import
def _copy_verified(source: Path, target: Path, expected_sha256: str) -> None:
    ensure_dir(target.parent)
    for stale in target.parent.glob(f".{target.name}.*.tmp"):
        stale.unlink()
    tmp = target.parent / f".{target.name}.{secrets.token_hex(4)}.tmp"
    try:
        shutil.copyfile(source, tmp)
        if sha256_file(tmp) != expected_sha256:
            raise AcquisitionError(f"archive copy does not match the source hash: {source}")
        replace_with_retry(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def import_archive(
    dataset: DatasetConfig,
    paths: DataPaths,
    archive_path: str | Path,
    *,
    source: Literal["kaggle_api", "manual_archive"] = "manual_archive",
    kaggle_metadata: dict[str, Any] | None = None,
) -> tuple[AcquisitionRecord, bool]:
    """Preserve, verify and safely extract an archive.

    Returns:
        ``(record, created)``; ``created`` is False if this exact archive was
        already acquired (nothing is copied or extracted again).

    Raises:
        AcquisitionError: on conflicts with an existing copy or missing disk space.
        UnsafeArchiveError: if the archive is corrupt or unsafe.
    """
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise AcquisitionError(f"archive not found: {archive_path}")
    archive_sha = sha256_file(archive_path)
    existing = load_acquisition(paths)
    if existing is not None:
        if existing.archive.sha256 != archive_sha:
            raise AcquisitionError(
                "a different dataset copy is already acquired "
                f"(archive {existing.archive.sha256[:16]}); refusing to overwrite it. "
                "Review and remove the existing data manually if a replacement is intended."
            )
        verify_acquisition(paths, existing)
        return existing, False
    if paths.raw_root.exists():
        raise AcquisitionError(
            f"{paths.rel(paths.raw_root)} exists but has no acquisition manifest; "
            "refusing to overwrite unknown data. Inspect and remove it manually."
        )
    inspection: ArchiveInspection = inspect_zip(
        archive_path,
        max_members=dataset.max_archive_members,
        max_uncompressed_bytes=int(dataset.max_uncompressed_gb * _GIB),
    )
    size = archive_path.stat().st_size
    stored = paths.archives_dir / f"{archive_sha}.zip"
    copy_needed = not (stored.is_file() and sha256_file(stored) == archive_sha)
    check_disk_space(
        paths.data_dir,
        (size if copy_needed else 0) + extraction_bytes_needed(inspection),
        minimum_gb=dataset.required_free_disk_gb,
    )
    if copy_needed:
        _copy_verified(archive_path, stored, archive_sha)
    verify_zip_crc(stored)
    remove_stale_extractions(paths.raw_root)
    safe_extract_zip(stored, paths.raw_root, inspection)
    if kaggle_metadata:
        version = str(
            kaggle_metadata.get("currentVersionNumber")
            or kaggle_metadata.get("versionNumber")
            or "not provided by Kaggle metadata"
        )
    else:
        version = "unavailable (manual archive import; identity = archive SHA-256)"
    record = AcquisitionRecord(
        schema_version=ACQUISITION_SCHEMA_VERSION,
        dataset_name=dataset.name,
        dataset_id=archive_sha[:16],
        source=source,
        kaggle_ref=dataset.kaggle_ref,
        source_url=dataset.source_url,
        acquired_at=datetime.now(UTC).isoformat(timespec="seconds"),
        version_info=version,
        kaggle_metadata=kaggle_metadata,
        archive=ArchiveInfo(
            relpath=paths.rel(stored),
            original_filename=archive_path.name,
            sha256=archive_sha,
            size_bytes=size,
        ),
        extraction=ExtractionInfo(
            root_relpath=paths.rel(paths.raw_root),
            n_files=len(inspection.members),
            total_uncompressed_bytes=inspection.total_uncompressed_bytes,
            members_sha256=inspection.members_sha256,
        ),
    )
    atomic_write_json(paths.acquisition_manifest, record.model_dump(mode="json"), overwrite=False)
    return record, True


# --------------------------------------------------------------------- Kaggle API
def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=3600, check=False)


def _kaggle_metadata(
    executable: str, ref: str, directory: Path, runner: Runner
) -> dict[str, Any] | None:
    result = runner([executable, "datasets", "metadata", ref, "-p", str(directory)])
    meta_file = directory / "dataset-metadata.json"
    if result.returncode != 0 or not meta_file.is_file():
        return None
    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    finally:
        meta_file.unlink(missing_ok=True)
    data = raw.get("info", raw) if isinstance(raw, dict) else {}
    return {k: data[k] for k in _KAGGLE_METADATA_FIELDS if k in data}


def acquire_from_kaggle(
    dataset: DatasetConfig,
    paths: DataPaths,
    *,
    runner: Runner = _default_runner,
    which: Callable[[str], str | None] = shutil.which,
) -> tuple[AcquisitionRecord, bool]:
    """Download the official dataset with the Kaggle CLI and import it.

    Raises:
        AcquisitionError: with actionable instructions when credentials or the
            Kaggle CLI are missing, disk space is insufficient, or the download fails.
    """
    existing = load_acquisition(paths)
    if existing is not None:
        verify_acquisition(paths, existing)
        return existing, False
    if not credentials_status()["available"]:
        raise AcquisitionError(missing_credentials_message(dataset))
    executable = which("kaggle")
    if executable is None:
        raise AcquisitionError(
            "Kaggle credentials are present but the 'kaggle' command is not installed.\n"
            "Install it inside the project environment:  python -m pip install kaggle\n"
            f"or download manually from {dataset.source_url} and run "
            "'vitgp data acquire --archive PATH'."
        )
    check_disk_space(paths.data_dir, 0, minimum_gb=dataset.required_free_disk_gb)
    staging = ensure_dir(paths.downloads_dir)
    slug = dataset.kaggle_ref.split("/", 1)[1]
    target = staging / f"{slug}.zip"

    def download(force: bool) -> None:
        cmd = [executable, "datasets", "download", "-d", dataset.kaggle_ref, "-p", str(staging)]
        if force:
            cmd.append("--force")
        result = runner(cmd)
        if result.returncode != 0:
            detail = redact((result.stderr or result.stdout or "").strip())[-2000:]
            raise AcquisitionError(f"Kaggle download failed (exit {result.returncode}):\n{detail}")

    download(force=False)
    if not target.is_file():
        raise AcquisitionError(f"Kaggle CLI finished but {target.name} was not found")
    try:
        verify_zip_crc(target)
    except Exception:  # noqa: BLE001 - any corruption means: discard and download again
        target.unlink(missing_ok=True)
        download(force=True)
        verify_zip_crc(target)
    metadata = _kaggle_metadata(executable, dataset.kaggle_ref, staging, runner)
    record, created = import_archive(
        dataset, paths, target, source="kaggle_api", kaggle_metadata=metadata
    )
    target.unlink(missing_ok=True)  # the verified copy lives in data/archives/
    return record, created
