"""Pinned checkpoint download and provenance.

Only three files are fetched, at an immutable commit:
``config.json``, ``preprocessor_config.json`` and ``model.safetensors`` (safetensors
avoids loading pickled weights). Each file's SHA-256 is compared with the
LFS/blob hash published by the Hugging Face Hub for that commit when available,
and recorded in ``checkpoint_manifest.json`` next to the files. Extraction loads
the files offline from this directory.
"""

from __future__ import annotations

import importlib.metadata as md
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vitgp.errors import IntegrityError
from vitgp.utils.fileio import atomic_write_json, ensure_dir
from vitgp.utils.hashing import file_digest, sha256_file

CHECKPOINT_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
MANIFEST_NAME = "checkpoint_manifest.json"


def checkpoint_dir(cache_dir: Path, repo_id: str, revision: str) -> Path:
    return cache_dir / repo_id.replace("/", "--") / revision


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in ("torch", "transformers", "huggingface_hub", "safetensors"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def _upstream_hashes(repo_id: str, revision: str) -> dict[str, str | None]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise IntegrityError(f"Hub resolved {repo_id}@{revision} to a different commit {info.sha}")
    hashes: dict[str, str | None] = {}
    for sibling in info.siblings or []:
        if sibling.rfilename in CHECKPOINT_FILES:
            lfs = getattr(sibling, "lfs", None)
            hashes[sibling.rfilename] = getattr(lfs, "sha256", None) if lfs else None
    return hashes


def download_checkpoint(repo_id: str, revision: str, cache_dir: Path) -> dict[str, Any]:
    """Download the pinned files (if needed), verify them and write the provenance manifest."""
    from huggingface_hub import hf_hub_download

    target = ensure_dir(checkpoint_dir(cache_dir, repo_id, revision))
    existing = target / MANIFEST_NAME
    if existing.exists():
        return verify_checkpoint(target)
    upstream = _upstream_hashes(repo_id, revision)
    for name in CHECKPOINT_FILES:
        hf_hub_download(repo_id=repo_id, filename=name, revision=revision, local_dir=target)
    files: dict[str, Any] = {}
    for name in CHECKPOINT_FILES:
        digest = file_digest(target / name)
        expected = upstream.get(name)
        if expected is not None and expected != digest.sha256:
            raise IntegrityError(
                f"{name}: SHA-256 {digest.sha256} differs from upstream {expected}"
            )
        files[name] = {
            "sha256": digest.sha256,
            "size_bytes": digest.size_bytes,
            "upstream_lfs_sha256": expected,
            "matches_upstream": expected == digest.sha256 if expected else None,
        }
    manifest = {
        "schema_version": 1,
        "repo_id": repo_id,
        "revision": revision,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
        "config": json.loads((target / "config.json").read_text(encoding="utf-8")),
        "preprocessor_config": json.loads(
            (target / "preprocessor_config.json").read_text(encoding="utf-8")
        ),
        "library_versions": _versions(),
    }
    atomic_write_json(existing, manifest, overwrite=False)
    return manifest


def verify_checkpoint(directory: Path) -> dict[str, Any]:
    """Re-hash the checkpoint files against the provenance manifest."""
    path = directory / MANIFEST_NAME
    if not path.is_file():
        raise IntegrityError(
            f"checkpoint manifest missing in {directory}; run 'vitgp features download'"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, meta in manifest["files"].items():
        file = directory / name
        if not file.is_file() or sha256_file(file) != meta["sha256"]:
            raise IntegrityError(f"checkpoint file {name} is missing or modified")
    return manifest
