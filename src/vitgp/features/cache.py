"""Sharded, resumable, hash-verified embedding cache.

Layout (git-ignored)::

    artifacts/features/<dataset_id>/<cache_id>/train/                 complete train cache
    artifacts/features/<dataset_id>/<cache_id>/.train.work/           shards while extracting
    artifacts/features/<dataset_id>/<cache_id>/restricted/test/       complete test cache
    artifacts/features/<dataset_id>/<cache_id>/restricted/.test.work/

``cache_id`` = first 16 hex characters of the SHA-256 of the extraction identity
(dataset, checkpoint revision and file hashes, preprocessing, representation,
dtype, device, batch size, attention implementation, library versions).

Extraction processes the index (sorted by ``image_id``) in fixed shards. Each
shard is written atomically (``shard_XXXXX.npy``) and then marked complete by a
JSON marker holding its SHA-256, row range and a digest of its image ids. A
restart verifies existing markers and recomputes only missing/invalid shards.
Every batch is checked for shape and finiteness (fail-closed). When all shards
are valid they are consolidated into a memory-mappable ``embeddings.npy``
(float32, ``n x dim``) plus ``image_ids.csv`` inside a staged, manifest-verified
artifact; only then is the cache complete. Completed caches are never overwritten.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vitgp.data.index import IndexRecord
from vitgp.data.manifest import build_manifest, staged_artifact, verify_artifact, write_manifest
from vitgp.data.restricted import authorize
from vitgp.errors import DataError, IntegrityError, TestDataAccessError
from vitgp.features.model import ExtractionError
from vitgp.utils.fileio import atomic_write_bytes, atomic_write_json, atomic_write_text, ensure_dir
from vitgp.utils.hashing import sha256_bytes, sha256_file, sha256_json

CACHE_SCHEMA_VERSION = 1
EMBEDDINGS_NAME = "embeddings.npy"
IDS_NAME = "image_ids.csv"
IDENTITY_NAME = "identity.json"
_VALIDATE_CHUNK = 10_000

Embedder = Callable[[Sequence[Image.Image]], np.ndarray]
Progress = Callable[[str], None]


def cache_id(identity: dict[str, Any]) -> str:
    return sha256_json(identity)[:16]


def split_dirs(features_root: Path, dataset_id: str, cid: str, split: str) -> tuple[Path, Path]:
    """(final_dir, work_dir) for a split; test lives under ``restricted/``."""
    base = features_root / dataset_id / cid
    if split == "train":
        return base / "train", base / ".train.work"
    if split == "test":
        return base / "restricted" / "test", base / "restricted" / ".test.work"
    raise ValueError(f"unknown split {split!r}")


def ids_digest(ids: Sequence[str]) -> str:
    return sha256_bytes("\n".join(ids).encode("utf-8"))


def _shard_paths(work_dir: Path, k: int) -> tuple[Path, Path]:
    return work_dir / f"shard_{k:05d}.npy", work_dir / f"shard_{k:05d}.json"


def _valid_shard(work_dir: Path, k: int, ids: Sequence[str], dim: int) -> bool:
    array_path, marker_path = _shard_paths(work_dir, k)
    if not marker_path.is_file() or not array_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        marker.get("n") == len(ids)
        and marker.get("dim") == dim
        and marker.get("ids_digest") == ids_digest(ids)
        and marker.get("sha256") == sha256_file(array_path)
    )


def _load_rgb(path: Path, image_id: str) -> Image.Image:
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ExtractionError(f"cannot load image {image_id}: {exc}") from exc


def check_batch(array: np.ndarray, ids: Sequence[str], dim: int) -> None:
    """Fail closed on wrong shape/dtype or any non-finite value."""
    if array.shape != (len(ids), dim) or array.dtype != np.float32:
        raise ExtractionError(f"invalid embedding batch shape/dtype {array.shape} {array.dtype}")
    finite = np.isfinite(array).all(axis=1)
    if not finite.all():
        bad = [ids[i] for i in np.flatnonzero(~finite)[:5]]
        raise ExtractionError(
            f"non-finite embedding values for {int((~finite).sum())} images, e.g. {bad}"
        )


def extract_split(
    records: Sequence[IndexRecord],
    image_root: Path,
    embedder: Embedder,
    *,
    final_dir: Path,
    work_dir: Path,
    shard_size: int,
    batch_size: int,
    dim: int,
    identity: dict[str, Any],
    progress: Progress = lambda message: None,
) -> dict[str, Any]:
    """Compute (or resume) all shards for ``records``; returns shard statistics.

    Raises:
        DataError: if the final cache already exists or the work dir belongs to
            a different identity.
        ExtractionError: on unreadable images or invalid embeddings (fail-closed).
    """
    if final_dir.exists():
        raise DataError(f"embedding cache already complete: {final_dir}")
    ids = [r.image_id for r in records]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise IntegrityError("records must be sorted by unique image_id")
    ensure_dir(work_dir)
    identity_path = work_dir / IDENTITY_NAME
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise DataError(f"{work_dir} belongs to a different extraction identity")
    else:
        atomic_write_json(identity_path, identity)
    n_shards = -(-len(records) // shard_size)
    resumed = computed = 0
    for k in range(n_shards):
        rows = records[k * shard_size : (k + 1) * shard_size]
        shard_ids = [r.image_id for r in rows]
        if _valid_shard(work_dir, k, shard_ids, dim):
            resumed += 1
            continue
        parts = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            images = [_load_rgb(image_root / r.relpath, r.image_id) for r in batch]
            array = np.asarray(embedder(images))
            check_batch(array, [r.image_id for r in batch], dim)
            parts.append(array)
        shard = np.concatenate(parts, axis=0)
        buffer = io.BytesIO()
        np.save(buffer, shard, allow_pickle=False)
        array_path, marker_path = _shard_paths(work_dir, k)
        atomic_write_bytes(array_path, buffer.getvalue())
        atomic_write_json(
            marker_path,
            {
                "shard": k,
                "start": k * shard_size,
                "n": len(rows),
                "dim": dim,
                "ids_digest": ids_digest(shard_ids),
                "sha256": sha256_file(array_path),
            },
        )
        computed += 1
        progress(f"shard {k + 1}/{n_shards} written ({(k + 1) * 100 // n_shards}%)")
    return {"n_shards": n_shards, "shards_resumed": resumed, "shards_computed": computed}


def consolidate(
    records: Sequence[IndexRecord],
    *,
    final_dir: Path,
    work_dir: Path,
    shard_size: int,
    dim: int,
    kind: str,
    dataset_id: str,
    config_hash: str,
    git: dict[str, Any] | None,
    parameters: dict[str, Any],
    inputs: dict[str, str],
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge verified shards into the final memory-mappable cache artifact."""
    ids = [r.image_id for r in records]
    n_shards = -(-len(records) // shard_size)
    shard_hashes = []
    for k in range(n_shards):
        shard_ids = ids[k * shard_size : (k + 1) * shard_size]
        if not _valid_shard(work_dir, k, shard_ids, dim):
            raise IntegrityError(f"shard {k} is missing or invalid; cache is incomplete")
        shard_hashes.append(
            json.loads(_shard_paths(work_dir, k)[1].read_text(encoding="utf-8"))["sha256"]
        )
    with staged_artifact(final_dir) as staging:
        target = np.lib.format.open_memmap(
            staging / EMBEDDINGS_NAME, mode="w+", dtype=np.float32, shape=(len(ids), dim)
        )
        for k in range(n_shards):
            target[k * shard_size : k * shard_size + shard_size] = np.load(
                _shard_paths(work_dir, k)[0]
            )
        target.flush()
        stats = embedding_stats(target)
        del target
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["row", "image_id"])
        writer.writerows(enumerate(ids))
        atomic_write_text(staging / IDS_NAME, buffer.getvalue())
        summary = {
            "n": len(ids),
            "dim": dim,
            "dtype": "float32",
            "shape": [len(ids), dim],
            "ids_digest": ids_digest(ids),
            "shard_size": shard_size,
            "shard_sha256": shard_hashes,
            "stats": stats,
            **(extra_summary or {}),
        }
        write_manifest(
            staging,
            build_manifest(
                staging,
                kind=kind,
                dataset_id=dataset_id,
                config_hash=config_hash,
                git=git,
                parameters=parameters,
                inputs=inputs,
                summary=summary,
            ),
        )
    shutil.rmtree(work_dir)
    return summary


def embedding_stats(array: np.ndarray) -> dict[str, Any]:
    """Chunked statistics; raises if any value is non-finite."""
    norms = []
    lo, hi, total = np.inf, -np.inf, 0.0
    for start in range(0, len(array), _VALIDATE_CHUNK):
        chunk = np.asarray(array[start : start + _VALIDATE_CHUNK], dtype=np.float32)
        if not np.isfinite(chunk).all():
            raise IntegrityError(
                f"non-finite embedding values in rows {start}..{start + len(chunk)}"
            )
        norms.append(np.linalg.norm(chunk, axis=1))
        lo, hi = min(lo, float(chunk.min())), max(hi, float(chunk.max()))
        total += float(chunk.sum(dtype=np.float64))
    norm = np.concatenate(norms) if norms else np.zeros(0)
    return {
        "n_nonfinite": 0,
        "min_value": lo,
        "max_value": hi,
        "mean_value": total / max(1, array.size),
        "l2_norm_min": float(norm.min()) if len(norm) else None,
        "l2_norm_mean": float(norm.mean()) if len(norm) else None,
        "l2_norm_max": float(norm.max()) if len(norm) else None,
    }


def read_ids(final_dir: Path) -> list[str]:
    with (final_dir / IDS_NAME).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["row", "image_id"]:
            raise IntegrityError(f"{final_dir}: unexpected image id columns")
        rows = list(reader)
    if [int(r[0]) for r in rows] != list(range(len(rows))):
        raise IntegrityError(f"{final_dir}: image id rows are not contiguous")
    return [r[1] for r in rows]


def validate_cache(
    final_dir: Path,
    *,
    kind: str,
    dataset_id: str,
    expected_ids: Sequence[str],
    dim: int,
    restricted_access_logged: bool = False,
) -> dict[str, Any]:
    """Hashes, shape, dtype, exact id alignment with the index, finiteness.

    Restricted (test) caches may only be validated after an authorised, ledgered
    access (``restricted.authorize("test_embeddings", ...)``).
    """
    if "restricted" in final_dir.parts and not restricted_access_logged:
        raise TestDataAccessError(
            "validating a restricted cache requires a logged authorised access"
        )
    manifest = verify_artifact(final_dir, kind=kind, dataset_id=dataset_id)
    array = np.load(final_dir / EMBEDDINGS_NAME, mmap_mode="r")
    if array.dtype != np.float32 or array.shape != (len(expected_ids), dim):
        raise IntegrityError(
            f"cache shape/dtype {array.shape} {array.dtype} is not "
            f"({len(expected_ids)}, {dim}) float32"
        )
    if read_ids(final_dir) != list(expected_ids):
        raise IntegrityError("cache image ids are not aligned with the dataset index")
    stats = embedding_stats(array)
    return {
        "manifest_sha256": sha256_file(final_dir / "manifest.json"),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "stats": stats,
        "parameters": manifest.parameters,
    }


def load_train_embeddings(final_dir: Path, dataset_id: str) -> tuple[list[str], np.ndarray]:
    """Verified, memory-mapped training embeddings. Refuses restricted (test) caches."""
    if "restricted" in final_dir.parts:
        raise IntegrityError("load_train_embeddings cannot open a restricted (test) cache")
    verify_artifact(final_dir, kind="embeddings_train", dataset_id=dataset_id)
    return read_ids(final_dir), np.load(final_dir / EMBEDDINGS_NAME, mmap_mode="r")


def load_test_embeddings(
    final_dir: Path, dataset_id: str, *, purpose: str, ledger: Path, project_root: Path
) -> tuple[list[str], np.ndarray]:
    """Restricted test embeddings for an approved purpose (access is ledgered)."""
    authorize(
        "test_embeddings",
        purpose,
        ledger=ledger,
        project_root=project_root,
        detail={"dataset_id": dataset_id, "cache": final_dir.parent.parent.name},
    )
    verify_artifact(final_dir, kind="embeddings_test", dataset_id=dataset_id)
    return read_ids(final_dir), np.load(final_dir / EMBEDDINGS_NAME, mmap_mode="r")
