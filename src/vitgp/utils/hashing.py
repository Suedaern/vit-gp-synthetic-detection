"""SHA-256 hashing of files, bytes and canonical JSON, plus artifact integrity checks.

Files are hashed in fixed-size chunks so that large artifacts (embedding caches,
dataset archives) are never loaded into memory just to compute a checksum.

Canonical JSON is deliberately strict: only ``dict`` (with ``str`` keys),
``list``/``tuple``, ``str``, ``int``, ``float`` (finite), ``bool`` and ``None``
are accepted. Anything else (``Path``, NumPy scalars, sets, ...) raises
``TypeError`` so that callers convert values explicitly and hashes never depend
on an implicit ``str()`` conversion.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vitgp.errors import IntegrityError

DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the hex SHA-256 digest of a file, reading it in chunks."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _check_canonical(obj: Any, location: str = "$") -> None:
    if obj is None or isinstance(obj, (bool, str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float at {location} cannot be hashed canonically")
        return
    if isinstance(obj, (list, tuple)):
        for index, item in enumerate(obj):
            _check_canonical(item, f"{location}[{index}]")
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"dict key {key!r} at {location} is {type(key).__name__}; "
                    "canonical JSON requires str keys"
                )
            _check_canonical(value, f"{location}.{key}")
        return
    raise TypeError(
        f"value of type {type(obj).__name__} at {location} is not canonical-JSON "
        "serialisable; convert it explicitly (e.g. Path -> POSIX str, numpy scalar -> int/float)"
    )


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` to a canonical JSON string (sorted keys, no whitespace, ASCII)."""
    _check_canonical(obj)
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def sha256_json(obj: Any) -> str:
    """Return the hex SHA-256 digest of the canonical JSON form of ``obj``."""
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


@dataclass(frozen=True)
class FileDigest:
    """Content digest of a file."""

    sha256: str
    size_bytes: int


def file_digest(path: str | Path) -> FileDigest:
    """Compute the SHA-256 digest and size of a file."""
    path = Path(path)
    return FileDigest(sha256=sha256_file(path), size_bytes=path.stat().st_size)


def verify_file(path: str | Path, expected_sha256: str, expected_size: int | None = None) -> None:
    """Verify that a file exists and matches the expected digest (and size, if given).

    Raises:
        IntegrityError: if the file is missing, has the wrong size, or the wrong hash.
    """
    path = Path(path)
    if not path.is_file():
        raise IntegrityError(f"artifact missing: {path}")
    if expected_size is not None:
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise IntegrityError(
                f"artifact size mismatch for {path}: expected {expected_size} bytes, "
                f"found {actual_size}"
            )
    actual = sha256_file(path)
    if actual != expected_sha256.lower():
        raise IntegrityError(
            f"artifact hash mismatch for {path}: expected {expected_sha256}, found {actual}"
        )
