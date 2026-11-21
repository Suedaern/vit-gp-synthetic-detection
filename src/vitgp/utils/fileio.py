"""Safe filesystem helpers: directory creation and atomic file replacement.

Atomic writes create a temporary file *in the target's directory* (hence on the
same filesystem), write and ``fsync`` it, then ``os.replace`` it onto the target.
Readers therefore see either the old or the new complete file, never a partial
one. On failure the temporary file is removed and the original is untouched.

Text is always written with ``\\n`` line endings and UTF-8, so file contents
(and their hashes) do not depend on the operating system.

Concurrency model: single writer per target. ``overwrite=False`` is a
best-effort check, not a cross-process lock.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from vitgp.errors import VitgpError

# Windows can transiently deny os.replace when another process (antivirus,
# indexer) holds the target open; retry a few times before giving up.
_REPLACE_RETRIES = 5 if sys.platform == "win32" else 1
_REPLACE_BACKOFF_S = 0.05


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it.

    Raises:
        VitgpError: if ``path`` exists but is not a directory.
    """
    path = Path(path)
    if path.exists() and not path.is_dir():
        raise VitgpError(f"cannot create directory {path}: a non-directory file exists there")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _replace(src: str, dst: Path) -> None:
    replace_with_retry(src, dst, retries=_REPLACE_RETRIES, backoff_s=_REPLACE_BACKOFF_S)


#: Directory renames after writing many files (e.g. 120,000 extracted images)
#: can be blocked on Windows for many seconds while antivirus/indexer services
#: scan the new files; allow a longer total wait (~60 s) than single-file writes.
DIR_REPLACE_RETRIES = 12 if sys.platform == "win32" else 1
DIR_REPLACE_BACKOFF_S = 0.1
_MAX_SINGLE_WAIT_S = 10.0


def replace_with_retry(
    src: str | Path,
    dst: str | Path,
    *,
    retries: int = DIR_REPLACE_RETRIES,
    backoff_s: float = DIR_REPLACE_BACKOFF_S,
) -> None:
    """``os.replace`` that retries transient ``PermissionError`` with exponential backoff.

    Works for files and directories. The destination of a directory rename must
    not exist. The last ``PermissionError`` is re-raised when retries are exhausted.
    """
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(min(backoff_s * (2**attempt), _MAX_SINGLE_WAIT_S))


def atomic_write_bytes(path: str | Path, data: bytes, *, overwrite: bool = True) -> Path:
    """Atomically write ``data`` to ``path``.

    Args:
        path: target file.
        data: bytes to write.
        overwrite: if False, refuse to replace an existing file.

    Raises:
        FileExistsError: if ``overwrite`` is False and ``path`` exists.
    """
    path = Path(path)
    if not overwrite and path.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {path}")
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
        raise
    return path


def atomic_write_text(path: str | Path, text: str, *, overwrite: bool = True) -> Path:
    """Atomically write UTF-8 text with ``\\n`` line endings."""
    return atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite)


def atomic_write_json(path: str | Path, obj: Any, *, overwrite: bool = True) -> Path:
    """Atomically write ``obj`` as indented, key-sorted JSON.

    Serialisation happens before any file is created, so unserialisable or
    non-finite values fail without leaving temporary files behind.
    """
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(path, text, overwrite=overwrite)
