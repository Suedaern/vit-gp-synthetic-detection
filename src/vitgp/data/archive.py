"""Safe zip inspection and extraction.

Every member is checked *before* anything is written:

* absolute paths, drive letters, UNC paths and ``..`` components are rejected
  (path traversal);
* symbolic links and encrypted members are rejected;
* names that are invalid or reserved on Windows (``<>:"|?*``, control
  characters, ``CON``/``NUL``/``COM1``..., trailing dots/spaces) are rejected so
  that extraction behaves identically on Windows and Linux;
* names that collide case-insensitively are rejected (they would overwrite each
  other on Windows/macOS);
* the member count, the total uncompressed size and per-member compression
  ratios are bounded (zip-bomb protection).

Extraction streams each member to disk (bounded memory) inside a staging
directory that is renamed to the destination only after every member was
written and its CRC verified by :mod:`zipfile`.
"""

from __future__ import annotations

import re
import secrets
import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from vitgp.errors import UnsafeArchiveError
from vitgp.utils.fileio import replace_with_retry
from vitgp.utils.hashing import sha256_json

_INVALID_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)
#: Deflate cannot exceed ~1032:1, so a meaningful bomb guard must be far lower.
#: Real image archives (already-compressed JPEG/PNG) compress at roughly 1:1.
_MAX_RATIO = 100.0
_RATIO_MIN_BYTES = 10 * 1024 * 1024
_COPY_CHUNK = 1 << 20


@dataclass(frozen=True)
class ArchiveMember:
    """A regular file inside an archive, with its normalised relative path."""

    name: str
    size: int
    compressed_size: int
    crc: int


@dataclass(frozen=True)
class ArchiveInspection:
    members: tuple[ArchiveMember, ...]
    n_directories: int
    total_uncompressed_bytes: int

    @property
    def members_sha256(self) -> str:
        """Digest of the (name, size, crc) listing; identifies the archive content."""
        return sha256_json([[m.name, m.size, m.crc] for m in self.members])


def normalise_member_name(raw: str) -> str:
    """Return a safe, normalised POSIX relative path or raise ``UnsafeArchiveError``."""
    name = raw.replace("\\", "/")
    if not name:
        raise UnsafeArchiveError("empty member name in archive")
    if name.startswith("/") or PureWindowsPath(raw).drive or PureWindowsPath(name).drive:
        raise UnsafeArchiveError(f"absolute path in archive: {raw!r}")
    parts = [p for p in PurePosixPath(name).parts if p not in ("", ".")]
    if not parts:
        raise UnsafeArchiveError(f"empty member name in archive: {raw!r}")
    for part in parts:
        if part == "..":
            raise UnsafeArchiveError(f"path traversal ('..') in archive member: {raw!r}")
        if _INVALID_CHARS.search(part):
            raise UnsafeArchiveError(f"member name has characters invalid on Windows: {raw!r}")
        if _RESERVED.match(part) or part.endswith((".", " ")):
            raise UnsafeArchiveError(f"member name is reserved or invalid on Windows: {raw!r}")
    return PurePosixPath(*parts).as_posix()


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(info.external_attr >> 16)


def inspect_zip(
    path: str | Path, *, max_members: int, max_uncompressed_bytes: int
) -> ArchiveInspection:
    """Check every member of a zip archive without extracting anything."""
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise UnsafeArchiveError(f"not a readable zip archive: {path} ({exc})") from exc
    with archive:
        infos = archive.infolist()
    if len(infos) > max_members:
        raise UnsafeArchiveError(f"archive has {len(infos)} members, limit is {max_members}")
    members: list[ArchiveMember] = []
    seen: dict[str, str] = {}
    n_dirs = 0
    total = 0
    for info in infos:
        if info.flag_bits & 0x1:
            raise UnsafeArchiveError(f"encrypted archive member: {info.filename!r}")
        if _is_symlink(info):
            raise UnsafeArchiveError(f"symbolic link in archive: {info.filename!r}")
        name = normalise_member_name(info.filename)
        key = name.casefold()
        if key in seen:
            raise UnsafeArchiveError(
                f"archive members collide case-insensitively: {seen[key]!r} and {name!r}"
            )
        seen[key] = name
        if info.is_dir():
            n_dirs += 1
            continue
        if info.file_size >= _RATIO_MIN_BYTES and info.compress_size > 0:
            ratio = info.file_size / info.compress_size
            if ratio > _MAX_RATIO:
                raise UnsafeArchiveError(f"suspicious compression ratio {ratio:.0f} for {name!r}")
        total += info.file_size
        if total > max_uncompressed_bytes:
            raise UnsafeArchiveError(
                f"archive expands to more than {max_uncompressed_bytes} bytes (zip-bomb guard)"
            )
        members.append(ArchiveMember(name, info.file_size, info.compress_size, info.CRC))
    # a file must not also be used as a directory prefix of another member
    names = {m.name.casefold() for m in members}
    for member in members:
        for parent in PurePosixPath(member.name).parents:
            if parent.as_posix().casefold() in names:
                raise UnsafeArchiveError(f"member {member.name!r} lies below a file entry")
    members.sort(key=lambda m: m.name)
    return ArchiveInspection(tuple(members), n_dirs, total)


def verify_zip_crc(path: str | Path) -> None:
    """Read every member and check CRC-32 (detects truncated/corrupted archives)."""
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise UnsafeArchiveError(f"archive is corrupted or incomplete: {path} ({exc})") from exc
    if bad is not None:
        raise UnsafeArchiveError(f"archive member fails CRC check: {bad!r}")


def extraction_bytes_needed(inspection: ArchiveInspection, cluster_size: int = 4096) -> int:
    """Disk space needed to extract, rounding each file up to the filesystem cluster size."""
    return sum(-(-max(m.size, 1) // cluster_size) * cluster_size for m in inspection.members)


def safe_extract_zip(path: str | Path, destination: Path, inspection: ArchiveInspection) -> None:
    """Extract the inspected members into ``destination`` (which must not exist).

    Raises:
        UnsafeArchiveError: on any mismatch between the archive and its inspection.
        FileExistsError: if ``destination`` already exists.
    """
    if destination.exists():
        raise FileExistsError(f"extraction destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.extracting-{secrets.token_hex(4)}"
    staging.mkdir()
    expected = {m.name: m for m in inspection.members}
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                name = normalise_member_name(info.filename)
                member = expected.get(name)
                if member is None or member.size != info.file_size or member.crc != info.CRC:
                    raise UnsafeArchiveError(f"archive changed since inspection: {name!r}")
                target = staging.joinpath(*PurePosixPath(name).parts)
                if not target.resolve().is_relative_to(staging.resolve()):
                    raise UnsafeArchiveError(f"member escapes extraction directory: {name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("xb") as sink:
                    shutil.copyfileobj(source, sink, _COPY_CHUNK)  # CRC checked at EOF
                if target.stat().st_size != member.size:
                    raise UnsafeArchiveError(f"size mismatch after extracting {name!r}")
        replace_with_retry(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def remove_stale_extractions(destination: Path) -> int:
    """Remove staging directories left by an interrupted extraction."""
    parent = destination.parent
    if not parent.is_dir():
        return 0
    stale = [
        p
        for p in parent.iterdir()
        if p.is_dir() and p.name.startswith(f".{destination.name}.extracting-")
    ]
    for path in stale:
        shutil.rmtree(path)
    return len(stale)
