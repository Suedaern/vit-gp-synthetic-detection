"""Safe archive inspection and extraction."""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path

import pytest

from vitgp.data.archive import (
    extraction_bytes_needed,
    inspect_zip,
    normalise_member_name,
    remove_stale_extractions,
    safe_extract_zip,
    verify_zip_crc,
)
from vitgp.errors import UnsafeArchiveError

LIMITS = {"max_members": 1000, "max_uncompressed_bytes": 10 * 1024 * 1024}


def make_zip(path: Path, members: dict[str, bytes], *, mode: int | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED  # ZipInfo defaults to STORED
            if mode is not None:
                info.external_attr = mode << 16
            archive.writestr(info, data)
    return path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("a/b.jpg", "a/b.jpg"), ("a\\b.jpg", "a/b.jpg"), ("./a//b.jpg", "a/b.jpg"), ("dir/", "dir")],
)
def test_normalise_valid(raw: str, expected: str) -> None:
    assert normalise_member_name(raw) == expected


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ("../evil.txt", "traversal"),
        ("a/../../evil.txt", "traversal"),
        ("..\\evil.txt", "traversal"),
        ("/etc/passwd", "absolute"),
        ("\\\\server\\share\\x", "absolute"),
        ("C:/Windows/x.dll", "absolute"),
        ("C:evil.txt", "absolute"),
        ("a/b<c>.jpg", "invalid on Windows"),
        ("a/b?.jpg", "invalid on Windows"),
        ("a/CON.jpg", "reserved"),
        ("a/nul", "reserved"),
        ("a/trailing.", "reserved"),
        ("", "empty"),
        ("./", "empty"),
    ],
)
def test_normalise_rejects(raw: str, fragment: str) -> None:
    with pytest.raises(UnsafeArchiveError, match=fragment):
        normalise_member_name(raw)


def test_inspect_and_extract(tmp_path: Path) -> None:
    archive = make_zip(
        tmp_path / "ok.zip", {"top/train/REAL/1.jpg": b"abc", "top/test/FAKE/2.jpg": b"de"}
    )
    inspection = inspect_zip(archive, **LIMITS)
    assert [m.name for m in inspection.members] == ["top/test/FAKE/2.jpg", "top/train/REAL/1.jpg"]
    assert inspection.total_uncompressed_bytes == 5
    assert len(inspection.members_sha256) == 64
    assert extraction_bytes_needed(inspection) == 2 * 4096
    dest = tmp_path / "out"
    safe_extract_zip(archive, dest, inspection)
    assert (dest / "top/train/REAL/1.jpg").read_bytes() == b"abc"
    assert not list(tmp_path.glob(".out.extracting-*"))


def test_traversal_member_rejected_before_writing(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "evil.zip", {"ok.txt": b"x", "../escape.txt": b"y"})
    with pytest.raises(UnsafeArchiveError, match="traversal"):
        inspect_zip(archive, **LIMITS)
    assert not (tmp_path.parent / "escape.txt").exists()


def test_symlink_rejected(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "link.zip", {"link": b"/etc/passwd"}, mode=stat.S_IFLNK | 0o777)
    with pytest.raises(UnsafeArchiveError, match="symbolic link"):
        inspect_zip(archive, **LIMITS)


def test_encrypted_member_rejected(tmp_path: Path) -> None:
    path = make_zip(tmp_path / "enc.zip", {"a.txt": b"x"})
    data = bytearray(path.read_bytes())
    # set the "encrypted" flag bit in the local header and the central directory
    for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        pos = data.find(signature)
        data[pos + offset] |= 0x1
    path.write_bytes(bytes(data))
    with pytest.raises(UnsafeArchiveError, match="encrypted"):
        inspect_zip(path, **LIMITS)


def test_case_collision_rejected(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "case.zip", {"train/REAL/a.jpg": b"1", "train/real/A.JPG": b"2"})
    with pytest.raises(UnsafeArchiveError, match="case-insensitively"):
        inspect_zip(archive, **LIMITS)


def test_file_used_as_directory_rejected(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "clash.zip", {"a": b"1", "a/b.jpg": b"2"})
    with pytest.raises(UnsafeArchiveError, match="below a file"):
        inspect_zip(archive, **LIMITS)


def test_member_count_limit(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "many.zip", {f"{i}.txt": b"x" for i in range(5)})
    with pytest.raises(UnsafeArchiveError, match="members"):
        inspect_zip(archive, max_members=4, max_uncompressed_bytes=10**6)


def test_uncompressed_size_limit(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "bomb.zip", {"big.bin": b"\0" * 100_000})
    with pytest.raises(UnsafeArchiveError, match="zip-bomb"):
        inspect_zip(archive, max_members=10, max_uncompressed_bytes=50_000)


def test_compression_ratio_guard(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "ratio.zip", {"zeros.bin": b"\0" * (20 * 1024 * 1024)})
    with pytest.raises(UnsafeArchiveError, match="compression ratio"):
        inspect_zip(archive, max_members=10, max_uncompressed_bytes=10**9)


def test_not_a_zip(tmp_path: Path) -> None:
    path = tmp_path / "x.zip"
    path.write_bytes(b"not a zip")
    with pytest.raises(UnsafeArchiveError, match="not a readable zip"):
        inspect_zip(path, **LIMITS)


def test_crc_corruption_detected(tmp_path: Path) -> None:
    path = make_zip(tmp_path / "c.zip", {"a.txt": b"hello world " * 100})
    data = bytearray(path.read_bytes())
    start = data.find(b"PK\x03\x04") + 30 + len("a.txt")
    data[start + 5] ^= 0xFF  # flip a byte of compressed data
    path.write_bytes(bytes(data))
    with pytest.raises(UnsafeArchiveError):
        verify_zip_crc(path)


def test_truncated_archive_detected(tmp_path: Path) -> None:
    path = make_zip(tmp_path / "t.zip", {"a.txt": b"x" * 5000})
    path.write_bytes(path.read_bytes()[:-30])
    with pytest.raises(UnsafeArchiveError):
        verify_zip_crc(path)


def test_extract_refuses_existing_destination(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "ok.zip", {"a.txt": b"x"})
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        safe_extract_zip(archive, dest, inspect_zip(archive, **LIMITS))


def test_archive_changed_after_inspection(tmp_path: Path) -> None:
    first = make_zip(tmp_path / "a.zip", {"a.txt": b"x"})
    inspection = inspect_zip(first, **LIMITS)
    make_zip(first, {"a.txt": b"different"})
    with pytest.raises(UnsafeArchiveError, match="changed since inspection"):
        safe_extract_zip(first, tmp_path / "out", inspection)
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".out.extracting-*"))


def test_interrupted_extraction_cleanup(tmp_path: Path) -> None:
    (tmp_path / ".out.extracting-dead").mkdir()
    (tmp_path / ".out.extracting-dead" / "partial.jpg").write_bytes(b"x")
    assert remove_stale_extractions(tmp_path / "out") == 1
    assert remove_stale_extractions(tmp_path / "missing" / "out") == 0
