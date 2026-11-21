"""SHA-256 helpers and artifact integrity validation."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from vitgp.errors import IntegrityError
from vitgp.utils import hashing
from vitgp.utils.hashing import (
    canonical_json,
    file_digest,
    sha256_bytes,
    sha256_file,
    sha256_json,
    verify_file,
)

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_known_vectors() -> None:
    assert sha256_bytes(b"") == EMPTY_SHA256
    assert sha256_bytes(b"abc") == ABC_SHA256


def test_file_hash_matches_hashlib(tmp_path: Path) -> None:
    data = np.random.default_rng(0).bytes(3 * 1024 * 1024 + 17)
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("chunk", [1, 7, 4096, 1 << 22])
def test_chunk_size_does_not_change_hash(tmp_path: Path, chunk: int) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc" * 1000)
    assert sha256_file(path, chunk_size=chunk) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_streaming_reads_in_chunks(tmp_path: Path, monkeypatch) -> None:
    """The file must never be read in one piece larger than the chunk size."""
    path = tmp_path / "big.bin"
    path.write_bytes(b"x" * 10_000)
    sizes: list[int] = []
    real_open = Path.open

    def spy_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        real_read = handle.read

        def read(n=-1):
            sizes.append(n)
            return real_read(n)

        handle.read = read
        return handle

    monkeypatch.setattr(Path, "open", spy_open)
    sha256_file(path, chunk_size=1024)
    assert sizes
    assert all(0 < n <= 1024 for n in sizes)


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.write_bytes(b"")
    assert sha256_file(path) == EMPTY_SHA256


def test_invalid_chunk_size(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"a")
    with pytest.raises(ValueError, match="chunk_size"):
        sha256_file(tmp_path / "f", chunk_size=0)


def test_changed_contents_change_hash(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(b"version 1")
    before = sha256_file(path)
    path.write_bytes(b"version 2")
    assert sha256_file(path) != before


# --------------------------------------------------------------- canonical JSON
def test_canonical_json_is_order_independent() -> None:
    a = {"b": 1, "a": {"y": [1, 2], "x": None}}
    b = {"a": {"x": None, "y": [1, 2]}, "b": 1}
    assert canonical_json(a) == canonical_json(b) == '{"a":{"x":null,"y":[1,2]},"b":1}'
    assert sha256_json(a) == sha256_json(b)


def test_canonical_json_tuple_equals_list() -> None:
    assert sha256_json({"k": (1, 2)}) == sha256_json({"k": [1, 2]})


def test_canonical_json_distinguishes_values() -> None:
    assert sha256_json({"a": 1}) != sha256_json({"a": 2})
    assert sha256_json({"a": 1}) != sha256_json({"a": "1"})
    assert sha256_json({"a": 1}) != sha256_json({"a": True})


def test_canonical_json_unicode_is_ascii_escaped() -> None:
    assert canonical_json({"name": "çğış"}) == '{"name":"\\u00e7\\u011f\\u0131\\u015f"}'


def test_canonical_json_pinned_digest() -> None:
    assert sha256_json({"a": [1, 2.5, None, True], "b": "x"}) == sha256_bytes(
        b'{"a":[1,2.5,null,true],"b":"x"}'
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_canonical_json_rejects_non_finite(bad) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json({"x": [bad]})


@pytest.mark.parametrize(
    ("obj", "fragment"),
    [
        ({1: "a"}, "str keys"),
        ({"p": Path("a")}, "PosixPath|WindowsPath|Path"),
        ({"n": np.int64(1)}, "int64"),
        ({"s": {1, 2}}, "set"),
        (b"bytes", "bytes"),
    ],
)
def test_canonical_json_rejects_implicit_conversions(obj, fragment) -> None:
    with pytest.raises(TypeError, match=fragment):
        canonical_json(obj)


# --------------------------------------------------------------- integrity
def test_file_digest_and_verify(tmp_path: Path) -> None:
    path = tmp_path / "artifact.dat"
    path.write_bytes(b"payload")
    digest = file_digest(path)
    assert digest.size_bytes == 7
    verify_file(path, digest.sha256, digest.size_bytes)
    verify_file(path, digest.sha256.upper())  # case-insensitive expected digest


def test_verify_detects_corruption(tmp_path: Path) -> None:
    path = tmp_path / "artifact.dat"
    path.write_bytes(b"payload")
    digest = file_digest(path)
    path.write_bytes(b"paylOad")  # same size, different content
    with pytest.raises(IntegrityError, match="hash mismatch"):
        verify_file(path, digest.sha256, digest.size_bytes)


def test_verify_detects_truncation(tmp_path: Path) -> None:
    path = tmp_path / "artifact.dat"
    path.write_bytes(b"payload")
    digest = file_digest(path)
    path.write_bytes(b"pay")
    with pytest.raises(IntegrityError, match="size mismatch"):
        verify_file(path, digest.sha256, digest.size_bytes)


def test_verify_detects_missing(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="missing"):
        verify_file(tmp_path / "gone", EMPTY_SHA256)


def test_default_chunk_is_bounded() -> None:
    assert hashing.DEFAULT_CHUNK_SIZE <= 16 * 1024 * 1024
