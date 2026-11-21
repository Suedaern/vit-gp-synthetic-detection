"""Atomic writes and safe directory creation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from vitgp.errors import VitgpError
from vitgp.utils import fileio
from vitgp.utils.fileio import atomic_write_bytes, atomic_write_json, atomic_write_text, ensure_dir


def _leftovers(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.endswith(".tmp")]


def test_write_new_file(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "dir" / "out.bin"
    atomic_write_bytes(target, b"hello")
    assert target.read_bytes() == b"hello"
    assert _leftovers(target.parent) == []


def test_replace_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")
    atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "new"


def test_overwrite_false_refuses(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        atomic_write_text(target, "new", overwrite=False)
    assert target.read_text(encoding="utf-8") == "keep"


def test_text_uses_lf_and_utf8(tmp_path: Path) -> None:
    target = tmp_path / "t.txt"
    atomic_write_text(target, "a\nçğ\n")
    assert target.read_bytes() == "a\nçğ\n".encode()


def test_json_is_sorted_and_terminated(tmp_path: Path) -> None:
    target = tmp_path / "m.json"
    atomic_write_json(target, {"b": 1, "a": [1, 2]})
    text = target.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.index('"a"') < text.index('"b"')
    assert json.loads(text) == {"a": [1, 2], "b": 1}


def test_temp_file_created_in_target_directory(tmp_path: Path, monkeypatch) -> None:
    seen: list[Path] = []
    real_replace = os.replace

    def spy(src, dst):
        seen.append(Path(src))
        return real_replace(src, dst)

    monkeypatch.setattr(fileio.os, "replace", spy)
    target = tmp_path / "x" / "f.bin"
    atomic_write_bytes(target, b"1")
    assert seen[0].parent == target.parent  # same filesystem as target


def test_failed_replace_cleans_up_and_preserves_original(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "out.txt"
    target.write_text("original", encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(fileio.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "original"
    assert _leftovers(tmp_path) == []


def test_failed_write_cleans_up(tmp_path: Path, monkeypatch) -> None:
    def boom(fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(fileio.os, "fsync", boom)
    with pytest.raises(OSError, match="fsync failed"):
        atomic_write_bytes(tmp_path / "f.bin", b"data")
    assert not (tmp_path / "f.bin").exists()
    assert _leftovers(tmp_path) == []


def test_keyboard_interrupt_cleans_up(tmp_path: Path, monkeypatch) -> None:
    def interrupted(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(fileio.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        atomic_write_bytes(tmp_path / "f.bin", b"data")
    assert _leftovers(tmp_path) == []


def test_transient_permission_error_is_retried(tmp_path: Path, monkeypatch) -> None:
    real_replace = os.replace
    attempts = {"n": 0}

    def flaky(src, dst):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise PermissionError("file in use")
        return real_replace(src, dst)

    monkeypatch.setattr(fileio, "_REPLACE_RETRIES", 3)
    monkeypatch.setattr(fileio, "_REPLACE_BACKOFF_S", 0.0)
    monkeypatch.setattr(fileio.os, "replace", flaky)
    atomic_write_bytes(tmp_path / "f.bin", b"ok")
    assert (tmp_path / "f.bin").read_bytes() == b"ok"
    assert attempts["n"] == 2


def test_persistent_permission_error_raises(tmp_path: Path, monkeypatch) -> None:
    def denied(src, dst):
        raise PermissionError("denied")

    monkeypatch.setattr(fileio, "_REPLACE_RETRIES", 2)
    monkeypatch.setattr(fileio, "_REPLACE_BACKOFF_S", 0.0)
    monkeypatch.setattr(fileio.os, "replace", denied)
    with pytest.raises(PermissionError):
        atomic_write_bytes(tmp_path / "f.bin", b"x")
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("bad", [{"x": math.nan}, {"x": object()}])
def test_unserialisable_json_leaves_no_files(tmp_path: Path, bad) -> None:
    with pytest.raises((ValueError, TypeError)):
        atomic_write_json(tmp_path / "m.json", bad)
    assert list(tmp_path.iterdir()) == []


def test_ensure_dir_creates_and_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    assert ensure_dir(target) == target
    assert ensure_dir(target).is_dir()


def test_ensure_dir_rejects_existing_file(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(VitgpError, match="non-directory"):
        ensure_dir(blocker)


def test_directory_replace_retries_transient_permission_error(tmp_path: Path, monkeypatch) -> None:
    """Regression (PHASE 2, real CIFAKE): renaming a freshly extracted directory of
    120,000 files was denied on Windows (WinError 5) while files were still being scanned."""
    src = tmp_path / ".staging"
    src.mkdir()
    (src / "a.jpg").write_bytes(b"x")
    real_replace = os.replace
    attempts = {"n": 0}

    def flaky(a, b):
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise PermissionError("[WinError 5] Access is denied")
        return real_replace(a, b)

    monkeypatch.setattr(fileio.os, "replace", flaky)
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    fileio.replace_with_retry(src, tmp_path / "final", retries=5, backoff_s=0.0)
    assert (tmp_path / "final" / "a.jpg").read_bytes() == b"x"
    assert attempts["n"] == 4


def test_directory_replace_gives_up_after_retries(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "src").mkdir()

    def denied(a, b):
        raise PermissionError("denied")

    monkeypatch.setattr(fileio.os, "replace", denied)
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        fileio.replace_with_retry(tmp_path / "src", tmp_path / "dst", retries=3)
    assert (tmp_path / "src").is_dir()
