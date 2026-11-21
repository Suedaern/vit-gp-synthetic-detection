"""Acquisition: manual import, Kaggle CLI (mocked), credentials, disk, recovery."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections import namedtuple
from pathlib import Path

import pytest

from cifake_fixture import make_archive
from vitgp.data import acquire as acq
from vitgp.errors import AcquisitionError, IntegrityError, UnsafeArchiveError

FAKE_KEY = "0123456789abcdef0123456789abcdef"


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch, tmp_path: Path):
    for name in acq.CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle-config"))


# ---------------------------------------------------------------- credentials
def test_no_credentials() -> None:
    status = acq.credentials_status()
    assert status["available"] is False


def test_credentials_from_env(monkeypatch) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    assert acq.credentials_status()["available"] is False  # key missing
    monkeypatch.setenv("KAGGLE_KEY", FAKE_KEY)
    assert acq.credentials_status()["available"] is True


def test_credentials_file_presence_only(tmp_path: Path) -> None:
    directory = tmp_path / "kaggle-config"
    directory.mkdir()
    (directory / "kaggle.json").write_text(
        json.dumps({"username": "u", "key": FAKE_KEY}), encoding="utf-8"
    )
    status = acq.credentials_status()
    assert status["available"] is True
    assert FAKE_KEY not in json.dumps(status)


def test_redaction(monkeypatch) -> None:
    monkeypatch.setenv("KAGGLE_KEY", "my-secret-value")
    text = f'error for my-secret-value key {FAKE_KEY} token KGAT_abc123 {{"key": "zzz"}}'
    redacted = acq.redact(text)
    for secret in ("my-secret-value", FAKE_KEY, "KGAT_abc123", "zzz"):
        assert secret not in redacted
    assert redacted.count("[REDACTED]") == 4


def test_missing_credentials_stops_with_instructions(data_project) -> None:
    _, paths, config = data_project
    with pytest.raises(AcquisitionError) as info:
        acq.acquire_from_kaggle(config.dataset, paths)
    message = str(info.value)
    assert "kaggle.json" in message
    assert "--archive" in message
    assert "No other dataset will be substituted" in message
    assert not paths.raw_root.exists()


def test_missing_kaggle_tool(data_project, monkeypatch) -> None:
    _, paths, config = data_project
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_x")
    with pytest.raises(AcquisitionError, match="not installed"):
        acq.acquire_from_kaggle(config.dataset, paths, which=lambda name: None)


# --------------------------------------------------------------- Kaggle (mocked)
Completed = namedtuple("Completed", "returncode stdout stderr")


def fake_kaggle(archive: Path, *, fail: bool = False, corrupt_first: bool = False, calls=None):
    state = {"n": 0}

    def runner(cmd):
        if calls is not None:
            calls.append(list(cmd))
        directory = Path(cmd[cmd.index("-p") + 1])
        if cmd[2] == "metadata":
            (directory / "dataset-metadata.json").write_text(
                json.dumps(
                    {
                        "id": "birdy654/x",
                        "title": "CIFAKE",
                        "currentVersionNumber": 3,
                        "secret": "no",
                    }
                ),
                encoding="utf-8",
            )
            return Completed(0, "", "")
        if fail:
            return Completed(1, "", f"401 Unauthorized for key {FAKE_KEY}")
        state["n"] += 1
        target = directory / "cifake-real-and-ai-generated-synthetic-images.zip"
        if corrupt_first and state["n"] == 1:
            target.write_bytes(archive.read_bytes()[:-50])
        else:
            shutil.copyfile(archive, target)
        return Completed(0, "Downloading...", "")

    return runner


def test_kaggle_download_and_import(data_project, tmp_path: Path, monkeypatch) -> None:
    _, paths, config = data_project
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_x")
    archive = make_archive(tmp_path)
    calls: list = []
    record, created = acq.acquire_from_kaggle(
        config.dataset, paths, runner=fake_kaggle(archive, calls=calls), which=lambda n: "kaggle"
    )
    assert created is True
    assert record.source == "kaggle_api"
    assert record.version_info == "3"
    assert record.kaggle_metadata == {
        "id": "birdy654/x",
        "title": "CIFAKE",
        "currentVersionNumber": 3,
    }
    assert not list(paths.downloads_dir.glob("*.zip"))  # staging copy removed
    assert calls[0][:4] == ["kaggle", "datasets", "download", "-d"]
    # second call: no download at all
    calls.clear()
    _, created = acq.acquire_from_kaggle(
        config.dataset, paths, runner=fake_kaggle(archive, calls=calls), which=lambda n: "kaggle"
    )
    assert created is False
    assert calls == []


def test_kaggle_failure_is_redacted(data_project, tmp_path: Path, monkeypatch) -> None:
    _, paths, config = data_project
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_x")
    with pytest.raises(AcquisitionError) as info:
        acq.acquire_from_kaggle(
            config.dataset,
            paths,
            runner=fake_kaggle(make_archive(tmp_path), fail=True),
            which=lambda n: "kaggle",
        )
    assert "401" in str(info.value)
    assert FAKE_KEY not in str(info.value)


def test_interrupted_download_is_redownloaded(data_project, tmp_path: Path, monkeypatch) -> None:
    _, paths, config = data_project
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_x")
    calls: list = []
    _, created = acq.acquire_from_kaggle(
        config.dataset,
        paths,
        runner=fake_kaggle(make_archive(tmp_path), corrupt_first=True, calls=calls),
        which=lambda n: "kaggle",
    )
    assert created is True
    downloads = [c for c in calls if c[2] == "download"]
    assert len(downloads) == 2
    assert downloads[1][-1] == "--force"


# ------------------------------------------------------------------ manual import
def test_manual_import_preserves_original(data_project, tmp_path: Path) -> None:
    root, paths, config = data_project
    archive = make_archive(tmp_path)
    original = archive.read_bytes()
    record, created = acq.import_archive(config.dataset, paths, archive)
    assert created is True
    assert archive.read_bytes() == original  # source untouched
    stored = root / record.archive.relpath
    assert stored.read_bytes() == original
    assert record.dataset_id == record.archive.sha256[:16]
    assert record.archive.relpath.startswith("data/archives/")
    assert record.extraction.root_relpath == "data/raw/cifake"
    assert ":" not in record.archive.relpath  # no absolute/machine paths persisted
    saved = json.loads(paths.acquisition_manifest.read_text(encoding="utf-8"))
    assert saved["archive"]["original_filename"] == "archive.zip"
    assert acq.verify_acquisition(paths, record, deep=True)["n_files"] == record.extraction.n_files


def test_import_is_idempotent(data_project, tmp_path: Path) -> None:
    _, paths, config = data_project
    archive = make_archive(tmp_path)
    acq.import_archive(config.dataset, paths, archive)
    _, created = acq.import_archive(config.dataset, paths, archive)
    assert created is False
    assert len(list(paths.archives_dir.glob("*.zip"))) == 1


def test_different_archive_never_overwrites(data_project, tmp_path: Path) -> None:
    _, paths, config = data_project
    acq.import_archive(config.dataset, paths, make_archive(tmp_path, "a.zip", seed=1))
    with pytest.raises(AcquisitionError, match="refusing to overwrite"):
        acq.import_archive(config.dataset, paths, make_archive(tmp_path, "b.zip", seed=2))


def test_unknown_existing_data_never_overwritten(data_project, tmp_path: Path) -> None:
    _, paths, config = data_project
    paths.raw_root.mkdir(parents=True)
    with pytest.raises(AcquisitionError, match="no acquisition manifest"):
        acq.import_archive(config.dataset, paths, make_archive(tmp_path))


def test_missing_archive(data_project, tmp_path: Path) -> None:
    _, paths, config = data_project
    with pytest.raises(AcquisitionError, match="not found"):
        acq.import_archive(config.dataset, paths, tmp_path / "nope.zip")


def test_unsafe_archive_rejected(data_project, tmp_path: Path) -> None:
    import zipfile

    _, paths, config = data_project
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../../outside.txt", b"x")
    with pytest.raises(UnsafeArchiveError):
        acq.import_archive(config.dataset, paths, evil)
    assert acq.load_acquisition(paths) is None


def test_insufficient_disk_space(data_project, tmp_path: Path, monkeypatch) -> None:
    _, paths, config = data_project
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(acq.shutil, "disk_usage", lambda p: usage(10, 10, 1024))
    with pytest.raises(AcquisitionError, match="insufficient disk space"):
        acq.import_archive(config.dataset, paths, make_archive(tmp_path))
    assert not paths.raw_root.exists()


def test_failed_copy_leaves_no_partial_archive(data_project, tmp_path: Path, monkeypatch) -> None:
    _, paths, config = data_project

    def broken_copy(src, dst):
        Path(dst).write_bytes(b"partial")
        raise OSError("disk error")

    monkeypatch.setattr(acq.shutil, "copyfile", broken_copy)
    with pytest.raises(OSError, match="disk error"):
        acq.import_archive(config.dataset, paths, make_archive(tmp_path))
    assert not list(paths.archives_dir.glob("*"))
    assert acq.load_acquisition(paths) is None


def test_require_acquisition(data_project) -> None:
    _, paths, _ = data_project
    with pytest.raises(AcquisitionError, match="not acquired"):
        acq.require_acquisition(paths)


def test_corrupted_acquisition_manifest(data_project) -> None:
    _, paths, _ = data_project
    paths.acquisition_manifest.parent.mkdir(parents=True, exist_ok=True)
    paths.acquisition_manifest.write_text("{broken", encoding="utf-8")
    with pytest.raises(IntegrityError, match="corrupted"):
        acq.load_acquisition(paths)


@pytest.mark.parametrize("tamper", ["archive", "size", "content", "missing", "extra"])
def test_verify_detects_tampering(data_project, tmp_path: Path, tamper: str) -> None:
    root, paths, config = data_project
    record, _ = acq.import_archive(config.dataset, paths, make_archive(tmp_path))
    image = next(paths.raw_root.rglob("*.jpg"))
    if tamper == "archive":
        stored = root / record.archive.relpath
        data = bytearray(stored.read_bytes())
        data[len(data) // 2] ^= 0xFF  # same size, different content
        stored.write_bytes(bytes(data))
    elif tamper == "size":
        image.write_bytes(image.read_bytes() + b"x")
    elif tamper == "content":
        data = bytearray(image.read_bytes())
        data[-3] ^= 0xFF
        image.write_bytes(bytes(data))
    elif tamper == "missing":
        image.unlink()
    else:
        (image.parent / "extra.jpg").write_bytes(b"x")
    with pytest.raises(IntegrityError):
        acq.verify_acquisition(paths, record, deep=True)


def test_default_runner_is_safe() -> None:
    result = acq._default_runner(["git", "--version"])
    assert isinstance(result, subprocess.CompletedProcess)
