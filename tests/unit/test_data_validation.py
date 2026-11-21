"""Dataset discovery and validation on synthetic trees."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cifake_fixture import DEFAULT_COUNTS, make_tree
from vitgp.data.discovery import discover, find_dataset_root
from vitgp.data.validation import validate_dataset
from vitgp.errors import DataError


def codes(report: dict, kind: str) -> dict[str, int]:
    return {item["code"]: item["count"] for item in report[kind]}


def test_valid_tree_passes(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    make_tree(tmp_path)
    report = validate_dataset(tmp_path, config.dataset)
    assert report["status"] == "PASS", report["fatal"]
    assert report["counts"] == DEFAULT_COUNTS
    assert report["formats"]["train"] == {"JPEG": 30}
    assert report["image_sizes"]["test"] == {"32x32": 10}
    assert report["dataset_root_relative_to_extraction"] == "cifake"
    assert report["label_map"] == {"REAL": 0, "FAKE": 1}


def test_label_mapping_and_identifiers(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    make_tree(tmp_path, wrapper=None)
    found = discover(tmp_path, config.dataset)
    labels = {(e.split, e.class_name): e.label for e in found.entries}
    assert labels[("train", "REAL")] == 0
    assert labels[("train", "FAKE")] == 1
    assert labels[("test", "FAKE")] == 1
    ids = [e.image_id for e in found.entries]
    assert ids == sorted(ids)
    assert "train/FAKE/0003.jpg" in ids
    assert all("\\" not in e.relpath for e in found.entries)  # POSIX relpaths on every OS


def test_discovery_is_deterministic(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    make_tree(tmp_path)
    assert discover(tmp_path, config.dataset).entries == discover(tmp_path, config.dataset).entries


def test_missing_class_directory(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    root = make_tree(tmp_path)
    for f in (root / "test" / "FAKE").iterdir():
        f.unlink()
    (root / "test" / "FAKE").rmdir()
    report = validate_dataset(tmp_path, config.dataset)
    assert report["status"] == "FAIL"
    assert "MISSING_CLASS_DIR" in codes(report, "fatal")
    assert "COUNT_MISMATCH" in codes(report, "fatal")


def test_unexpected_class_label(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    root = make_tree(tmp_path)
    (root / "train" / "SYNTHETIC").mkdir()
    report = validate_dataset(tmp_path, config.dataset)
    assert codes(report, "fatal")["UNEXPECTED_CLASS_DIR"] == 1


def test_wrong_directory_structure(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    (tmp_path / "training" / "REAL").mkdir(parents=True)
    with pytest.raises(DataError, match="no directory containing both"):
        find_dataset_root(tmp_path, config.dataset)


def test_ambiguous_root(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    for name in ("copy1", "copy2"):
        (tmp_path / name / "train").mkdir(parents=True)
        (tmp_path / name / "test").mkdir(parents=True)
    with pytest.raises(DataError, match="ambiguous"):
        find_dataset_root(tmp_path, config.dataset)


def test_corrupted_and_truncated_images(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    root = make_tree(tmp_path)
    target = root / "train" / "REAL" / "0005.jpg"
    target.write_bytes(target.read_bytes()[:200])  # truncated
    (root / "test" / "REAL" / "0002.jpg").write_bytes(b"not an image at all")
    report = validate_dataset(tmp_path, config.dataset)
    fatal = codes(report, "fatal")
    assert fatal["CORRUPT_IMAGE"] == 2
    assert report["status"] == "FAIL"
    assert target.exists()  # never removed or repaired


def test_count_mismatch(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    root = make_tree(tmp_path)
    (root / "train" / "FAKE" / "0014.jpg").unlink()
    report = validate_dataset(tmp_path, config.dataset)
    assert codes(report, "fatal") == {"COUNT_MISMATCH": 1}


def test_size_format_mode_checks(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    root = make_tree(tmp_path)
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(
        root / "train" / "REAL" / "0003.jpg", "JPEG"
    )
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(
        root / "train" / "REAL" / "0004.jpg", "BMP"
    )
    Image.fromarray(np.zeros((32, 32), np.uint8)).save(root / "train" / "FAKE" / "0004.png", "PNG")
    (root / "train" / "FAKE" / "0005.jpg").unlink()  # keep counts constant
    report = validate_dataset(tmp_path, config.dataset)
    fatal, warnings = codes(report, "fatal"), codes(report, "warnings")
    assert fatal["UNEXPECTED_IMAGE_SIZE"] == 1
    assert fatal["FORMAT_NOT_ALLOWED"] == 1
    assert warnings["NON_RGB_MODE"] == 1
    assert warnings["EXTENSION_FORMAT_MISMATCH"] == 1  # BMP saved as .jpg


def test_unexpected_entries(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    root = make_tree(tmp_path)
    (root / "README.txt").write_text("x", encoding="utf-8")
    (root / "train" / "notes.txt").write_text("x", encoding="utf-8")
    (root / "train" / "REAL" / "Thumbs.db").write_bytes(b"x")
    (root / "train" / "REAL" / "labels.csv").write_text("x", encoding="utf-8")
    (root / "train" / "FAKE" / "nested").mkdir()
    report = validate_dataset(tmp_path, config.dataset)
    fatal, warnings = codes(report, "fatal"), codes(report, "warnings")
    assert warnings["UNEXPECTED_ROOT_ENTRY"] == 1
    assert warnings["UNEXPECTED_FILE_IN_SPLIT"] == 1
    assert warnings["IGNORED_SYSTEM_FILE"] == 1
    assert fatal["UNEXPECTED_FILE"] == 1
    assert fatal["NESTED_DIRECTORY"] == 1


def _case_sensitive(tmp_path: Path) -> bool:
    (tmp_path / "CaseProbe").write_text("x", encoding="utf-8")
    return not (tmp_path / "caseprobe").exists()


def test_duplicate_identifier_case_insensitive(tmp_path: Path, data_project) -> None:
    if not _case_sensitive(tmp_path):
        pytest.skip(
            "filesystem is case-insensitive; collision cannot be created (checked in CI on Linux)"
        )
    _, _, config = data_project
    root = make_tree(tmp_path)
    src = root / "train" / "REAL" / "0002.jpg"
    (root / "train" / "REAL" / "0002.JPG").write_bytes(src.read_bytes())
    report = validate_dataset(tmp_path, config.dataset)
    assert codes(report, "fatal")["DUPLICATE_IMAGE_ID"] == 1


def test_parallel_validation_matches_serial(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    make_tree(tmp_path)
    assert validate_dataset(tmp_path, config.dataset, n_jobs=2) == validate_dataset(
        tmp_path, config.dataset
    )


def test_image_bytes_unchanged_by_validation(tmp_path: Path, data_project) -> None:
    _, _, config = data_project
    root = make_tree(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("*.jpg")}
    validate_dataset(tmp_path, config.dataset)
    assert before == {p: p.read_bytes() for p in root.rglob("*.jpg")}
    assert io  # keep import for clarity of byte-level comparison
