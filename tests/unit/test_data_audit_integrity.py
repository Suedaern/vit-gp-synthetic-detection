"""Training-only audit and count-only cross-split integrity check."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from cifake_fixture import make_tree
from vitgp.data.audit import class_difference, near_duplicate_analysis, run_audit, summarise
from vitgp.data.index import build_index_records
from vitgp.data.integrity import (
    STATUS_PASS,
    STATUS_REVIEW,
    integrity_procedure,
    run_integrity_check,
)
from vitgp.data.neardup import hamming


@pytest.fixture
def indexed(tmp_path: Path, data_project):
    def _make(**tree_kwargs):
        base = tmp_path / "tree"
        make_tree(base, **tree_kwargs)
        root, records = build_index_records(base, data_project[2].dataset)
        return (
            root,
            [r for r in records if r.split == "train"],
            [r for r in records if r.split == "test"],
        )

    return _make


def test_audit_detects_planted_duplicates(indexed, tmp_path: Path) -> None:
    root, train, _ = indexed()
    out = tmp_path / "audit"
    report = run_audit(root, train, threshold=4, preview_pairs=4, out_dir=out)
    exact = report["exact_duplicates"]
    assert exact["by_file_sha256"]["n_groups"] == 1  # train/REAL 0000 == 0001
    assert exact["by_pixel_sha256"]["n_groups"] == 1
    assert exact["by_file_sha256"]["n_cross_class_groups"] == 0
    near = report["near_duplicates"]
    assert near["pre_registered_threshold"] == 4
    assert near["n_candidate_pairs"] >= 2  # exact pair + planted near pair
    assert near["n_candidate_pairs_that_are_exact_pixel_duplicates"] == 1
    groups = json.loads((out / "train_duplicate_groups.json").read_text(encoding="utf-8"))
    assert ["train/REAL/0000.jpg", "train/REAL/0001.jpg"] in groups["exact_file_sha256_groups"]
    assert any(
        {"train/FAKE/0000.jpg", "train/FAKE/0001.jpg"} <= set(c)
        for c in groups["near_duplicate_candidates"]["components"]
    )
    # class-wise compression differences of the fixture (REAL q95, FAKE q75) are visible
    quality = report["numeric_features"]["jpeg_quality_est"]
    assert quality["REAL"]["median"] > quality["FAKE"]["median"]
    assert quality["difference"]["auc_fake_vs_real"] < 0.1
    for name in (
        "audit_report.json",
        "audit_summary.md",
        "train_audit_features.csv",
        "figures/feature_histograms.png",
        "figures/near_duplicate_candidates.png",
    ):
        assert (out / name).is_file(), name
    assert "test/" not in (out / "audit_report.json").read_text(encoding="utf-8")


def test_audit_rejects_test_records(indexed, tmp_path: Path) -> None:
    root, train, test = indexed()
    with pytest.raises(ValueError, match="training records only"):
        run_audit(root, train + test, threshold=4, preview_pairs=0, out_dir=tmp_path / "a")


def test_audit_without_candidates(indexed, tmp_path: Path) -> None:
    root, train, _ = indexed(plant_duplicates=False)
    report = run_audit(root, train, threshold=0, preview_pairs=3, out_dir=tmp_path / "a")
    assert report["exact_duplicates"]["by_file_sha256"]["n_groups"] == 0
    assert (tmp_path / "a" / "figures" / "near_duplicate_candidates.png").is_file()


def test_near_duplicate_counts_match_brute_force() -> None:
    rng = np.random.default_rng(3)
    base = rng.integers(0, 2**63, 30, dtype=np.uint64)
    hashes = np.concatenate(
        [base, base[:4], base[:2] ^ np.uint64(0b11), base[5:6] ^ np.uint64(1 << 40)]
    )
    labels = rng.integers(0, 2, len(hashes))
    result = near_duplicate_analysis(hashes, labels, 3)
    pairs = [
        (i, j)
        for i, j in itertools.combinations(range(len(hashes)), 2)
        if hamming(hashes[i], hashes[j]) <= 3
    ]
    assert result["n_candidate_pairs"] == len(pairs)
    assert result["n_cross_class_pairs"] == sum(labels[i] != labels[j] for i, j in pairs)
    assert result["n_pairs_by_distance"][0] == sum(
        hamming(hashes[i], hashes[j]) == 0 for i, j in pairs
    )


def test_summary_statistics() -> None:
    stats = summarise(np.asarray([1.0, 2.0, 3.0, np.nan]))
    assert stats["n"] == 3
    assert stats["median"] == 2.0
    assert summarise(np.asarray([np.nan])) == {"n": 0}
    diff = class_difference(np.asarray([0.0, 1, 2, 3]), np.asarray([10.0, 11, 12, 13]))
    assert diff["auc_fake_vs_real"] == 1.0
    assert diff["ks_statistic"] == 1.0
    assert class_difference(np.asarray([1.0]), np.asarray([2.0]))["cohens_d"] is None


def test_integrity_detects_cross_split_overlap(indexed, tmp_path: Path) -> None:
    root, train, test = indexed(cross_split_overlap=True)
    out = tmp_path / "audit"
    run_audit(root, train, threshold=4, preview_pairs=0, out_dir=out)
    phashes = np.asarray(
        [
            int(line.split(",")[2], 16)
            for line in (out / "train_audit_features.csv")
            .read_text(encoding="utf-8")
            .splitlines()[1:]
        ],
        dtype=np.uint64,
    )
    report = run_integrity_check(root, train, phashes, test, threshold=4)
    assert report["status"] == STATUS_REVIEW
    assert report["n_test_with_exact_file_match"] == 1
    assert report["n_test_with_exact_pixel_match"] == 1
    assert report["n_test_with_candidate_near_match"] >= 1
    serialised = json.dumps(report)
    assert "test/" not in serialised  # aggregate counts only
    assert ".jpg" not in serialised
    assert not any(k for k in report if "REAL" in k or "FAKE" in k)  # no per-class test stats


def test_integrity_pass_without_overlap(indexed) -> None:
    root, train, test = indexed()
    phashes = np.zeros(len(train), dtype=np.uint64) | np.uint64(2**63 - 1)  # far from everything
    report = run_integrity_check(root, train, phashes, test, threshold=0)
    assert report["status"] == STATUS_PASS


def test_integrity_rejects_mixed_records(indexed) -> None:
    root, train, test = indexed()
    with pytest.raises(ValueError, match="mixed"):
        run_integrity_check(root, test, np.zeros(len(test), np.uint64), train, threshold=1)


def test_procedure_is_declarative() -> None:
    procedure = integrity_procedure(4)
    assert procedure["near_criterion"]["hamming_threshold"] == 4
    assert "per-class test statistics" in procedure["forbidden_outputs"]
