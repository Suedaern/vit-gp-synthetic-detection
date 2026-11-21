"""Predefined, count-only train/test integrity check.

Procedure (version 1), recorded as its own artifact *before* execution:

1. Exact overlap: a test image whose file SHA-256, or decoded-pixel SHA-256,
   equals that of any training image.
2. Candidate near overlap: a test image whose 64-bit DCT pHash is within the
   pre-registered Hamming threshold (``audit.phash_hamming_threshold``) of any
   training image's pHash.
3. Output: aggregate counts and an integrity status only. No per-image test
   information, previews, distance distributions or per-class test statistics
   are produced or stored; test pHashes are computed transiently and discarded.

The split is never modified and nothing is removed. Any overlap is a benchmark
limitation to be documented and escalated for review. This check is not a
test-set model evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vitgp.data.images import phash_of_file
from vitgp.data.index import IndexRecord
from vitgp.data.neardup import min_distance_to_reference
from vitgp.utils.parallel import bounded_map

PROCEDURE_VERSION = 1
STATUS_PASS = "PASS_NO_OVERLAP"
STATUS_REVIEW = "OVERLAP_DETECTED_REVIEW_REQUIRED"


def integrity_procedure(threshold: int) -> dict[str, Any]:
    return {
        "procedure_version": PROCEDURE_VERSION,
        "exact_criteria": ["file_sha256", "pixel_sha256"],
        "near_criterion": {
            "method": "64-bit DCT pHash (imagehash-compatible definition)",
            "hamming_threshold": threshold,
            "threshold_source": "audit.phash_hamming_threshold (pre-registered in configuration)",
        },
        "reported_outputs": "aggregate counts and integrity status only",
        "forbidden_outputs": [
            "per-image test identifiers or previews",
            "test distance distributions",
            "per-class test statistics",
        ],
        "split_modification": "none; no sample is removed or relabelled",
    }


def run_integrity_check(
    root: Path,
    train: list[IndexRecord],
    train_phashes: np.ndarray,
    test: list[IndexRecord],
    *,
    threshold: int,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Compute aggregate overlap counts between the official splits."""
    if any(r.split != "train" for r in train) or any(r.split != "test" for r in test):
        raise ValueError("train/test records are mixed up")
    train_files = {r.sha256 for r in train}
    train_pixels = {r.pixel_sha256 for r in train}
    file_match = np.fromiter((r.sha256 in train_files for r in test), dtype=bool, count=len(test))
    pixel_match = np.fromiter(
        (r.pixel_sha256 in train_pixels for r in test), dtype=bool, count=len(test)
    )
    test_phashes = np.asarray(
        list(bounded_map(phash_of_file, [str(root / r.relpath) for r in test], n_jobs=n_jobs)),
        dtype=np.uint64,
    )
    near_match = min_distance_to_reference(test_phashes, train_phashes, threshold) <= threshold
    del test_phashes  # transient by design
    any_overlap = bool(file_match.any() or pixel_match.any() or near_match.any())
    return {
        "procedure_version": PROCEDURE_VERSION,
        "n_train": len(train),
        "n_test": len(test),
        "n_test_with_exact_file_match": int(file_match.sum()),
        "n_test_with_exact_pixel_match": int(pixel_match.sum()),
        "n_test_with_candidate_near_match": int(near_match.sum()),
        "n_test_with_candidate_near_match_but_no_pixel_match": int(
            (near_match & ~pixel_match).sum()
        ),
        "status": STATUS_REVIEW if any_overlap else STATUS_PASS,
        "note": (
            "Aggregate counts only. Overlap is a benchmark limitation to document and escalate; "
            "the official split is unchanged."
        ),
    }
