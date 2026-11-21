"""Protocol B: predefined exact-overlap exclusion mask for the official test split.

Definition (fixed before any model exists): a test image is excluded under
Protocol B if its file SHA-256 **or** decoded-pixel SHA-256 equals that of any
image in the official training split. These are the exact criteria of the frozen
cross-split integrity procedure (version 1), so the number of excluded images
must equal that procedure's exact-match count.

The mask is a restricted artifact. It is written once (PHASE 3) and can be read
only through :func:`load_protocol_b_mask` with an approved purpose; no purpose is
approved before final evaluation (PHASE 7). It must never reach training or
cross-validation code. Protocol A (official split) remains the primary benchmark.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from vitgp.data.index import IndexRecord
from vitgp.data.manifest import verify_artifact
from vitgp.data.restricted import authorize
from vitgp.errors import IntegrityError
from vitgp.utils.fileio import atomic_write_text

MASK_RELPATH = "restricted/exclusion_mask.csv"
MASK_COLUMNS = ("image_id", "exclude")
DEFINITION = (
    "exclude test image iff file SHA-256 or decoded-pixel SHA-256 equals that of any official "
    "training image (exact criteria of integrity procedure v1)"
)


def exact_overlap_mask(train: list[IndexRecord], test: list[IndexRecord]) -> list[int]:
    if any(r.split != "train" for r in train) or any(r.split != "test" for r in test):
        raise IntegrityError("train/test records are mixed up")
    files = {r.sha256 for r in train}
    pixels = {r.pixel_sha256 for r in train}
    return [int(r.sha256 in files or r.pixel_sha256 in pixels) for r in test]


def write_mask(path: Path, test: list[IndexRecord], mask: list[int]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MASK_COLUMNS)
    for record, flag in zip(test, mask, strict=True):
        writer.writerow([record.image_id, flag])
    atomic_write_text(path, buffer.getvalue(), overwrite=False)


def load_protocol_b_mask(
    artifact_dir: Path, dataset_id: str, *, purpose: str, ledger: Path, project_root: Path
) -> dict[str, int]:
    """Return ``image_id -> exclude`` for an approved purpose (none approved before PHASE 7)."""
    authorize(
        "protocol_b_mask",
        purpose,
        ledger=ledger,
        project_root=project_root,
        detail={"dataset_id": dataset_id},
    )
    verify_artifact(artifact_dir, kind="protocol_b_mask", dataset_id=dataset_id)
    path = artifact_dir / MASK_RELPATH
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader, ())) != MASK_COLUMNS:
            raise IntegrityError(f"{path}: unexpected columns")
        return {row[0]: int(row[1]) for row in reader}
