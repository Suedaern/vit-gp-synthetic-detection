"""Stratified K-fold assignment over the official training split.

* Input: the verified training index only (sorted by ``image_id``).
* ``StratifiedKFold(n_splits, shuffle=True, random_state=seed)`` with
  ``seed = derive_seed(master_seed, "cv", seed_name)`` (scheme vitgp-seedseq-v1).
* Output ``folds.csv`` (``image_id,label,fold``), sorted by ``image_id``; the
  persisted file, not the generator, is the source of truth (scikit-learn's
  shuffling could change between versions).
* The same file is used by every model family.

Validation (:func:`validate_fold_table`) checks that every training image is
in exactly one validation fold, folds are ``0..K-1``, labels agree with the
index, and per-class counts per fold differ from ``n_class / K`` by less than 1.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from vitgp.data.index import IndexRecord
from vitgp.errors import IntegrityError
from vitgp.utils.fileio import atomic_write_text
from vitgp.utils.seeding import SEED_SCHEME, derive_seed

FOLDS_NAME = "folds.csv"
FOLD_COLUMNS = ("image_id", "label", "fold")


def fold_parameters(
    master_seed: int, seed_name: str, n_splits: int, train_index_sha256: str
) -> dict[str, Any]:
    """Everything that determines the fold assignment (used for compatibility checks)."""
    return {
        "n_splits": n_splits,
        "shuffle": True,
        "seed_scheme": SEED_SCHEME,
        "seed_keys": ["cv", seed_name],
        "master_seed": master_seed,
        "seed": derive_seed(master_seed, "cv", seed_name),
        "train_index_sha256": train_index_sha256,
        "splitter": "sklearn.model_selection.StratifiedKFold",
    }


def assign_folds(records: list[IndexRecord], *, n_splits: int, seed: int) -> list[int]:
    if any(r.split != "train" for r in records):
        raise IntegrityError("fold generation accepts training records only")
    ids = [r.image_id for r in records]
    if ids != sorted(ids):
        raise IntegrityError("training records must be sorted by image_id")
    labels = np.asarray([r.label for r in records])
    folds = np.full(len(records), -1, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, validation) in enumerate(splitter.split(np.zeros((len(records), 1)), labels)):
        folds[validation] = k
    return folds.tolist()


def folds_to_csv(records: list[IndexRecord], folds: list[int]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(FOLD_COLUMNS)
    for record, fold in zip(records, folds, strict=True):
        writer.writerow([record.image_id, record.label, fold])
    return buffer.getvalue()


def write_folds(path: Path, records: list[IndexRecord], folds: list[int]) -> None:
    atomic_write_text(path, folds_to_csv(records, folds), overwrite=False)


def read_folds(path: Path) -> list[tuple[str, int, int]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = tuple(next(reader, ()))
        if header != FOLD_COLUMNS:
            raise IntegrityError(f"{path}: unexpected fold columns {header}")
        try:
            return [(row[0], int(row[1]), int(row[2])) for row in reader]
        except (IndexError, ValueError) as exc:
            raise IntegrityError(f"{path}: malformed fold row ({exc})") from exc


def validate_fold_table(
    rows: list[tuple[str, int, int]], records: list[IndexRecord], n_splits: int
) -> dict[str, Any]:
    """Check coverage, disjointness, label agreement and stratification; return per-fold counts."""
    expected = {r.image_id: r.label for r in records}
    ids = [row[0] for row in rows]
    if len(ids) != len(set(ids)):
        raise IntegrityError("fold table assigns some image to more than one fold")
    if set(ids) != set(expected):
        missing = len(set(expected) - set(ids))
        extra = len(set(ids) - set(expected))
        raise IntegrityError(
            f"fold table does not match the training index ({missing} missing, {extra} unknown)"
        )
    per_fold: dict[int, Counter] = {k: Counter() for k in range(n_splits)}
    for image_id, label, fold in rows:
        if fold not in per_fold:
            raise IntegrityError(f"invalid fold number {fold} for {image_id}")
        if expected[image_id] != label:
            raise IntegrityError(f"label mismatch for {image_id} between folds and index")
        per_fold[fold][label] += 1
    class_totals = Counter(expected.values())
    for k, counts in per_fold.items():
        for label, total in class_totals.items():
            if abs(counts[label] - total / n_splits) >= 1:
                raise IntegrityError(
                    f"fold {k} is not stratified for label {label}: {counts[label]} of {total}"
                )
    return {
        str(k): {"REAL": int(c[0]), "FAKE": int(c[1]), "total": int(c[0] + c[1])}
        for k, c in per_fold.items()
    }


def group_fold_spread(groups: list[list[str]], fold_of: dict[str, int]) -> dict[str, int]:
    """How many duplicate/near-duplicate groups span more than one fold."""
    spanning = [g for g in groups if len({fold_of[i] for i in g if i in fold_of}) > 1]
    return {
        "n_groups": len(groups),
        "n_groups_spanning_multiple_folds": len(spanning),
        "n_images_in_spanning_groups": int(sum(len(g) for g in spanning)),
    }
