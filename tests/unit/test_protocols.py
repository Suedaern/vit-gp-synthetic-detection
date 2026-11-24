"""Protocol C group-aware folds and Protocol B exclusion mask."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from vitgp.data.folds import (
    assign_group_folds,
    exact_duplicate_groups,
    group_tolerance,
    validate_group_fold_table,
)
from vitgp.data.index import IndexRecord
from vitgp.data.protocol_b import exact_overlap_mask, load_protocol_b_mask, write_mask
from vitgp.data.restricted import read_ledger
from vitgp.errors import IntegrityError, TestDataAccessError

H = "0" * 64


def rec(i: int, *, label: int, pixel: str | None = None, split: str = "train") -> IndexRecord:
    cls = "FAKE" if label else "REAL"
    pixel = pixel or f"{i:064x}"
    return IndexRecord(
        f"{split}/{cls}/{i:05d}.jpg",
        split,
        f"{split}/{cls}/{i:05d}.jpg",
        label,
        cls,
        pixel,
        pixel,
        32,
        32,
        "JPEG",
        "RGB",
        900,
    )


def train_with_duplicates() -> list[IndexRecord]:
    """400 records; 30 disjoint FAKE duplicate pairs (sources 1..59, copies 301..359, odd ids)."""
    records = [rec(i, label=i % 2) for i in range(400)]
    for j in range(30):
        source, copy = 2 * j + 1, 2 * j + 301
        records[copy] = rec(copy, label=1, pixel=records[source].pixel_sha256)
    return sorted(records, key=lambda r: r.image_id)


def test_group_folds_keep_duplicates_together() -> None:
    records = train_with_duplicates()
    folds = assign_group_folds(records, n_splits=5, seed=7)
    assert folds == assign_group_folds(records, n_splits=5, seed=7)  # deterministic
    rows = [(r.image_id, r.label, f) for r, f in zip(records, folds, strict=True)]
    summary = validate_group_fold_table(rows, records, 5)
    assert summary["n_multi_member_groups"] == 30
    assert summary["n_groups_crossing_folds"] == 0
    fold_of_group: dict[str, set[int]] = {}
    for record, fold in zip(records, folds, strict=True):
        fold_of_group.setdefault(record.pixel_sha256, set()).add(fold)
    assert all(len(f) == 1 for f in fold_of_group.values())


def test_split_group_is_rejected() -> None:
    records = train_with_duplicates()
    folds = assign_group_folds(records, n_splits=5, seed=7)
    rows = [(r.image_id, r.label, f) for r, f in zip(records, folds, strict=True)]
    keys = exact_duplicate_groups(records)
    counts = Counter(keys)
    member = next(i for i, k in enumerate(keys) if counts[k] > 1)
    image_id, label, fold = rows[member]
    target = (fold + 1) % 5
    # swap with a same-class singleton from the target fold: class balance stays identical
    other = next(
        i
        for i, (_, lab, f) in enumerate(rows)
        if f == target and lab == label and counts[keys[i]] == 1
    )
    rows[member] = (image_id, label, target)
    rows[other] = (rows[other][0], rows[other][1], fold)
    with pytest.raises(IntegrityError, match="cross fold boundaries"):
        validate_group_fold_table(rows, records, 5)


def test_group_tolerance_is_preregistered() -> None:
    records = [rec(i, label=i % 2) for i in range(100_000)]
    assert group_tolerance(records) == 100.0  # 0.2 % of 50,000
    assert group_tolerance(records[:10]) == 1.0


def test_group_folds_reject_test_records() -> None:
    with pytest.raises(IntegrityError, match="training records only"):
        assign_group_folds([rec(1, label=0, split="test")], n_splits=5, seed=1)


def test_protocol_b_mask_definition(tmp_path: Path) -> None:
    train = [rec(i, label=i % 2) for i in range(10)]
    test = [
        rec(100, label=0, split="test", pixel=train[3].pixel_sha256),  # exact overlap
        rec(101, label=1, split="test"),
        rec(102, label=1, split="test", pixel=train[8].pixel_sha256),
    ]
    mask = exact_overlap_mask(train, test)
    assert mask == [1, 0, 1]
    with pytest.raises(IntegrityError, match="mixed"):
        exact_overlap_mask(test, train)
    write_mask(tmp_path / "mask.csv", test, mask)
    lines = (tmp_path / "mask.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "image_id,exclude"
    assert len(lines) == 4


def test_protocol_b_mask_readable_only_for_final_evaluation(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    for purpose in ("feature_extraction", "model_selection", "training"):
        with pytest.raises(TestDataAccessError, match="not approved"):
            load_protocol_b_mask(
                tmp_path, "d1", purpose=purpose, ledger=ledger, project_root=tmp_path
            )
    assert not ledger.exists()
    # PHASE 7: the approved purpose is ledgered before the artifact is verified
    with pytest.raises(IntegrityError, match="manifest missing"):
        load_protocol_b_mask(
            tmp_path, "d1", purpose="final_evaluation", ledger=ledger, project_root=tmp_path
        )
    assert [e["purpose"] for e in read_ledger(ledger)] == ["final_evaluation"]
