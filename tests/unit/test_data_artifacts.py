"""Artifact manifests, index, folds and guarded test-index access."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from vitgp.data.folds import (
    assign_folds,
    group_fold_spread,
    read_folds,
    validate_fold_table,
    write_folds,
)
from vitgp.data.index import (
    TEST_INDEX_RELPATH,
    TRAIN_INDEX_NAME,
    IndexRecord,
    index_to_csv,
    load_train_index,
    read_index_csv,
    write_index,
)
from vitgp.data.manifest import (
    build_manifest,
    manifest_sha256,
    remove_stale_staging,
    staged_artifact,
    verify_artifact,
    write_manifest,
)
from vitgp.data.restricted import RESOURCE_PURPOSES, authorize, load_test_index, read_ledger
from vitgp.errors import DataError, IntegrityError, TestDataAccessError

SRC = Path(__file__).resolve().parents[2] / "src" / "vitgp"
H = "0" * 64


def rec(i: int, split: str = "train", label: int | None = None) -> IndexRecord:
    label = (i % 2) if label is None else label
    cls = "FAKE" if label else "REAL"
    return IndexRecord(
        f"{split}/{cls}/{i:05d}.jpg",
        split,
        f"{split}/{cls}/{i:05d}.jpg",
        label,
        cls,
        H,
        H,
        32,
        32,
        "JPEG",
        "RGB",
        1000,
    )


def train_records(n: int = 100) -> list[IndexRecord]:
    return sorted((rec(i) for i in range(n)), key=lambda r: r.image_id)


def make_artifact(directory: Path, kind: str = "index", dataset_id: str = "d1", files=None) -> Path:
    with staged_artifact(directory) as staging:
        for rel, text in (files or {"a.txt": "hello"}).items():
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        write_manifest(
            staging,
            build_manifest(staging, kind=kind, dataset_id=dataset_id, config_hash=H, git=None),
        )
    return directory


# ------------------------------------------------------------------ manifests
def test_staged_artifact_success(tmp_path: Path) -> None:
    art = make_artifact(tmp_path / "art")
    manifest = verify_artifact(art, kind="index", dataset_id="d1")
    assert [f.relpath for f in manifest.files] == ["a.txt"]
    assert len(manifest_sha256(art)) == 64
    assert not list(tmp_path.glob(".art.staging-*"))


def test_staged_artifact_failure_cleans_up(tmp_path: Path) -> None:
    def interrupted_write() -> None:
        with staged_artifact(tmp_path / "art") as staging:
            (staging / "partial.txt").write_text("x", encoding="utf-8")
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        interrupted_write()
    assert not (tmp_path / "art").exists()
    assert not list(tmp_path.glob(".art.staging-*"))


def test_staged_artifact_requires_manifest(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="no manifest"), staged_artifact(tmp_path / "art"):
        pass
    assert not (tmp_path / "art").exists()


def test_artifacts_never_overwritten(tmp_path: Path) -> None:
    make_artifact(tmp_path / "art")
    with pytest.raises(DataError, match="never overwritten"), staged_artifact(tmp_path / "art"):
        pass


def test_stale_staging_removed(tmp_path: Path) -> None:
    (tmp_path / ".art.staging-dead").mkdir()
    assert remove_stale_staging(tmp_path / "art") == 1


@pytest.mark.parametrize("tamper", ["modify", "delete", "extra", "manifest"])
def test_verify_detects_tampering(tmp_path: Path, tamper: str) -> None:
    art = make_artifact(tmp_path / "art")
    if tamper == "modify":
        (art / "a.txt").write_text("HELLO", encoding="utf-8")
    elif tamper == "delete":
        (art / "a.txt").unlink()
    elif tamper == "extra":
        (art / "b.txt").write_text("x", encoding="utf-8")
    else:
        (art / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(IntegrityError):
        verify_artifact(art)


def test_verify_kind_and_dataset(tmp_path: Path) -> None:
    art = make_artifact(tmp_path / "art", kind="audit", dataset_id="d1")
    with pytest.raises(IntegrityError, match="kind"):
        verify_artifact(art, kind="index")
    with pytest.raises(IntegrityError, match="dataset"):
        verify_artifact(art, dataset_id="other")
    with pytest.raises(IntegrityError, match="missing"):
        verify_artifact(tmp_path / "nothing")


# ---------------------------------------------------------------------- index
def test_index_csv_deterministic_and_sorted(tmp_path: Path) -> None:
    records = train_records(20)
    shuffled = list(reversed(records))
    assert index_to_csv(records) == index_to_csv(shuffled)
    write_index(tmp_path / "i.csv", shuffled)
    assert read_index_csv(tmp_path / "i.csv") == records
    assert b"\r\n" not in (tmp_path / "i.csv").read_bytes()


def test_index_rejects_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "i.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="columns"):
        read_index_csv(path)
    text = index_to_csv(train_records(4)).splitlines()
    path.write_text("\n".join([text[0], text[2], text[1], *text[3:]]) + "\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="sorted"):
        read_index_csv(path)


def _index_artifact(tmp_path: Path, train: list[IndexRecord], test: list[IndexRecord]) -> Path:
    files = {TRAIN_INDEX_NAME: index_to_csv(train), TEST_INDEX_RELPATH: index_to_csv(test)}
    return make_artifact(tmp_path / "index", files=files)


def test_train_loader_returns_train_only(tmp_path: Path) -> None:
    index = _index_artifact(tmp_path, train_records(10), [rec(1, "test")])
    assert all(r.split == "train" for r in load_train_index(index, "d1"))


def test_train_loader_rejects_test_records(tmp_path: Path) -> None:
    index = _index_artifact(tmp_path, [*train_records(4), rec(9, "test")], [])
    with pytest.raises(IntegrityError, match="non-training"):
        load_train_index(index, "d1")


# --------------------------------------------------------------- test guard
def test_unapproved_purpose_refused_without_ledger(tmp_path: Path) -> None:
    index = _index_artifact(tmp_path, train_records(4), [rec(1, "test")])
    ledger = tmp_path / "ledger.jsonl"
    for purpose in ("model_selection", "training", "hyperparameter_tuning", ""):
        with pytest.raises(TestDataAccessError, match="not approved"):
            load_test_index(index, "d1", purpose=purpose, ledger=ledger, project_root=tmp_path)
    assert not ledger.exists()


def test_approved_purpose_is_logged(tmp_path: Path) -> None:
    index = _index_artifact(tmp_path, train_records(4), [rec(1, "test"), rec(2, "test")])
    ledger = tmp_path / "ledger.jsonl"
    records = load_test_index(
        index, "d1", purpose="feature_extraction", ledger=ledger, project_root=tmp_path
    )
    assert len(records) == 2
    entries = read_ledger(ledger)
    assert entries[0]["purpose"] == "feature_extraction"
    assert entries[0]["resource"] == "test_index"
    assert len(entries[0]["file_sha256"]) == 64


def test_purpose_policy() -> None:
    """Approved purposes per resource (PHASE 3 + PHASE 7). Model development is never a purpose."""
    assert set(RESOURCE_PURPOSES) == {"test_index", "test_embeddings", "protocol_b_mask"}
    assert set(RESOURCE_PURPOSES["test_index"]) == {
        "cross_split_integrity",
        "feature_extraction",
        "protocol_b_exclusion_mask",
        "final_evaluation",
    }
    assert set(RESOURCE_PURPOSES["test_embeddings"]) == {"feature_extraction", "final_evaluation"}
    assert set(RESOURCE_PURPOSES["protocol_b_mask"]) == {"final_evaluation"}  # PHASE 7 only
    forbidden = ("train", "tun", "select", "fit", "scal", "pca", "search", "metric")
    for purposes in RESOURCE_PURPOSES.values():
        for purpose in purposes:
            assert not any(word in purpose for word in forbidden), purpose


def test_unknown_resource_and_unapproved_resource_purpose(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    with pytest.raises(TestDataAccessError, match="unknown"):
        authorize("labels", "feature_extraction", ledger=ledger, project_root=tmp_path, detail={})
    with pytest.raises(TestDataAccessError, match="not approved"):
        authorize(
            "protocol_b_mask", "feature_extraction", ledger=ledger, project_root=tmp_path, detail={}
        )
    with pytest.raises(TestDataAccessError, match="not approved"):
        authorize(
            "test_embeddings",
            "cross_split_integrity",
            ledger=ledger,
            project_root=tmp_path,
            detail={},
        )
    assert not ledger.exists()


def _calls(source: str, function: str) -> list[str]:
    return re.findall(rf"{function}\((.*?)\)", source, re.S)


def test_only_guarded_code_reads_restricted_resources() -> None:
    """Source scan: every restricted access uses a literal, approved purpose."""
    sources = {p.relative_to(SRC).as_posix(): p.read_text("utf-8") for p in SRC.rglob("*.py")}
    users = sorted(name for name, text in sources.items() if "load_test_index(" in text)
    assert users == [
        "data/commands.py",
        "data/restricted.py",
        "features/commands.py",
        "final/evaluate.py",
    ]
    # PHASE 7: the final evaluation uses exactly one constant purpose for every resource.
    from vitgp.final.freeze import PURPOSE

    assert PURPOSE == "final_evaluation"
    final_src = sources["final/evaluate.py"]
    for loader in ("load_test_index", "load_test_embeddings", "load_protocol_b_mask"):
        calls = _calls(final_src, loader)
        assert calls, loader
        assert all("purpose=PURPOSE" in call for call in calls), loader
    others = [
        n
        for n, t in sources.items()
        if "final_evaluation" in t and not n.startswith(("final/", "data/restricted.py"))
    ]
    assert others == []
    for name in ("data/commands.py", "features/commands.py"):
        for call in _calls(sources[name], "load_test_index"):
            purpose = re.search(r'purpose="([a-z_]+)"', call)
            assert purpose, f"{name}: load_test_index without a literal purpose"
            assert purpose.group(1) in RESOURCE_PURPOSES["test_index"]
        for call in _calls(sources[name], "authorize"):
            match = re.match(r'\s*"([a-z_]+)",\s*"([a-z_]+)"', call)
            assert match, f"{name}: authorize without literal resource/purpose"
            assert match.group(2) in RESOURCE_PURPOSES[match.group(1)]
    # The test index file is read (read_index_csv) only inside restricted.py, after the check.
    referencing = sorted(
        name
        for name, text in sources.items()
        if "TEST_INDEX_RELPATH" in text and name != "data/index.py"
    )
    assert referencing == ["data/commands.py", "data/restricted.py"]
    assert "read_index_csv" not in sources["data/commands.py"]
    assert "read_index_csv" not in sources["features/commands.py"]
    body = sources["data/restricted.py"]
    body = body[body.index("def load_test_index") :]
    assert body.index('if purpose not in RESOURCE_PURPOSES["test_index"]') < body.index(
        "read_index_csv(path)"
    )
    # Protocol B mask is opened only through the guarded loader.
    mask_users = sorted(name for name, text in sources.items() if "exclusion_mask.csv" in text)
    assert mask_users == ["data/protocol_b.py"]


# ---------------------------------------------------------------------- folds
def test_folds_deterministic_disjoint_stratified() -> None:
    records = train_records(103)
    folds = assign_folds(records, n_splits=5, seed=123)
    assert folds == assign_folds(records, n_splits=5, seed=123)
    assert folds != assign_folds(records, n_splits=5, seed=124)
    rows = [(r.image_id, r.label, f) for r, f in zip(records, folds, strict=True)]
    per_fold = validate_fold_table(rows, records, 5)
    assert sum(v["total"] for v in per_fold.values()) == 103
    for k in range(5):  # training and validation partitions are disjoint and complete
        val = {r for r, f in zip(records, folds, strict=True) if f == k}
        train = {r for r, f in zip(records, folds, strict=True) if f != k}
        assert not val & train
        assert len(val | train) == 103


def test_fold_file_roundtrip(tmp_path: Path) -> None:
    records = train_records(50)
    folds = assign_folds(records, n_splits=5, seed=1)
    write_folds(tmp_path / "folds.csv", records, folds)
    rows = read_folds(tmp_path / "folds.csv")
    assert [r[2] for r in rows] == folds
    validate_fold_table(rows, records, 5)


@pytest.mark.parametrize(
    "tamper", ["duplicate", "missing", "label", "fold_number", "unstratified", "unknown"]
)
def test_modified_fold_tables_rejected(tamper: str) -> None:
    records = train_records(50)
    rows = [
        (r.image_id, r.label, f)
        for r, f in zip(records, assign_folds(records, n_splits=5, seed=1), strict=True)
    ]
    if tamper == "duplicate":
        rows.append(rows[0])
    elif tamper == "missing":
        rows.pop()
    elif tamper == "label":
        rows[0] = (rows[0][0], 1 - rows[0][1], rows[0][2])
    elif tamper == "fold_number":
        rows[0] = (rows[0][0], rows[0][1], 7)
    elif tamper == "unknown":
        rows[0] = ("train/REAL/zzz.jpg", rows[0][1], rows[0][2])
    else:
        rows = [(i, lab, 0 if lab == 1 else f) for i, lab, f in rows]
    with pytest.raises(IntegrityError):
        validate_fold_table(rows, records, 5)


def test_malformed_fold_file(tmp_path: Path) -> None:
    path = tmp_path / "folds.csv"
    path.write_text("image_id,label,fold\nx,notint,0\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="malformed"):
        read_folds(path)
    path.write_text("id,fold\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="columns"):
        read_folds(path)


def test_fold_generation_rejects_test_and_unsorted() -> None:
    with pytest.raises(IntegrityError, match="training records only"):
        assign_folds([*train_records(10), rec(99, "test")], n_splits=5, seed=1)
    with pytest.raises(IntegrityError, match="sorted"):
        assign_folds(list(reversed(train_records(10))), n_splits=5, seed=1)


def test_group_fold_spread() -> None:
    fold_of = {"a": 0, "b": 0, "c": 1, "d": 2}
    spread = group_fold_spread([["a", "b"], ["a", "c"], ["c", "d", "x"]], fold_of)
    assert spread == {
        "n_groups": 3,
        "n_groups_spanning_multiple_folds": 2,
        "n_images_in_spanning_groups": 5,
    }
    assert json.dumps(spread)
