"""Sharded embedding cache: alignment, resume, corruption, fail-closed, isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cifake_fixture import make_tree
from vitgp.data.index import build_index_records
from vitgp.data.restricted import read_ledger
from vitgp.errors import DataError, IntegrityError, TestDataAccessError
from vitgp.features import cache as fc
from vitgp.features.model import ExtractionError

DIM = 16
IDENTITY = {"cache_schema_version": 1, "test": True}


def fake_embedder(images):
    """Deterministic embedding from pixel statistics."""
    out = []
    for img in images:
        a = np.asarray(img, dtype=np.float32)
        out.append(np.resize(np.concatenate([a.mean(axis=(0, 1)), a.std(axis=(0, 1))]), DIM))
    return np.asarray(out, dtype=np.float32)


class Interrupt(Exception):
    pass


@pytest.fixture
def dataset(tmp_path: Path, data_project):
    base = tmp_path / "tree"
    make_tree(base)
    root, records = build_index_records(base, data_project[2].dataset)
    return (
        root,
        [r for r in records if r.split == "train"],
        [r for r in records if r.split == "test"],
    )


def run(
    records, root, out: Path, embedder=fake_embedder, shard_size=7, batch_size=3, split="train"
):
    final_dir, work_dir = fc.split_dirs(out, "d1", "c1", split)
    shards = fc.extract_split(
        records,
        root,
        embedder,
        final_dir=final_dir,
        work_dir=work_dir,
        shard_size=shard_size,
        batch_size=batch_size,
        dim=DIM,
        identity=IDENTITY,
    )
    summary = fc.consolidate(
        records,
        final_dir=final_dir,
        work_dir=work_dir,
        shard_size=shard_size,
        dim=DIM,
        kind=f"embeddings_{split}",
        dataset_id="d1",
        config_hash="0" * 64,
        git=None,
        parameters=IDENTITY,
        inputs={},
    )
    return final_dir, work_dir, shards, summary


def test_complete_cache_is_aligned_and_valid(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    final_dir, work_dir, shards, summary = run(train, root, tmp_path / "features")
    assert shards == {"n_shards": 5, "shards_resumed": 0, "shards_computed": 5}
    assert summary["shape"] == [30, DIM]
    assert not work_dir.exists()  # shards removed after consolidation
    ids = [r.image_id for r in train]
    result = fc.validate_cache(
        final_dir, kind="embeddings_train", dataset_id="d1", expected_ids=ids, dim=DIM
    )
    assert result["dtype"] == "float32"
    loaded_ids, array = fc.load_train_embeddings(final_dir, "d1")
    assert loaded_ids == ids
    assert isinstance(array, np.memmap)
    expected = fake_embedder([fc._load_rgb(root / r.relpath, r.image_id) for r in train])
    np.testing.assert_array_equal(np.asarray(array), expected)  # row i <-> image i


def test_resume_after_interruption(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    calls = {"n": 0}

    def flaky(images):
        calls["n"] += 1
        if calls["n"] == 8:  # dies inside shard 3
            raise Interrupt
        return fake_embedder(images)

    final_dir, work_dir = fc.split_dirs(tmp_path / "f", "d1", "c1", "train")
    with pytest.raises(Interrupt):
        fc.extract_split(
            train,
            root,
            flaky,
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=7,
            batch_size=3,
            dim=DIM,
            identity=IDENTITY,
        )
    assert not final_dir.exists()
    done = sorted(p.name for p in work_dir.glob("shard_*.json"))
    assert done == ["shard_00000.json", "shard_00001.json"]
    resumed = fc.extract_split(
        train,
        root,
        fake_embedder,
        final_dir=final_dir,
        work_dir=work_dir,
        shard_size=7,
        batch_size=3,
        dim=DIM,
        identity=IDENTITY,
    )
    assert resumed["shards_resumed"] == 2
    assert resumed["shards_computed"] == 3
    with pytest.raises(IntegrityError, match="incomplete"):  # consolidation needs every shard
        fc.consolidate(
            list(train),
            final_dir=final_dir,
            work_dir=tmp_path / "empty",
            shard_size=7,
            dim=DIM,
            kind="embeddings_train",
            dataset_id="d1",
            config_hash="0" * 64,
            git=None,
            parameters={},
            inputs={},
        )
    fc.consolidate(
        train,
        final_dir=final_dir,
        work_dir=work_dir,
        shard_size=7,
        dim=DIM,
        kind="embeddings_train",
        dataset_id="d1",
        config_hash="0" * 64,
        git=None,
        parameters={},
        inputs={},
    )
    reference, _, _, _ = run(train, root, tmp_path / "reference")
    np.testing.assert_array_equal(
        np.load(final_dir / fc.EMBEDDINGS_NAME), np.load(reference / fc.EMBEDDINGS_NAME)
    )


def test_corrupted_shard_is_recomputed(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    final_dir, work_dir = fc.split_dirs(tmp_path / "f", "d1", "c1", "train")
    kwargs = {
        "final_dir": final_dir,
        "work_dir": work_dir,
        "shard_size": 7,
        "batch_size": 3,
        "dim": DIM,
        "identity": IDENTITY,
    }
    fc.extract_split(train, root, fake_embedder, **kwargs)
    shard = work_dir / "shard_00002.npy"
    shard.write_bytes(shard.read_bytes()[:-8] + b"\0" * 8)
    again = fc.extract_split(train, root, fake_embedder, **kwargs)
    assert again["shards_computed"] == 1
    assert again["shards_resumed"] == 4


def test_work_dir_of_other_identity_rejected(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    final_dir, work_dir = fc.split_dirs(tmp_path / "f", "d1", "c1", "train")
    fc.extract_split(
        train[:5],
        root,
        fake_embedder,
        final_dir=final_dir,
        work_dir=work_dir,
        shard_size=7,
        batch_size=3,
        dim=DIM,
        identity=IDENTITY,
    )
    with pytest.raises(DataError, match="different extraction identity"):
        fc.extract_split(
            train[:5],
            root,
            fake_embedder,
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=7,
            batch_size=3,
            dim=DIM,
            identity={"other": 1},
        )


def test_completed_cache_is_never_overwritten(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    final_dir, work_dir, _, _ = run(train, root, tmp_path / "f")
    with pytest.raises(DataError, match="already complete"):
        fc.extract_split(
            train,
            root,
            fake_embedder,
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=7,
            batch_size=3,
            dim=DIM,
            identity=IDENTITY,
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_embeddings_fail_closed(dataset, tmp_path: Path, bad) -> None:
    root, train, _ = dataset

    def broken(images):
        out = fake_embedder(images)
        out[0, 0] = bad
        return out

    final_dir, work_dir = fc.split_dirs(tmp_path / "f", "d1", "c1", "train")
    with pytest.raises(ExtractionError, match="non-finite"):
        fc.extract_split(
            train,
            root,
            broken,
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=7,
            batch_size=3,
            dim=DIM,
            identity=IDENTITY,
        )
    assert not list(work_dir.glob("shard_*.json"))


def test_wrong_shape_fails_closed(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    final_dir, work_dir = fc.split_dirs(tmp_path / "f", "d1", "c1", "train")
    with pytest.raises(ExtractionError, match="shape"):
        fc.extract_split(
            train,
            root,
            lambda imgs: np.zeros((len(imgs), DIM + 1), np.float32),
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=7,
            batch_size=3,
            dim=DIM,
            identity=IDENTITY,
        )


def test_unreadable_image_is_reported(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    (root / train[4].relpath).write_bytes(b"broken")
    final_dir, work_dir = fc.split_dirs(tmp_path / "f", "d1", "c1", "train")
    with pytest.raises(
        ExtractionError, match=train[4].image_id.replace("(", r"\(").replace(")", r"\)")
    ):
        fc.extract_split(
            train,
            root,
            fake_embedder,
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=7,
            batch_size=3,
            dim=DIM,
            identity=IDENTITY,
        )


@pytest.mark.parametrize("tamper", ["array", "ids_order", "manifest"])
def test_corrupted_cache_detected(dataset, tmp_path: Path, tamper: str) -> None:
    root, train, _ = dataset
    final_dir, _, _, _ = run(train, root, tmp_path / "f")
    ids = [r.image_id for r in train]
    if tamper == "array":
        path = final_dir / fc.EMBEDDINGS_NAME
        data = bytearray(path.read_bytes())
        data[-5] ^= 0xFF
        path.write_bytes(bytes(data))
    elif tamper == "ids_order":
        ids = list(reversed(ids))  # cache no longer aligned with this "index"
    else:
        (final_dir / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(IntegrityError):
        fc.validate_cache(
            final_dir, kind="embeddings_train", dataset_id="d1", expected_ids=ids, dim=DIM
        )


def test_unsorted_records_rejected(dataset, tmp_path: Path) -> None:
    root, train, _ = dataset
    final_dir, work_dir = fc.split_dirs(tmp_path / "f", "d1", "c1", "train")
    with pytest.raises(IntegrityError, match="sorted"):
        fc.extract_split(
            list(reversed(train)),
            root,
            fake_embedder,
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=7,
            batch_size=3,
            dim=DIM,
            identity=IDENTITY,
        )


def test_train_test_cache_isolation(dataset, tmp_path: Path) -> None:
    root, _, test = dataset
    final_dir, _, _, _ = run(test, root, tmp_path / "f", split="test")
    assert final_dir.parts[-2:] == ("restricted", "test")
    with pytest.raises(IntegrityError, match="restricted"):
        fc.load_train_embeddings(final_dir, "d1")
    with pytest.raises(TestDataAccessError):
        fc.validate_cache(
            final_dir,
            kind="embeddings_test",
            dataset_id="d1",
            expected_ids=[t.image_id for t in test],
            dim=DIM,
        )
    ledger = tmp_path / "ledger.jsonl"
    for purpose in ("training", "final_evaluation", "pca"):
        with pytest.raises(TestDataAccessError, match="not approved"):
            fc.load_test_embeddings(
                final_dir, "d1", purpose=purpose, ledger=ledger, project_root=tmp_path
            )
    assert not ledger.exists()
    ids, array = fc.load_test_embeddings(
        final_dir, "d1", purpose="feature_extraction", ledger=ledger, project_root=tmp_path
    )
    assert len(ids) == len(test)
    assert array.shape == (len(test), DIM)
    assert [e["resource"] for e in read_ledger(ledger)] == ["test_embeddings"]


def test_cache_id_depends_on_identity() -> None:
    a = fc.cache_id({"revision": "x", "batch_size": 16})
    assert a == fc.cache_id({"batch_size": 16, "revision": "x"})
    assert a != fc.cache_id({"revision": "x", "batch_size": 32})
    assert len(a) == 16
    with pytest.raises(ValueError, match="split"):
        fc.split_dirs(Path("x"), "d", "c", "validation")


def test_embedding_stats_rejects_non_finite() -> None:
    with pytest.raises(IntegrityError, match="non-finite"):
        fc.embedding_stats(np.asarray([[1.0, np.nan]], dtype=np.float32))
    stats = fc.embedding_stats(np.asarray([[3.0, 4.0]], dtype=np.float32))
    assert stats["l2_norm_mean"] == 5.0
    assert json.dumps(stats)
