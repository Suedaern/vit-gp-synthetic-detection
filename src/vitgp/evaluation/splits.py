"""Outer folds from immutable artifacts; inner folds from outer training partitions only.

* Protocol A: outer = ``folds/folds.csv``; inner = ``StratifiedKFold`` on the outer
  training partition.
* Protocol C: outer = ``group_folds/group_folds.csv``; inner = ``StratifiedGroupKFold``
  on the outer training partition with exact-duplicate groups (pixel SHA-256), so a
  duplicate group never spans an inner training/validation boundary either.

Inner seeds depend only on (protocol, outer fold, inner-fold count), never on the
model family, so every family sees identical inner folds. All index arrays are
global row indices into the training embedding matrix. Disjointness is asserted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from vitgp.data.folds import read_folds
from vitgp.data.index import load_train_index
from vitgp.data.manifest import manifest_sha256, verify_artifact
from vitgp.errors import IntegrityError
from vitgp.features.cache import load_train_embeddings
from vitgp.utils.seeding import derive_seed

FOLD_FILES = {"A": ("folds", "folds.csv"), "C": ("group_folds", "group_folds.csv")}


@dataclass(frozen=True)
class TrainingData:
    """Verified training embeddings aligned with labels, groups and outer folds."""

    X: np.ndarray  # memory-mapped float32 (n, d)
    y: np.ndarray  # int64, FAKE = 1
    groups: np.ndarray  # exact-duplicate group key per row (pixel SHA-256)
    folds: np.ndarray  # outer fold per row (0..K-1)
    image_ids: list[str]
    cache_manifest_sha256: str
    fold_manifest_sha256: str
    protocol: str


def load_training_data(
    dataset_dir: Path, cache_dir: Path, dataset_id: str, protocol: str
) -> TrainingData:
    """Load and cross-check embeddings, index and the protocol's outer fold artifact."""
    if protocol not in FOLD_FILES:
        raise ValueError(f"unknown protocol {protocol!r}")
    records = load_train_index(dataset_dir / "index", dataset_id)
    ids, X = load_train_embeddings(cache_dir, dataset_id)
    if ids != [r.image_id for r in records]:
        raise IntegrityError("embedding rows are not aligned with the training index")
    kind, name = FOLD_FILES[protocol]
    fold_dir = dataset_dir / kind
    verify_artifact(fold_dir, kind=kind, dataset_id=dataset_id)
    rows = read_folds(fold_dir / name)
    if [r[0] for r in rows] != ids:
        raise IntegrityError("fold rows are not aligned with the embedding rows")
    y = np.asarray([r.label for r in records], dtype=np.int64)
    if not np.array_equal(y, np.asarray([r[1] for r in rows])):
        raise IntegrityError("fold labels differ from index labels")
    return TrainingData(
        X=X,
        y=y,
        groups=np.asarray([r.pixel_sha256 for r in records]),
        folds=np.asarray([r[2] for r in rows], dtype=np.int64),
        image_ids=ids,
        cache_manifest_sha256=manifest_sha256(cache_dir),
        fold_manifest_sha256=manifest_sha256(fold_dir),
        protocol=protocol,
    )


def outer_split(folds: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    validation = np.flatnonzero(folds == k)
    train = np.flatnonzero(folds != k)
    if len(validation) == 0:
        raise IntegrityError(f"outer fold {k} is empty")
    return train, validation


def inner_seed(master_seed: int, protocol: str, outer_fold: int, n_inner: int) -> int:
    return derive_seed(
        master_seed, "inner_cv", f"protocol={protocol}", "outer", outer_fold, "k", n_inner
    )


def inner_splits(
    train_idx: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    n_inner: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner (train, validation) splits in global indices, drawn only from ``train_idx``."""
    y_sub = y[train_idx]
    placeholder = np.zeros((len(train_idx), 1))
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        parts = splitter.split(placeholder, y_sub)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        parts = splitter.split(placeholder, y_sub, groups[train_idx])
    out = [(train_idx[a], train_idx[b]) for a, b in parts]
    for inner_train, inner_val in out:
        assert_disjoint(inner_train, inner_val, "inner train/validation")
    return out


def assert_disjoint(a: np.ndarray, b: np.ndarray, what: str) -> None:
    if np.intersect1d(a, b).size:
        raise IntegrityError(f"{what} partitions overlap")


def assert_groups_not_split(a: np.ndarray, b: np.ndarray, groups: np.ndarray, what: str) -> None:
    if np.intersect1d(groups[a], groups[b]).size:
        raise IntegrityError(f"exact-duplicate groups cross the {what} boundary")


def stratified_subsample(
    idx: np.ndarray, y: np.ndarray, groups: np.ndarray | None, n: int, seed: int
) -> np.ndarray:
    """Seeded class-balanced subsample of ``idx`` (pilots only); keeps duplicate groups whole."""
    if n >= len(idx):
        return np.sort(idx)
    rng = np.random.default_rng(seed)
    labels = np.unique(y[idx])
    quota = {label: round(float(n * np.mean(y[idx] == label))) for label in labels}
    chosen: list[int] = []
    taken = dict.fromkeys(labels, 0)
    seen: set = set()
    members: dict = {}
    if groups is not None:
        for i in idx:
            members.setdefault(groups[i], []).append(int(i))
    for i in rng.permutation(idx):
        label = y[i]
        block = members.get(groups[i], [int(i)]) if groups is not None else [int(i)]
        key = groups[i] if groups is not None else int(i)
        if key in seen or taken[label] + len(block) > quota[label]:
            continue
        seen.add(key)
        chosen.extend(block)
        taken[label] += len(block)
        if all(taken[c] >= quota[c] for c in labels):
            break
    return np.sort(np.asarray(chosen, dtype=np.int64))
