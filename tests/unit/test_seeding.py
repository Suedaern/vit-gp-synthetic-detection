"""Name-based seed derivation."""

from __future__ import annotations

import random
import sys

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from vitgp.utils.seeding import (
    MAX_SEED,
    SEED_SCHEME,
    derive_rng,
    derive_seed,
    seed_global_rngs,
    seed_sequence,
)

MASTER = 20261121


def test_scheme_identifier() -> None:
    assert SEED_SCHEME == "vitgp-seedseq-v1"


def test_deterministic() -> None:
    assert derive_seed(MASTER, "folds") == derive_seed(MASTER, "folds")
    assert derive_seed(MASTER, "gp", "rep", 3) == derive_seed(MASTER, "gp", "rep", 3)


@pytest.mark.parametrize(
    ("master", "keys", "expected"),
    [
        (MASTER, ("folds",), 817879323),
        (0, ("folds",), 1063102097),
        (MASTER, ("gp", "rep", 0, "fold", 0), 2200735511),
    ],
)
def test_pinned_values(master, keys, expected) -> None:
    """Regression pins: scheme v1 values must never change (they identify past runs)."""
    assert derive_seed(master, *keys) == expected


def test_scheme_matches_its_specification() -> None:
    """Re-implement the documented scheme independently and compare."""
    import hashlib

    words = tuple(
        int.from_bytes(hashlib.sha256(tag).digest()[:8], "big") for tag in (b"s:gp", b"i:3")
    )
    seq = np.random.SeedSequence(entropy=MASTER, spawn_key=words)
    assert derive_seed(MASTER, "gp", 3) == int(seq.generate_state(1, dtype=np.uint32)[0])


def test_range_and_type() -> None:
    for i in range(200):
        seed = derive_seed(MASTER, "range", i)
        assert isinstance(seed, int)
        assert 0 <= seed <= MAX_SEED


def test_separation_between_components() -> None:
    keys = [
        ("folds",),
        ("gp",),
        ("mlp",),
        ("gp", "rep", 0),
        ("gp", "rep", 1),
        ("gp", "rep", 0, "fold", 0),
        ("gp", "rep", 0, "fold", 1),
        ("gp", "rep", 1, "fold", 0),
    ]
    seeds = [derive_seed(MASTER, *k) for k in keys]
    assert len(set(seeds)) == len(seeds)


def test_str_and_int_keys_distinct() -> None:
    assert derive_seed(MASTER, "1") != derive_seed(MASTER, 1)


def test_key_order_matters() -> None:
    assert derive_seed(MASTER, "a", "b") != derive_seed(MASTER, "b", "a")


def test_master_seed_matters() -> None:
    assert derive_seed(1, "folds") != derive_seed(2, "folds")


def test_independent_of_other_derivations() -> None:
    """Adding or reordering experiments must not change existing seeds."""
    before = derive_seed(MASTER, "gp", "rep", 2)
    for name in ["new_experiment", "another", "svm"]:
        derive_seed(MASTER, name)
    assert derive_seed(MASTER, "gp", "rep", 2) == before


def test_many_repetitions_are_unique() -> None:
    seeds = {derive_seed(MASTER, "gp", "rep", r, "fold", f) for r in range(50) for f in range(5)}
    assert len(seeds) == 250


def test_rng_streams_reproducible_and_distinct() -> None:
    a1 = derive_rng(MASTER, "stream", "a").random(5)
    a2 = derive_rng(MASTER, "stream", "a").random(5)
    b = derive_rng(MASTER, "stream", "b").random(5)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)


def test_seed_sequence_exposes_spawn_key() -> None:
    seq = seed_sequence(MASTER, "x", 1)
    assert seq.entropy == MASTER
    assert len(seq.spawn_key) == 2


def test_compatible_with_sklearn_random_state() -> None:
    seed = derive_seed(MASTER, "folds")
    X = np.zeros((20, 1))
    y = np.array([0, 1] * 10)
    split1 = [
        test.tolist() for _, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
    ]
    split2 = [
        test.tolist() for _, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
    ]
    assert split1 == split2


@pytest.mark.parametrize(
    ("master", "keys", "error"),
    [
        (-1, ("a",), ValueError),
        (2**32, ("a",), ValueError),
        (1.5, ("a",), TypeError),
        (True, ("a",), TypeError),
        (1, (), ValueError),
        (1, ("",), ValueError),
        (1, (True,), TypeError),
        (1, (1.0,), TypeError),
        (1, (None,), TypeError),
    ],
)
def test_invalid_inputs(master, keys, error) -> None:
    with pytest.raises(error):
        derive_seed(master, *keys)


def test_seed_global_rngs_without_torch(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    result = seed_global_rngs(123)
    assert result == {"python_random": True, "numpy_global": True, "torch": False}
    first = (random.random(), np.random.random())
    seed_global_rngs(123)
    assert first == (random.random(), np.random.random())


def test_seed_global_rngs_seeds_loaded_torch(monkeypatch) -> None:
    calls: list[int] = []

    class FakeTorch:
        @staticmethod
        def manual_seed(seed: int) -> None:
            calls.append(seed)

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    assert seed_global_rngs(7)["torch"] is True
    assert calls == [7]
