"""Centralised, name-based seed derivation (scheme ``vitgp-seedseq-v1``).

Every component seed is derived from the configured master seed and a tuple of
*names*, e.g. ``derive_seed(master, "folds")`` or
``derive_seed(master, "gp", "parsimony=0.001", "rep", 3, "fold", 2)``.

Scheme ``vitgp-seedseq-v1``:
    1. Each key is tagged by type (``"s:<str>"`` or ``"i:<int>"``) so that the
       string ``"1"`` and the integer ``1`` are distinct.
    2. The tag's SHA-256 digest is truncated to 64 bits -> one spawn-key word.
    3. ``numpy.random.SeedSequence(entropy=master_seed, spawn_key=words)``.
    4. Integer seeds are the first ``uint32`` of ``generate_state`` and are
       therefore valid for NumPy, scikit-learn (``< 2**32``), gplearn and PyTorch.

Because derivation depends only on (master seed, key tuple), adding, removing
or reordering other experiments never changes an existing component's seed.
This is in contrast to sequential ``SeedSequence.spawn``, which is order-dependent.

No bitwise reproducibility across platforms or library versions is promised by
seeding alone; it only guarantees identical seed *values*.
"""

from __future__ import annotations

import hashlib
import random
import sys
from typing import Any

import numpy as np

SEED_SCHEME = "vitgp-seedseq-v1"
MAX_SEED = 2**32 - 1

Key = str | int


def _validate_master_seed(master_seed: Any) -> int:
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise TypeError(f"master_seed must be int, got {type(master_seed).__name__}")
    if not 0 <= master_seed <= MAX_SEED:
        raise ValueError(f"master_seed must be in [0, {MAX_SEED}], got {master_seed}")
    return master_seed


def _key_word(key: Key) -> int:
    if isinstance(key, bool):
        raise TypeError("bool keys are ambiguous; use a descriptive string instead")
    if isinstance(key, int):
        tag = f"i:{key}"
    elif isinstance(key, str):
        if not key:
            raise ValueError("seed keys must be non-empty strings")
        tag = f"s:{key}"
    else:
        raise TypeError(f"seed keys must be str or int, got {type(key).__name__}")
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def seed_sequence(master_seed: int, *keys: Key) -> np.random.SeedSequence:
    """Return the ``SeedSequence`` for the named component ``keys``."""
    master_seed = _validate_master_seed(master_seed)
    if not keys:
        raise ValueError("at least one key is required so that every seed is namespaced")
    return np.random.SeedSequence(entropy=master_seed, spawn_key=tuple(_key_word(k) for k in keys))


def derive_seed(master_seed: int, *keys: Key) -> int:
    """Derive a deterministic integer seed in ``[0, 2**32 - 1]`` for ``keys``."""
    return int(seed_sequence(master_seed, *keys).generate_state(1, dtype=np.uint32)[0])


def derive_rng(master_seed: int, *keys: Key) -> np.random.Generator:
    """Return an independent ``numpy.random.Generator`` for ``keys``."""
    return np.random.default_rng(seed_sequence(master_seed, *keys))


def seed_global_rngs(seed: int) -> dict[str, bool]:
    """Seed Python's ``random`` and NumPy's legacy global RNG (and PyTorch if loaded).

    Prefer passing explicit seeds/generators to components; this is a safety net
    for third-party code that uses global state. PyTorch is seeded only if it has
    already been imported, so calling this never triggers a heavy import.

    Returns:
        Which generators were seeded.
    """
    seed = _validate_master_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    seeded = {"python_random": True, "numpy_global": True, "torch": False}
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        seeded["torch"] = True
    return seeded
