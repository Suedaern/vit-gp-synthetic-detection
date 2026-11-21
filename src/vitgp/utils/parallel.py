"""Bounded, order-preserving parallel map for CPU/IO-bound per-file work.

``n_jobs == 1`` runs serially in-process (the reproducibility reference).
``n_jobs > 1`` uses a ``ProcessPoolExecutor`` with at most ``n_jobs`` workers;
results are returned in input order, so outputs do not depend on scheduling.
Functions must be top-level (picklable) because Windows uses ``spawn``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor


def bounded_map[T, R](
    fn: Callable[[T], R], items: Sequence[T], *, n_jobs: int = 1, chunksize: int = 256
) -> Iterator[R]:
    """Yield ``fn(item)`` for every item, in input order, with at most ``n_jobs`` processes.

    Arguments are validated eagerly (before iteration starts).
    """
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1, got {n_jobs}")
    if chunksize < 1:
        raise ValueError(f"chunksize must be >= 1, got {chunksize}")
    return (
        _serial(fn, items)
        if n_jobs == 1 or len(items) <= 1
        else _pooled(fn, items, n_jobs, chunksize)
    )


def _serial[T, R](fn: Callable[[T], R], items: Sequence[T]) -> Iterator[R]:
    for item in items:
        yield fn(item)


def _pooled[T, R](
    fn: Callable[[T], R], items: Sequence[T], n_jobs: int, chunksize: int
) -> Iterator[R]:
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        yield from pool.map(fn, items, chunksize=chunksize)
