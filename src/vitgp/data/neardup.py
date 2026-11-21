"""Exact Hamming-distance search over 64-bit perceptual hashes.

Multi-index hashing: the 64 bits are split into ``T + 1`` contiguous chunks.
If two hashes differ in at most ``T`` bits, at least one chunk is identical
(pigeonhole principle), so comparing only items that share a chunk value finds
*every* pair with distance <= T. The result is exact, not approximate, and is
tested against brute force.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_BLOCK = 2048


def _layout(threshold: int) -> list[tuple[int, int]]:
    """(shift, width) of ``threshold + 1`` chunks covering 64 bits, MSB first."""
    m = threshold + 1
    base, extra = divmod(64, m)
    widths = [base + (1 if i < extra else 0) for i in range(m)]
    layout, shift = [], 64
    for width in widths:
        shift -= width
        layout.append((shift, width))
    return layout


def _keys(hashes: np.ndarray, shift: int, width: int) -> np.ndarray:
    mask = np.uint64((1 << width) - 1) if width < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    return (hashes >> np.uint64(shift)) & mask


def hamming(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    return np.bitwise_count(
        np.bitwise_xor(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64))
    )


def as_hash_array(values) -> np.ndarray:
    return np.asarray([int(v) for v in values], dtype=np.uint64)


def near_pairs(hashes: np.ndarray, threshold: int) -> np.ndarray:
    """All pairs ``(i, j, d)`` with ``i < j`` and Hamming distance ``d <= threshold``.

    Returns an ``int64`` array of shape ``(k, 3)`` sorted by ``(i, j)``.
    """
    if not 0 <= threshold < 64:
        raise ValueError("threshold must be in [0, 63]")
    hashes = np.asarray(hashes, dtype=np.uint64)
    n = len(hashes)
    found: list[np.ndarray] = []
    for shift, width in _layout(threshold):
        keys = _keys(hashes, shift, width)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        cuts = np.flatnonzero(np.diff(sorted_keys)) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [n]))
        for start, end in zip(starts, ends, strict=True):
            if end - start < 2:
                continue
            members = np.sort(order[start:end])
            member_hashes = hashes[members]
            for offset in range(0, len(members), _BLOCK):
                rows = members[offset : offset + _BLOCK]
                dist = np.bitwise_count(
                    member_hashes[offset : offset + _BLOCK, None] ^ member_hashes[None, :]
                )
                keep = (dist <= threshold) & (rows[:, None] < members[None, :])
                r, c = np.nonzero(keep)
                if len(r):
                    found.append(
                        np.stack([rows[r], members[c], dist[r, c].astype(np.int64)], axis=1)
                    )
    if not found:
        return np.empty((0, 3), dtype=np.int64)
    pairs = np.concatenate(found).astype(np.int64)
    codes = pairs[:, 0] * n + pairs[:, 1]
    _, unique = np.unique(codes, return_index=True)
    return pairs[unique]


def min_distance_to_reference(
    query: np.ndarray, reference: np.ndarray, threshold: int
) -> np.ndarray:
    """For each query hash, the minimum distance to any reference hash if <= threshold.

    Entries with no reference within ``threshold`` are ``threshold + 1``.
    """
    query = np.asarray(query, dtype=np.uint64)
    reference = np.asarray(reference, dtype=np.uint64)
    best = np.full(len(query), threshold + 1, dtype=np.int64)
    for shift, width in _layout(threshold):
        ref_keys = _keys(reference, shift, width)
        order = np.argsort(ref_keys, kind="stable")
        sorted_keys = ref_keys[order]
        q_keys = _keys(query, shift, width)
        lo = np.searchsorted(sorted_keys, q_keys, side="left")
        hi = np.searchsorted(sorted_keys, q_keys, side="right")
        for qi in np.flatnonzero(hi > lo):
            candidates = reference[order[lo[qi] : hi[qi]]]
            d = int(np.bitwise_count(candidates ^ query[qi]).min())
            if d < best[qi]:
                best[qi] = d
    return best


def components(n: int, pairs: np.ndarray) -> list[list[int]]:
    """Connected components (size >= 2) of the graph defined by ``pairs``, sorted."""
    if len(pairs) == 0:
        return []
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    groups: dict[int, list[int]] = {}
    for node in np.unique(pairs[:, :2]):
        groups.setdefault(int(labels[node]), []).append(int(node))
    return sorted((sorted(g) for g in groups.values() if len(g) >= 2), key=lambda g: g[0])
