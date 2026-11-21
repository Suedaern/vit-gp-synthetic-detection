"""Structural introspection of gplearn programs.

gplearn stores a program as a flat *prefix-order* list whose elements are:
    * ``gplearn.functions._Function`` instances (internal nodes, with ``arity``),
    * ``int`` feature indices (terminal ``X<i>``),
    * ``float`` constants (terminal).

Complexity measures (all computed on the evolved tree, never on a simplified form):
    * ``node_count``: functions + terminals, identical to gplearn's ``length_``.
    * ``depth``: edges on the longest root-to-leaf path (a lone terminal has
      depth 0), identical to gplearn's ``depth_`` convention.
    * ``feature_indices``: sorted distinct embedding dimensions used.

PRIVATE API DEPENDENCY: gplearn exposes the fitted program only through the
private attribute ``SymbolicClassifier._program`` and the private class
``gplearn.functions._Function``. Both are pinned by ``gplearn==0.4.3`` and covered
by smoke tests; an upgrade must re-run them (see docs/compatibility_report.md).
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from gplearn.functions import _Function


@dataclass(frozen=True)
class ProgramComplexity:
    """Structural complexity of one symbolic program."""

    node_count: int
    depth: int
    feature_indices: tuple[int, ...]
    n_functions: int
    n_constants: int

    @property
    def n_distinct_features(self) -> int:
        return len(self.feature_indices)


def _classify(node: Any) -> str:
    if isinstance(node, _Function):
        return "function"
    if isinstance(node, bool):
        raise TypeError("bool is not a valid program node")
    if isinstance(node, numbers.Integral):
        return "feature"
    if isinstance(node, numbers.Real):
        return "constant"
    raise TypeError(f"unrecognised program node of type {type(node).__name__}: {node!r}")


def program_complexity(nodes: Sequence[Any]) -> ProgramComplexity:
    """Compute complexity measures from a prefix-order gplearn program list.

    The tree is traversed iteratively (no recursion limit for bloated programs)
    and validated: incomplete trees or trailing nodes raise ``ValueError``.
    """
    if len(nodes) == 0:
        raise ValueError("empty program")
    open_slots: list[int] = []  # remaining child slots of each open function
    max_depth = 0
    features: set[int] = set()
    n_functions = n_constants = 0
    for position, node in enumerate(nodes):
        if position > 0 and not open_slots:
            raise ValueError(f"trailing node at position {position}: program already complete")
        max_depth = max(max_depth, len(open_slots))
        kind = _classify(node)
        if kind == "function":
            if node.arity < 1:
                raise ValueError(f"function {node.name!r} has invalid arity {node.arity}")
            n_functions += 1
            open_slots.append(node.arity)
            continue
        if kind == "feature":
            index = int(node)
            if index < 0:
                raise ValueError(f"negative feature index {index}")
            features.add(index)
        else:
            n_constants += 1
        # a terminal fills one slot; completed functions fill their parent's slot
        while open_slots:
            open_slots[-1] -= 1
            if open_slots[-1] > 0:
                break
            open_slots.pop()
    if open_slots:
        raise ValueError("incomplete program: functions are missing arguments")
    return ProgramComplexity(
        node_count=len(nodes),
        depth=max_depth,
        feature_indices=tuple(sorted(features)),
        n_functions=n_functions,
        n_constants=n_constants,
    )


def fitted_program_nodes(estimator: Any) -> list[Any]:
    """Return the prefix-order node list of a fitted gplearn estimator's final program.

    Raises:
        ValueError: if the estimator has no fitted ``_program`` (private API).
    """
    program = getattr(estimator, "_program", None)
    if program is None or not hasattr(program, "program"):
        raise ValueError("estimator is not a fitted gplearn SymbolicClassifier/Regressor")
    return list(program.program)
