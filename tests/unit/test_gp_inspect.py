"""Program complexity on hand-constructed gplearn programs."""

from __future__ import annotations

import numpy as np
import pytest
from gplearn.functions import _function_map
from gplearn.genetic import SymbolicClassifier

from vitgp.gp import fitted_program_nodes, program_complexity

ADD, SUB, MUL, DIV = (_function_map[n] for n in ("add", "sub", "mul", "div"))
ABS, NEG = _function_map["abs"], _function_map["neg"]


def test_single_feature_terminal() -> None:
    c = program_complexity([5])
    assert (c.node_count, c.depth, c.feature_indices) == (1, 0, (5,))
    assert c.n_distinct_features == 1


def test_single_constant_terminal() -> None:
    c = program_complexity([0.25])
    assert (c.node_count, c.depth, c.feature_indices, c.n_constants) == (1, 0, (), 1)


def test_binary_function() -> None:
    # add(X0, X1)
    c = program_complexity([ADD, 0, 1])
    assert (c.node_count, c.depth, c.feature_indices, c.n_functions) == (3, 1, (0, 1), 1)


def test_nested_program() -> None:
    # sub(mul(X3, abs(X7)), div(neg(X3), 0.5))
    nodes = [SUB, MUL, 3, ABS, 7, DIV, NEG, 3, 0.5]
    c = program_complexity(nodes)
    assert c.node_count == 9
    assert c.depth == 3  # sub -> mul -> abs -> X7  and  sub -> div -> neg -> X3
    assert c.feature_indices == (3, 7)  # X3 counted once
    assert c.n_functions == 5
    assert c.n_constants == 1


def test_left_deep_chain() -> None:
    nodes = [NEG] * 5000 + [42]  # deep enough to break naive recursion
    c = program_complexity(nodes)
    assert c.depth == 5000
    assert c.feature_indices == (42,)


def test_numpy_scalar_nodes_accepted() -> None:
    c = program_complexity([ADD, np.int64(2), np.float64(0.1)])
    assert c.feature_indices == (2,)
    assert c.n_constants == 1


@pytest.mark.parametrize(
    ("nodes", "error", "fragment"),
    [
        ([], ValueError, "empty"),
        ([ADD, 0], ValueError, "incomplete"),
        ([ADD, 0, 1, 2], ValueError, "trailing"),
        ([0, 1], ValueError, "trailing"),
        ([ADD, -1, 0], ValueError, "negative"),
        ([ADD, True, 0], TypeError, "bool"),
        ([ADD, "X0", 0], TypeError, "unrecognised"),
    ],
)
def test_malformed_programs(nodes, error, fragment) -> None:
    with pytest.raises(error, match=fragment):
        program_complexity(nodes)


def test_unfitted_estimator_rejected() -> None:
    with pytest.raises(ValueError, match="not a fitted"):
        fitted_program_nodes(SymbolicClassifier())
