"""Exploratory structural analysis of saved GP expressions (no training, no data access).

Exact symbolic reduction under gplearn 0.4.3 semantics (``gplearn.functions``): ``add``, ``sub``,
``neg`` are linear; ``mul`` is linear only if one argument is constant; protected ``div`` returns
``x1 / x2`` if ``|x2| > 0.001`` else ``1`` and is linear only for a constant denominator;
``abs`` is linear only for a constant argument. Any other combination is classified non-linear.
This concerns the *score expression*; the classifier output is ``sigmoid(score)``, which is
monotone, so a linear score gives a linear decision boundary (score = 0 <=> probability = 0.5),
but the probability itself is not linear.

Limitation: gplearn prints constants with three decimals, so constant values parsed from saved
expressions are rounded. Linearity classification is unaffected; coefficients are exact only for
constant-free programs.
"""

from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction
from typing import Any

OPERATORS = ("add", "sub", "mul", "div", "abs", "neg")
ADDITIVE = ("add", "sub", "neg")
_TOKEN = re.compile(r"\s*(add|sub|mul|div|abs|neg|X\d+|-?\d+(?:\.\d+)?(?:e-?\d+)?|\(|\)|,)")
_PROTECTED_DIV = Fraction(1, 1000)

Tree = tuple[str, Any]
Linear = dict[int | None, Fraction]


def parse(expression: str) -> Tree:
    """Parse a gplearn program string into ``(op, [args])``, ``("x", i)`` or ``("c", value)``."""
    tokens = _TOKEN.findall(expression)
    if "".join(tokens) != expression.replace(" ", ""):
        raise ValueError(f"unparseable expression: {expression[:80]}")
    pos = 0

    def node() -> Tree:
        nonlocal pos
        token = tokens[pos]
        pos += 1
        if token in OPERATORS:
            if tokens[pos] != "(":
                raise ValueError("expected '('")
            pos += 1
            args = [node()]
            while tokens[pos] == ",":
                pos += 1
                args.append(node())
            if tokens[pos] != ")":
                raise ValueError("expected ')'")
            pos += 1
            arity = 1 if token in ("abs", "neg") else 2
            if len(args) != arity:
                raise ValueError(f"{token} expects {arity} arguments")
            return (token, args)
        if token.startswith("X"):
            return ("x", int(token[1:]))
        return ("c", Fraction(token))

    tree = node()
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    return tree


def linear_form(tree: Tree) -> Linear | None:
    """Exact linear form ``{feature: coefficient, None: intercept}`` or ``None`` if non-linear."""
    kind = tree[0]
    if kind == "x":
        return {tree[1]: Fraction(1)}
    if kind == "c":
        return {None: tree[1]}
    args = [linear_form(a) for a in tree[1]]
    if any(a is None for a in args):
        return None
    if kind == "neg":
        return {k: -v for k, v in args[0].items()}
    if kind in ("add", "sub"):
        out = dict(args[0])
        for k, v in args[1].items():
            out[k] = out.get(k, Fraction(0)) + (v if kind == "add" else -v)
        return out
    constant = [set(a) <= {None} for a in args]
    if kind == "mul" and any(constant):
        c = args[0 if constant[0] else 1].get(None, Fraction(0))
        other = args[1 if constant[0] else 0]
        return {k: v * c for k, v in other.items()}
    if kind == "div" and constant[1]:
        c = args[1].get(None, Fraction(0))
        if abs(c) <= _PROTECTED_DIV:
            return {None: Fraction(1)}
        return {k: v / c for k, v in args[0].items()}
    if kind == "abs" and constant[0]:
        return {None: abs(args[0].get(None, Fraction(0)))}
    return None


def describe(expression: str) -> dict[str, Any]:
    """Operator counts, linearity, effective features and coefficients of one program."""
    ops = Counter(re.findall(r"\b(add|sub|mul|div|abs|neg)\(", expression))
    form = linear_form(parse(expression))
    features = {int(i) for i in re.findall(r"X(\d+)", expression)}
    out: dict[str, Any] = {
        "operators": {op: ops.get(op, 0) for op in OPERATORS},
        "n_operators": sum(ops.values()),
        "features": sorted(features),
        "linear": form is not None,
    }
    if form is not None:
        coefs = {k: v for k, v in form.items() if k is not None and v != 0}
        out.update(
            effective_features=len(coefs),
            cancelled_features=len(features) - len(coefs),
            coefficients=[float(v) for v in coefs.values()],
            integer_coefficients=all(v.denominator == 1 for v in coefs.values()),
            intercept=float(form.get(None, Fraction(0))),
        )
    return out


def jaccard(a: set[int], b: set[int]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0
