"""PHASE 7 final-evaluation building blocks: config, statistics, symbolic structure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import stats as sps

from vitgp.errors import ConfigError
from vitgp.final import stats
from vitgp.final.config import load_final_config
from vitgp.final.structure import describe, jaccard, linear_form, parse

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------- config
def test_repository_final_config_and_seeds() -> None:
    cfg = load_final_config(REPO / "configs/final/final_eval_v1.yaml")
    assert set(cfg.families) == {"linear_svm", "mlp", "rf", "gp"}
    assert cfg.families["gp"].repetitions == [0, 1, 2, 3, 4]
    assert all(cfg.families[f].repetitions == [0] for f in ("linear_svm", "mlp", "rf"))
    seeds = {cfg.model_seed(20261121, "gp", r) for r in range(5)}
    assert len(seeds) == 5
    assert cfg.bootstrap_seed(1, "A") != cfg.bootstrap_seed(1, "B")
    assert cfg.selection_seed(1) == cfg.selection_seed(1)


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"families": {"svm_rbf": {"search": "x", "repetitions": [0]}}}, "unapproved"),
        ({"families": {"gp": {"search": "x", "repetitions": [0, 0]}}}, "distinct"),
        ({"unknown": 1}, "Extra inputs"),
    ],
)
def test_final_config_rejects_invalid(tmp_path, patch, match) -> None:
    data = yaml.safe_load((REPO / "configs/final/final_eval_v1.yaml").read_text(encoding="utf-8"))
    data.update(patch)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_final_config(path)
    with pytest.raises(ConfigError, match="not found"):
        load_final_config(tmp_path / "missing.yaml")


# -------------------------------------------------------------------- stats
def test_nadeau_bengio_matches_manual_formula() -> None:
    d = [0.1, 0.2, 0.15, 0.12, 0.18]
    r = stats.nadeau_bengio(d, 80000, 20000)
    se = np.sqrt(np.var(d, ddof=1) * (1 / 5 + 0.25))
    t = sps.t.ppf(0.975, 4)
    assert r["mean"] == pytest.approx(np.mean(d))
    assert r["low"] == pytest.approx(np.mean(d) - t * se)
    assert r["p"] == pytest.approx(2 * sps.t.sf(np.mean(d) / se, 4))
    assert stats.nadeau_bengio([0.0, 0.0], 8, 2)["p"] == 1.0
    assert stats.nadeau_bengio([0.1, 0.1], 8, 2)["p"] == 0.0
    with pytest.raises(ValueError, match="two"):
        stats.nadeau_bengio([0.1], 8, 2)


def test_holm_adjustment() -> None:
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_stratified_bootstrap_preserves_class_counts_and_is_seeded() -> None:
    y = np.array([0] * 30 + [1] * 10)
    idx = stats.stratified_bootstrap_indices(y, 50, seed=3)
    assert idx.shape == (50, 40)
    assert all((y[row] == 1).sum() == 10 for row in idx)
    assert np.array_equal(idx, stats.stratified_bootstrap_indices(y, 50, seed=3))
    ci = stats.bootstrap_ci(np.arange(100.0), 50.0)
    assert ci["low"] < 50 < ci["high"]
    assert stats.bootstrap_difference_p(np.full(10, 1.0)) == 0.0
    assert stats.bootstrap_difference_p(np.array([-1.0, 1.0])) == 1.0
    acc = stats.replicate(lambda t, p, s: float((t == p).mean()), y, y, y.astype(float), idx[:3])
    assert np.allclose(acc, 1.0)


# ---------------------------------------------------------------- structure
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("add(X1, sub(X2, X1))", {2: 1}),
        ("neg(add(X3, X3))", {3: -2}),
        ("mul(0.5, add(X1, X1))", {1: 1}),
        ("div(X4, 2.0)", {4: 0.5}),
        ("add(X1, div(X2, 0.0005))", None),  # protected division -> constant 1
        ("abs(-2.0)", None),
    ],
)
def test_linear_forms_follow_gplearn_semantics(expr, expected) -> None:
    form = linear_form(parse(expr))
    assert form is not None
    coefs = {k: float(v) for k, v in form.items() if k is not None and v != 0}
    if expected is not None:
        assert coefs == expected
    if "0.0005" in expr:
        assert coefs == {1: 1.0}
        assert float(form[None]) == 1.0
    if expr.startswith("abs"):
        assert float(form[None]) == 2.0


@pytest.mark.parametrize("expr", ["mul(X1, X2)", "abs(X3)", "div(X1, X2)", "add(X1, mul(X2, X2))"])
def test_nonlinear_expressions(expr) -> None:
    assert linear_form(parse(expr)) is None
    assert describe(expr)["linear"] is False


def test_describe_counts_and_cancellation() -> None:
    d = describe("add(sub(X5, X5), add(X7, X7))")
    assert d["linear"] is True
    assert d["operators"]["add"] == 2
    assert d["operators"]["sub"] == 1
    assert d["effective_features"] == 1
    assert d["cancelled_features"] == 1
    assert d["integer_coefficients"] is True
    assert d["coefficients"] == [2.0]
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0


@pytest.mark.parametrize("bad", ["add(X1)", "foo(X1, X2)", "add(X1, X2) X3", "add X1"])
def test_parser_rejects_malformed(bad) -> None:
    with pytest.raises((ValueError, IndexError)):
        parse(bad)
