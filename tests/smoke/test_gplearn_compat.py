"""gplearn compatibility gate (PHASE 1).

Compatibility smoke tests on a tiny deterministic synthetic dataset. These are
NOT research experiments: populations and generations are deliberately small
and no performance claim is derived from them.

Each test documents an observed behaviour of the installed gplearn version;
source references are in docs/compatibility_report.md.
"""

from __future__ import annotations

import pickle
import re

import joblib
import numpy as np
import pytest
from gplearn.fitness import _fitness_map
from gplearn.functions import _function_map
from gplearn.genetic import SymbolicClassifier
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from vitgp.gp import fitted_program_nodes, program_complexity

pytestmark = pytest.mark.smoke

FUNCTION_SET = ("add", "sub", "mul", "div", "abs", "neg")
SEED = 7
SMALL = {"population_size": 100, "generations": 5, "tournament_size": 10}

EXPECTED_PARAMS = {
    "class_weight", "const_range", "feature_names", "function_set", "generations",
    "init_depth", "init_method", "low_memory", "max_samples", "metric", "n_jobs",
    "p_crossover", "p_hoist_mutation", "p_point_mutation", "p_point_replace",
    "p_subtree_mutation", "parsimony_coefficient", "population_size", "random_state",
    "stopping_criteria", "tournament_size", "transformer", "verbose", "warm_start",
}  # fmt: skip


def make_gp(**overrides) -> SymbolicClassifier:
    params = {
        **SMALL,
        "function_set": FUNCTION_SET,
        "parsimony_coefficient": 0.001,
        "random_state": SEED,
        "n_jobs": 1,
    }
    params.update(overrides)
    return SymbolicClassifier(**params)


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=400, n_features=8, n_informative=3, n_redundant=0, random_state=0
    )
    return StandardScaler().fit_transform(X), y


@pytest.fixture(scope="module")
def fitted(data) -> SymbolicClassifier:
    X, y = data
    return make_gp().fit(X, y)


def final_population(est: SymbolicClassifier) -> list:
    population = [p for p in est._programs[-1] if p is not None]
    assert len(population) == est.population_size
    return population


def reference_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Independent re-implementation of the documented gplearn log loss (eps=1e-15)."""
    eps = 1e-15
    p_clipped = np.clip(p, eps, 1 - eps)
    q_clipped = np.clip(1 - p, eps, 1 - eps)
    return float(np.mean(-(y * np.log(p_clipped) + (1 - y) * np.log(q_clipped))))


# ------------------------------------------------------------------ 1. import / API
def test_01_import_and_instantiate() -> None:
    est = make_gp()
    assert est.get_params()["function_set"] == FUNCTION_SET
    assert est.get_params()["metric"] == "log loss"
    assert est.get_params()["transformer"] == "sigmoid"


def test_public_parameter_surface_is_pinned() -> None:
    """No max depth / max length parameter exists; any API change must be reviewed."""
    assert set(SymbolicClassifier().get_params()) == EXPECTED_PARAMS


def test_only_log_loss_supported_for_classification(data) -> None:
    X, y = data
    with pytest.raises(ValueError, match="Unsupported metric"):
        make_gp(metric="mse").fit(X, y)


# ------------------------------------------------------------------ 2-4. fit/predict
def test_02_fit_completes(fitted, data) -> None:
    X, _ = data
    assert fitted.n_features_in_ == X.shape[1]
    np.testing.assert_array_equal(fitted.classes_, [0, 1])
    assert len(fitted.run_details_["generation"]) == SMALL["generations"]


def test_03_predict_returns_binary_labels(fitted, data) -> None:
    X, _ = data
    labels = fitted.predict(X)
    assert labels.shape == (X.shape[0],)
    assert set(np.unique(labels)) <= {0, 1}


def test_04_predict_proba_is_valid(fitted, data) -> None:
    X, _ = data
    proba = fitted.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    assert np.all(np.isfinite(proba))
    assert np.all((proba >= 0) & (proba <= 1))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    # predict = argmax over [P(0), P(1)]; an exact tie (P=0.5) resolves to class 0.
    np.testing.assert_array_equal(fitted.predict(X), (proba[:, 1] > proba[:, 0]).astype(int))


def test_04b_proba_is_sigmoid_of_program_output(fitted, data) -> None:
    X, _ = data
    raw = fitted._program.execute(X)
    np.testing.assert_allclose(fitted.predict_proba(X)[:, 1], 1 / (1 + np.exp(-raw)))


# ------------------------------------------------------------------ 5. metrics
def test_05_roc_auc_and_log_loss_computable(fitted, data) -> None:
    X, y = data
    p1 = fitted.predict_proba(X)[:, 1]
    assert 0.0 <= roc_auc_score(y, p1) <= 1.0
    assert np.isfinite(log_loss(y, p1))


def test_05b_raw_fitness_is_training_log_loss(fitted, data) -> None:
    """With max_samples=1.0, raw fitness = log loss of sigmoid(program) on ALL training rows."""
    X, y = data
    p1 = fitted.predict_proba(X)[:, 1]
    assert fitted._program.raw_fitness_ == pytest.approx(reference_log_loss(y, p1), rel=1e-12)
    assert fitted._program.raw_fitness_ == pytest.approx(log_loss(y, p1), rel=1e-9)
    # Observed: with max_samples=1.0 the attribute is never created (not merely None).
    assert not hasattr(fitted._program, "oob_fitness_")
    assert all(np.isnan(fitted.run_details_["best_oob_fitness"]))


# ------------------------------------------------------------------ 6-8. structure
def test_06_program_can_be_extracted(fitted) -> None:
    expression = str(fitted._program)
    assert expression
    assert fitted_program_nodes(fitted) == list(fitted._program.program)


def test_07_length_and_depth_match_gplearn(fitted) -> None:
    for program in final_population(fitted):
        complexity = program_complexity(program.program)
        assert complexity.node_count == program.length_ == len(program.program)
        assert complexity.depth == program.depth_


def test_08_feature_indices_are_reliable(fitted, data) -> None:
    X, _ = data
    for program in final_population(fitted):
        from_string = sorted({int(m) for m in re.findall(r"\bX(\d+)\b", str(program))})
        complexity = program_complexity(program.program)
        assert list(complexity.feature_indices) == from_string
        assert all(0 <= i < X.shape[1] for i in complexity.feature_indices)


# ------------------------------------------------------------------ 9. function set
def test_09_only_configured_functions_used(fitted) -> None:
    for program in final_population(fitted):
        names = {node.name for node in program.program if hasattr(node, "arity")}
        assert names <= set(FUNCTION_SET)


def test_09b_function_semantics() -> None:
    a = np.array([3.0, -2.0, 0.0, 1.5])
    b = np.array([2.0, 4.0, -1.0, 0.5])
    np.testing.assert_array_equal(_function_map["add"](a, b), a + b)
    np.testing.assert_array_equal(_function_map["sub"](a, b), a - b)
    np.testing.assert_array_equal(_function_map["mul"](a, b), a * b)
    np.testing.assert_array_equal(_function_map["abs"](a), np.abs(a))
    np.testing.assert_array_equal(_function_map["neg"](a), -a)
    assert {n: _function_map[n].arity for n in FUNCTION_SET} == {
        "add": 2, "sub": 2, "mul": 2, "div": 2, "abs": 1, "neg": 1
    }  # fmt: skip


def test_09c_protected_division() -> None:
    """div(x1, x2) = x1/x2 if |x2| > 0.001 else 1.0 (strict inequality)."""
    div = _function_map["div"]
    x1 = np.full(7, 5.0)
    x2 = np.array([0.0, 0.001, -0.001, 0.0005, 0.0011, -0.0011, 2.0])
    expected = np.array([1.0, 1.0, 1.0, 1.0, 5.0 / 0.0011, 5.0 / -0.0011, 2.5])
    np.testing.assert_allclose(div(x1, x2), expected)


def test_09d_overflow_is_not_protected() -> None:
    """Only division is protected; mul/add/sub can overflow to inf and inf-inf to NaN."""
    big = np.array([1e200])
    mul, sub = _function_map["mul"], _function_map["sub"]
    with np.errstate(over="ignore", invalid="ignore"):
        product = mul(big, big)
        assert np.isinf(product).all()
        assert np.isnan(sub(product, product)).all()


def test_09e_nan_predictions_give_nan_fitness_and_win_argmin() -> None:
    """Observed hazard: NaN raw fitness and NumPy argmin selecting NaN.

    gplearn selects with np.argmin for minimised metrics (tournament and final
    selection). np.argmin returns the index of the first NaN, so a program whose
    output contains NaN would be preferred. Monitoring is required in PHASE 5.
    """
    metric = _fitness_map["log loss"]
    y = np.array([0.0, 1.0])
    assert np.isnan(metric(y, np.array([np.nan, 0.5]), np.ones(2)))
    assert np.argmin([0.5, np.nan, 0.3]) == 1


# ------------------------------------------------------------------ 10. parsimony
def test_10a_log_loss_is_minimised() -> None:
    metric = _fitness_map["log loss"]
    assert metric.greater_is_better is False
    assert metric.sign == -1


@pytest.mark.parametrize("coefficient", [0.0, 0.001, 0.05])
def test_10b_penalised_fitness_formula(data, coefficient) -> None:
    """fitness_ = raw_fitness_ - c * length * sign = raw_fitness_ + c * length for log loss."""
    X, y = data
    est = make_gp(parsimony_coefficient=coefficient, generations=3).fit(X, y)
    for program in final_population(est):
        expected = program.raw_fitness_ + coefficient * program.length_
        assert program.fitness_ == pytest.approx(expected, rel=1e-12, abs=1e-15)
        if coefficient == 0.0:
            assert program.fitness_ == program.raw_fitness_


def test_10c_reported_fitness_is_raw_not_penalised(fitted) -> None:
    best = fitted._program
    assert fitted.run_details_["best_fitness"][-1] == best.raw_fitness_
    assert best.fitness_ != best.raw_fitness_  # c=0.001 > 0, so they differ


def test_10d_extreme_parsimony_shrinks_population(data) -> None:
    """Mechanism demonstration only: penalised fitness drives tournament selection.

    With an extreme coefficient (10 per node, far larger than any log-loss
    difference) average program length falls. This does NOT imply that moderate
    parsimony always yields smaller final expressions.
    """
    X, y = data
    est = make_gp(parsimony_coefficient=10.0, generations=6).fit(X, y)
    lengths = est.run_details_["average_length"]
    assert lengths[-1] < lengths[0]


def test_10e_auto_parsimony_amplifies_covariance_for_minimised_metrics(data) -> None:
    """Observed behaviour of parsimony_coefficient='auto' with log loss.

    gplearn computes c = cov(length, raw) / var(length) (np.cov uses ddof=1,
    np.var uses ddof=0) and applies fitness = raw - c * length * sign. For a
    minimised metric (sign = -1) this gives fitness = raw + c * length, so
    cov(length, fitness) = cov(length, raw) * (1 + N/(N-1)): the length-fitness
    covariance is roughly DOUBLED, not removed as covariant parsimony intends.
    """
    X, y = data
    est = make_gp(parsimony_coefficient="auto", generations=4).fit(X, y)
    population = final_population(est)
    length = np.array([p.length_ for p in population], dtype=float)
    raw = np.array([p.raw_fitness_ for p in population])
    penalised = np.array([p.fitness_ for p in population])

    applied = (penalised - raw) / length
    expected_c = np.cov(length, raw)[1, 0] / np.var(length)
    np.testing.assert_allclose(applied, expected_c, rtol=1e-6, atol=1e-12)

    cov_raw = np.cov(length, raw)[1, 0]
    cov_penalised = np.cov(length, penalised)[1, 0]
    assert cov_raw != 0
    n = len(population)
    assert cov_penalised == pytest.approx(cov_raw * (1 + n / (n - 1)), rel=1e-6)


# ------------------------------------------------------------------ 11. final selection
def test_11_final_program_is_best_raw_in_last_generation(fitted) -> None:
    population = final_population(fitted)
    raw = [p.raw_fitness_ for p in population]
    assert fitted._program is population[int(np.argmin(raw))]
    assert fitted._program.raw_fitness_ == min(raw)


def test_11b_selection_ignores_penalty_and_earlier_generations(data) -> None:
    X, y = data
    est = make_gp(parsimony_coefficient=0.05, generations=4).fit(X, y)
    population = final_population(est)
    by_raw = population[int(np.argmin([p.raw_fitness_ for p in population]))]
    assert est._program is by_raw
    # The selected program is always a member of the final generation only.
    assert any(est._program is p for p in est._programs[-1])


# ------------------------------------------------------------------ 12. determinism
def _signature(est: SymbolicClassifier, X: np.ndarray) -> tuple:
    details = {k: v for k, v in est.run_details_.items() if k != "generation_time"}
    return (
        str(est._program),
        est._program.raw_fitness_,
        est.predict_proba(X).tobytes(),
        repr(details),
    )


def test_12a_same_seed_is_identical_n_jobs_1(data) -> None:
    X, y = data
    first = _signature(make_gp().fit(X, y), X)
    second = _signature(make_gp().fit(X, y), X)
    assert first == second


def test_12b_different_seeds_differ(data) -> None:
    X, y = data
    assert str(make_gp(random_state=7).fit(X, y)._program) != str(
        make_gp(random_state=8).fit(X, y)._program
    )


def test_12c_parallel_matches_serial(data) -> None:
    """Seeds are drawn before parallel dispatch (genetic.py), so n_jobs should not matter."""
    X, y = data
    serial = _signature(make_gp(n_jobs=1).fit(X, y), X)
    parallel = _signature(make_gp(n_jobs=2).fit(X, y), X)
    assert serial == parallel


def test_12d_warm_start_matches_single_run(data) -> None:
    X, y = data
    single = make_gp(generations=5).fit(X, y)
    staged = make_gp(generations=3, warm_start=True).fit(X, y)
    staged.set_params(generations=5)
    staged.fit(X, y)
    assert str(single._program) == str(staged._program)
    np.testing.assert_array_equal(single.predict_proba(X), staged.predict_proba(X))


# ------------------------------------------------------------------ 13. serialisation
def test_13_pickle_and_joblib_roundtrip(fitted, data, tmp_path) -> None:
    X, _ = data
    expected = fitted.predict_proba(X)
    restored_pickle = pickle.loads(pickle.dumps(fitted))
    path = tmp_path / "gp.joblib"
    joblib.dump(fitted, path)
    restored_joblib = joblib.load(path)
    for restored in (restored_pickle, restored_joblib):
        assert str(restored._program) == str(fitted._program)
        np.testing.assert_array_equal(restored.predict_proba(X), expected)
        np.testing.assert_array_equal(restored.predict(X), fitted.predict(X))


# ------------------------------------------------------------------ 14. clone
def test_14_clone(fitted, data) -> None:
    X, y = data
    cloned = clone(fitted)
    assert cloned.get_params() == fitted.get_params()
    assert not hasattr(cloned, "_program")
    cloned.fit(X, y)
    assert str(cloned._program) == str(fitted._program)


# ------------------------------------------------------------------ 15. pipeline
def test_15_pipeline_and_cross_validation(data) -> None:
    X_scaled, y = data
    X_raw = X_scaled * 3.0 + 10.0  # un-standardised input; the pipeline must scale it
    pipeline = Pipeline([("scale", StandardScaler()), ("gp", make_gp(generations=3))])
    pipeline.fit(X_raw, y)
    proba = pipeline.predict_proba(X_raw)
    assert proba.shape == (len(y), 2)

    manual = make_gp(generations=3).fit(StandardScaler().fit_transform(X_raw), y)
    assert str(pipeline.named_steps["gp"]._program) == str(manual._program)

    scores = cross_val_score(
        pipeline, X_raw, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="roc_auc"
    )
    assert scores.shape == (3,)
    assert np.all(np.isfinite(scores))
