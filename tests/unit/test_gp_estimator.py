"""Fail-closed GP estimator: equivalence, semantics, complexity, and non-finite safety."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from gplearn import _program as gp_program
from gplearn.genetic import SymbolicClassifier
from sklearn.base import clone
from sklearn.datasets import make_classification

from vitgp.evaluation.models import build_pipeline, continuous_score, diagnostics
from vitgp.evaluation.nested import run_outer_fold
from vitgp.evaluation.splits import inner_splits, outer_split
from vitgp.gp.estimator import (
    APPROVED_FUNCTION_SET,
    MonitoredSymbolicClassifier,
    NonFiniteFitnessError,
)
from vitgp.gp.inspect import program_complexity

POP = 60
COMMON = {
    "population_size": POP,
    "tournament_size": 8,
    "parsimony_coefficient": 0.001,
    "random_state": 5,
}


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=300, n_features=8, n_informative=4, random_state=1)
    return X, y


def fitted(data, **kw) -> MonitoredSymbolicClassifier:
    return MonitoredSymbolicClassifier(**{**COMMON, "generations": 4, **kw}).fit(*data)


# ------------------------------------------------------------- construction
def test_defaults_and_api(data) -> None:
    est = MonitoredSymbolicClassifier()
    assert est.function_set == APPROVED_FUNCTION_SET
    assert est.n_jobs == 1
    model = fitted(data)
    assert clone(model).get_params() == model.get_params()
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict_proba(data[0]), model.predict_proba(data[0]))
    assert set(np.unique(model.predict(data[0]))) <= {0, 1}


@pytest.mark.parametrize("bad", ["auto", -0.1, float("nan")])
def test_invalid_parsimony_rejected(data, bad) -> None:
    with pytest.raises(ValueError, match="parsimony"):
        MonitoredSymbolicClassifier(**{**COMMON, "parsimony_coefficient": bad}).fit(*data)


def test_equivalent_to_single_gplearn_run(data) -> None:
    plain = SymbolicClassifier(generations=4, function_set=APPROVED_FUNCTION_SET, **COMMON).fit(
        *data
    )
    model = fitted(data)
    assert model.expression_ == str(plain._program)
    np.testing.assert_array_equal(model.predict_proba(data[0]), plain.predict_proba(data[0]))
    assert [h["best_raw_fitness"] for h in model.history_] == plain.run_details_["best_fitness"]


def test_deterministic_seeding(data) -> None:
    assert fitted(data).expression_ == fitted(data).expression_
    assert fitted(data, random_state=6).expression_ != fitted(data).expression_


# ------------------------------------------------- fitness, parsimony, history
def test_fitness_direction_and_parsimony(data) -> None:
    model = fitted(data, parsimony_coefficient=0.01)
    program = model.estimator_._program
    assert program.metric.greater_is_better is False  # log loss is minimised
    assert model.adjusted_fitness_ == pytest.approx(model.raw_fitness_ + 0.01 * program.length_)
    zero = fitted(data, parsimony_coefficient=0.0)
    assert zero.adjusted_fitness_ == zero.raw_fitness_


def test_history_and_complexity(data) -> None:
    model = fitted(data, generations=5)
    assert model.generations_completed_ == 5
    assert [h["generation"] for h in model.history_] == [1, 2, 3, 4, 5]
    for entry in model.history_:
        assert entry["population"] == POP
        assert np.isfinite([entry["mean_length"], entry["best_raw_fitness"]]).all()
        assert entry["max_length"] >= entry["mean_length"]
    c = program_complexity(model.estimator_._program.program)
    assert model.complexity_ == c
    s = model.summary()
    assert s["node_count"] == model.estimator_._program.length_
    assert s["depth"] == model.estimator_._program.depth_
    assert s["n_distinct_features"] == len(s["feature_indices"])
    assert s["expression"] == model.expression_


# ---------------------------------------------------------- non-finite safety
def inject(monkeypatch, *, generation: int, value: float):
    """Make the first program evaluated in ``generation`` return ``value`` as raw fitness."""
    original = gp_program._Program.raw_fitness
    calls = {"n": 0}

    def patched(self, X, y, sample_weight):
        calls["n"] += 1
        result = original(self, X, y, sample_weight)
        return value if calls["n"] == (generation - 1) * POP + 1 else result

    monkeypatch.setattr(gp_program._Program, "raw_fitness", patched)
    return calls


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("generation", [1, 3])
def test_monitor_stops_before_nonfinite_enters_selection(
    data, monkeypatch, value, generation
) -> None:
    calls = inject(monkeypatch, generation=generation, value=value)
    with pytest.raises(NonFiniteFitnessError) as info:
        fitted(data, generations=6)
    assert info.value.generation == generation
    assert info.value.where in {"raw_fitness", "parsimony_adjusted_fitness"}
    assert info.value.category == "FAILED_NONFINITE"
    # No program of generation g+1 was ever evaluated, so no tournament used the bad value.
    assert calls["n"] == generation * POP


def test_unmonitored_gplearn_silently_selects_nan(data, monkeypatch) -> None:
    """The hazard the monitor exists for: plain gplearn completes and picks the NaN program."""
    inject(monkeypatch, generation=2, value=np.nan)
    plain = SymbolicClassifier(generations=2, function_set=APPROVED_FUNCTION_SET, **COMMON).fit(
        *data
    )
    assert np.isnan(plain._program.raw_fitness_)  # argmin selected the NaN program
    assert np.isnan(plain.run_details_["average_fitness"][-1])


def test_infinite_outputs_are_caught_at_the_final_program(data, monkeypatch) -> None:
    """+inf outputs keep a finite (clipped) log loss, so only the final output check sees them."""
    original = gp_program._Program.execute

    def with_inf(self, X):
        out = np.array(original(self, X), dtype=np.float64, copy=True)
        out[0] = np.inf
        return out

    monkeypatch.setattr(gp_program._Program, "execute", with_inf)
    with pytest.raises(NonFiniteFitnessError) as info:
        fitted(data, generations=2)
    assert info.value.where == "training_predictions"


def test_nonfinite_inference_fails_closed(data, monkeypatch) -> None:
    model = fitted(data)
    monkeypatch.setattr(model.estimator_._program, "execute", lambda X: np.full(len(X), np.nan))
    with pytest.raises(NonFiniteFitnessError, match="inference"):
        model.predict_proba(data[0])
    with pytest.raises(NonFiniteFitnessError):
        model.predict(data[0])


def test_error_details_are_structured() -> None:
    err = NonFiniteFitnessError("x", where="raw_fitness", generation=2, count=3)
    assert err.details() == {
        "category": "FAILED_NONFINITE",
        "where": "raw_fitness",
        "generation": 2,
        "count": 3,
        "message": "x",
    }


# ------------------------------------------------------ pipeline and nested CV
@pytest.mark.parametrize("standardize", [True, False])
def test_gp_pipeline_and_scores(data, standardize) -> None:
    X, y = data
    pipe = build_pipeline(
        "gp",
        {"population_size": 40, "generations": 3, "standardize": standardize, "init_depth": [2, 4]},
        seed=3,
    )
    assert [name for name, _ in pipe.steps] == (["scale", "model"] if standardize else ["model"])
    pipe.fit(X, y)
    score = continuous_score(pipe, X)
    np.testing.assert_allclose(score, pipe.predict_proba(X)[:, 1])
    d = diagnostics(pipe)
    assert d["estimator"] == "MonitoredSymbolicClassifier"
    assert {"node_count", "depth", "n_distinct_features", "history", "expression"} <= set(d)


def test_gp_rejects_unapproved_parameters() -> None:
    with pytest.raises(ValueError, match="unknown gp hyperparameters"):
        build_pipeline("gp", {"function_set": ["add", "sin"]}, seed=0)
    with pytest.raises(ValueError, match="unknown gp hyperparameters"):
        build_pipeline("gp", {"metric": "mse"}, seed=0)


def test_gp_nested_selection(data) -> None:
    X, y = data
    folds = np.arange(len(y)) % 5
    train, val = outer_split(folds, 0)
    inner = inner_splits(train, y, None, 2, seed=1)
    cands = [
        {"population_size": 30, "generations": 2, "parsimony_coefficient": c} for c in (0.0, 0.01)
    ]
    out = run_outer_fold(
        lambda p, s: build_pipeline("gp", p, s),
        cands,
        X=X,
        y=y,
        outer_train=train,
        outer_val=val,
        inner=inner,
        seed=0,
        train_metrics=True,
    )
    assert out["n_fits"] == 2 * 2 + 1
    assert out["outer"]["train_metrics"]["roc_auc"] >= 0.0
    assert out["outer"]["diagnostics"]["generations_completed"] == 2


def test_fitted_model_keeps_only_the_selected_program(data) -> None:
    model = fitted(data, population_size=200)
    assert model.estimator_._programs == []  # population discarded after validation
    size = len(pickle.dumps(model))
    assert size < 50_000  # not the whole population
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(model)).predict(data[0]), model.predict(data[0])
    )


def test_input_scale_diagnostic_is_opt_in(data) -> None:
    X, y = data
    default = build_pipeline("gp", {"population_size": 20, "generations": 1}, seed=0)
    assert [n for n, _ in default.steps] == ["scale", "model"]
    scaled = build_pipeline(
        "gp", {"population_size": 20, "generations": 1, "input_scale": 0.1}, seed=0
    )
    assert [n for n, _ in scaled.steps] == ["scale", "input_scale", "model"]
    scaled.fit(X, y)
    np.testing.assert_allclose(scaled[:-1].transform(X), default[:-1].fit(X).transform(X) * 0.1)
    assert pickle.loads(pickle.dumps(scaled)).predict(X).shape == (len(y),)
