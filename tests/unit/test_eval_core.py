"""Models, splits, nested CV, leakage isolation, search, experiment store, profiling."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from vitgp.errors import ConfigError, IntegrityError
from vitgp.evaluation import experiment as ex
from vitgp.evaluation.models import build_pipeline, continuous_score, diagnostics, model_size_bytes
from vitgp.evaluation.nested import fit_and_evaluate, run_outer_fold, select_candidate
from vitgp.evaluation.search import SearchConfig, candidates, search_hash
from vitgp.evaluation.splits import (
    assert_groups_not_split,
    inner_seed,
    inner_splits,
    outer_split,
    stratified_subsample,
)
from vitgp.profiling import ProcessTreeMonitor, thread_configuration

SRC = Path(__file__).resolve().parents[2] / "src" / "vitgp"


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=300, n_features=12, n_informative=5, random_state=0)
    folds = np.arange(300) % 5
    groups = np.asarray([f"g{i // 2}" if i < 40 else f"s{i}" for i in range(300)])  # 20 pairs
    return X.astype(np.float32), y.astype(np.int64), folds, groups


PARAMS = {
    "mlp": {
        "hidden_layer_sizes": [8],
        "max_iter": 50,
        "early_stopping": True,
        "validation_fraction": 0.2,
        "n_iter_no_change": 3,
    },
    "rf": {"n_estimators": 10, "min_samples_leaf": 2},
    "linear_svm": {"C": 0.5, "max_iter": 1000},
    "rbf_svm": {"C": 1.0, "gamma": "scale"},
}


# ------------------------------------------------------------------- models
@pytest.mark.parametrize("family", ["mlp", "rf", "linear_svm", "rbf_svm"])
def test_families_fit_score_and_reproduce(data, family) -> None:
    X, y, folds, _ = data
    train, val = outer_split(folds, 0)
    a = fit_and_evaluate(
        lambda p, s: build_pipeline(family, p, s),
        PARAMS[family],
        7,
        X,
        y,
        train,
        val,
        full_report=True,
    )
    b = fit_and_evaluate(
        lambda p, s: build_pipeline(family, p, s),
        PARAMS[family],
        7,
        X,
        y,
        train,
        val,
        full_report=True,
    )
    assert a["metrics"] == b["metrics"]  # same seed -> identical results
    assert 0.0 <= a["metrics"]["roc_auc"] <= 1.0
    assert a["model_size_bytes"] > 0
    assert a["diagnostics"]["estimator"]
    assert a["throughput_per_s"] > 0


def test_svm_scores_are_decision_function(data) -> None:
    X, y, _, _ = data
    pipe = build_pipeline("linear_svm", PARAMS["linear_svm"], 0).fit(X, y)
    np.testing.assert_allclose(continuous_score(pipe, X), pipe.decision_function(X))
    mlp = build_pipeline("mlp", PARAMS["mlp"], 0).fit(X, y)
    np.testing.assert_allclose(continuous_score(mlp, X), mlp.predict_proba(X)[:, 1])


def test_invalid_family_and_params() -> None:
    with pytest.raises(ValueError, match="unknown model family"):
        build_pipeline("gbm", {}, 0)
    with pytest.raises(ValueError, match="unknown rf hyperparameters"):
        build_pipeline("rf", {"learning_rate": 0.1}, 0)


def test_diagnostics_content(data) -> None:
    X, y, _, _ = data
    rf = build_pipeline("rf", PARAMS["rf"], 0).fit(X, y)
    d = diagnostics(rf)
    assert d["n_trees"] == 10
    assert d["total_nodes"] > 10
    mlp = build_pipeline("mlp", PARAMS["mlp"], 0).fit(X, y)
    assert {"n_iter", "stopped_at_max_iter", "n_parameters"} <= set(diagnostics(mlp))
    assert model_size_bytes(rf) > model_size_bytes(
        build_pipeline("linear_svm", {"C": 1.0}, 0).fit(X, y)
    )


def test_convergence_warnings_are_recorded(data) -> None:
    X, y, folds, _ = data
    train, val = outer_split(folds, 1)
    result = fit_and_evaluate(
        lambda p, s: build_pipeline("mlp", p, s),
        {"hidden_layer_sizes": [4], "max_iter": 2},
        0,
        X,
        y,
        train,
        val,
    )
    assert result["convergence_warnings"]


# ------------------------------------------------------------------- splits
def test_inner_folds_come_from_outer_training_only(data) -> None:
    _, y, folds, _ = data
    train, val = outer_split(folds, 2)
    splits = inner_splits(train, y, None, 3, seed=1)
    covered = np.sort(np.concatenate([v for _, v in splits]))
    np.testing.assert_array_equal(covered, np.sort(train))
    for inner_train, inner_val in splits:
        assert not set(inner_train) & set(inner_val)
        assert not (set(inner_train) | set(inner_val)) & set(val)


def test_group_aware_inner_folds_keep_groups(data) -> None:
    _, y, folds, groups = data
    train, _ = outer_split(folds, 0)
    for inner_train, inner_val in inner_splits(train, y, groups, 3, seed=4):
        assert_groups_not_split(inner_train, inner_val, groups, "inner")
    with pytest.raises(IntegrityError, match="groups cross"):
        assert_groups_not_split(np.array([0]), np.array([1]), groups, "test")  # g0 pair split


def test_inner_seed_independent_of_family() -> None:
    assert inner_seed(1, "A", 0, 3) == inner_seed(1, "A", 0, 3)
    assert inner_seed(1, "A", 0, 3) != inner_seed(1, "C", 0, 3)
    assert inner_seed(1, "A", 0, 3) != inner_seed(1, "A", 1, 3)


def test_stratified_subsample_keeps_groups_and_balance(data) -> None:
    _, y, folds, groups = data
    train, _ = outer_split(folds, 0)
    sub = stratified_subsample(train, y, groups, 100, seed=3)
    assert set(sub) <= set(train)
    assert abs(len(sub) - 100) <= 2
    assert abs(np.mean(y[sub]) - np.mean(y[train])) < 0.05
    picked = set(sub)
    for g in {groups[i] for i in sub}:
        members = {i for i in train if groups[i] == g}
        assert members <= picked
    np.testing.assert_array_equal(sub, stratified_subsample(train, y, groups, 100, seed=3))


# --------------------------------------------------------- leakage isolation
class Recorder(BaseEstimator, TransformerMixin):
    """Records the row ids (last column) seen by fit, then drops the id column."""

    log: ClassVar[list] = []

    def fit(self, X, y=None):
        Recorder.log.append(set(X[:, -1].astype(int).tolist()))
        return self

    def transform(self, X):
        return X[:, :-1]


def recorded_factory(estimator):
    return lambda params, seed: Pipeline(
        [("record", Recorder()), ("scale", StandardScaler()), ("model", estimator(params, seed))]
    )


def with_ids(X):
    return np.hstack([X, np.arange(len(X), dtype=np.float32)[:, None]])


def test_preprocessing_never_sees_validation_rows(data) -> None:
    X, y, folds, _ = data
    Xi = with_ids(X)
    train, val = outer_split(folds, 3)
    inner = inner_splits(train, y, None, 3, seed=9)
    Recorder.log = []
    factory = recorded_factory(lambda p, s: LinearSVC(C=p["C"], dual=False, random_state=s))
    run_outer_fold(
        factory,
        [{"C": 0.1}, {"C": 1.0}],
        X=Xi,
        y=y,
        outer_train=train,
        outer_val=val,
        inner=inner,
        seed=0,
    )
    allowed = [set(t.tolist()) for t, _ in inner] + [set(train.tolist())]
    assert len(Recorder.log) == 2 * 3 + 1
    for seen in Recorder.log:
        assert seen in allowed  # every fit = an inner-train part or the outer train partition
        assert not seen & set(val.tolist())  # outer validation never used for fitting


def test_mlp_early_stopping_uses_training_partition_only(data) -> None:
    X, y, folds, _ = data
    Xi = with_ids(X)
    train, val = outer_split(folds, 4)
    Recorder.log = []
    factory = recorded_factory(
        lambda p, s: MLPClassifier(
            hidden_layer_sizes=(6,),
            early_stopping=True,
            validation_fraction=0.2,
            max_iter=30,
            random_state=s,
        )
    )
    fit_and_evaluate(factory, {}, 0, Xi, y, train, val)
    # sklearn draws the early-stopping split from the data passed to fit = training rows only
    assert Recorder.log == [set(train.tolist())]


def test_inner_folds_outside_outer_training_rejected(data) -> None:
    X, y, folds, _ = data
    train, val = outer_split(folds, 0)
    bad = [(train[:50], val[:10])]
    with pytest.raises(ValueError, match="outer training partition only"):
        run_outer_fold(
            lambda p, s: build_pipeline("linear_svm", p, s),
            [{"C": 1}, {"C": 2}],
            X=X,
            y=y,
            outer_train=train,
            outer_val=val,
            inner=bad,
            seed=0,
        )
    with pytest.raises(IntegrityError, match="overlap"):
        fit_and_evaluate(
            lambda p, s: build_pipeline("linear_svm", p, s), {"C": 1}, 0, X, y, train, train[:5]
        )


def test_selection_by_mean_inner_auc_with_deterministic_ties(data) -> None:
    X, y, folds, _ = data
    train, _ = outer_split(folds, 0)
    splits = inner_splits(train, y, None, 3, seed=2)
    good = {"C": 1.0, "max_iter": 1000}
    best, records = select_candidate(
        lambda p, s: build_pipeline("linear_svm", p, s), [good, good], 0, X, y, splits
    )
    assert best == 0  # identical scores -> earliest candidate
    assert len(records[0]["inner_roc_auc"]) == 3
    assert records[0]["mean_inner_roc_auc"] == pytest.approx(np.mean(records[0]["inner_roc_auc"]))


def test_single_candidate_skips_inner_loop(data) -> None:
    X, y, folds, _ = data
    train, val = outer_split(folds, 0)
    out = run_outer_fold(
        lambda p, s: build_pipeline("rf", p, s),
        [PARAMS["rf"]],
        X=X,
        y=y,
        outer_train=train,
        outer_val=val,
        inner=[],
        seed=0,
    )
    assert out["n_fits"] == 1
    assert out["inner_results"] == []


# ------------------------------------------------------------------- search
def test_search_config_validation() -> None:
    base = {"family": "mlp", "strategy": "grid", "seed_name": "s1", "space": {"alpha": [1e-4]}}
    SearchConfig.model_validate(base)
    for bad in (
        {**base, "space": {"alpha": []}},
        {**base, "fixed": {"alpha": 1}},
        {**base, "strategy": "random"},
        {**base, "extra": 1},
    ):
        with pytest.raises(ValueError, match="validation error"):
            SearchConfig.model_validate(bad)


def test_candidates_reproducible() -> None:
    grid = SearchConfig(
        family="rf",
        strategy="grid",
        seed_name="s",
        fixed={"n_estimators": 5},
        space={"min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.2]},
    )
    cands = candidates(grid, 1)
    assert len(cands) == 4
    assert all(c["n_estimators"] == 5 for c in cands)
    rand = grid.model_copy(update={"strategy": "random", "n_candidates": 3})
    assert candidates(rand, 1) == candidates(rand, 1)
    assert len(candidates(rand, 1)) == 3
    assert search_hash(grid) != search_hash(rand)


# --------------------------------------------------------- experiment store
def resolved_stub() -> dict:
    return {
        "experiment_id": "exp-abc",
        "identity_sha256": "1" * 64,
        "outer_folds": [0, 1],
        "repetitions": [0],
        "train_subsample": [None, 500],
        "inner_folds": 3,
        "families": {
            "rf": {"candidates": [{"a": 1}, {"a": 2}]},
            "linear_svm": {"candidates": [{}]},
        },
    }


def test_experiment_config_validation() -> None:
    base = {
        "name": "e",
        "kind": "pilot",
        "description": "d",
        "protocol": "A",
        "families": {"rf": {"search": "s.yaml"}},
        "outer_folds": [0],
        "inner_folds": 3,
        "repetitions": [0],
    }
    ex.ExperimentConfig.model_validate(base)
    for bad in (
        {**base, "outer_folds": [5]},
        {**base, "outer_folds": [0, 0]},
        {**base, "kind": "main", "train_subsample": [1000]},
        {**base, "inner_folds": 1},
        {**base, "families": {"gbm": {"search": "x"}}},
    ):
        with pytest.raises(ValueError, match="validation error"):
            ex.ExperimentConfig.model_validate(bad)
    with pytest.raises(ConfigError, match="not found"):
        ex.load_experiment_config("missing.yaml")


def test_plan_and_fit_count() -> None:
    resolved = resolved_stub()
    units = ex.plan_units(resolved)
    assert len(units) == 2 * 2 * 2
    assert units[0]["unit_id"] == "linear_svm__f0__r0__nall"
    assert ex.fit_count(resolved) == {"rf": (2 * 3 + 1) * 4, "linear_svm": 1 * 4}


def test_result_store_immutability_and_integrity(tmp_path: Path) -> None:
    store = ex.ResultStore(tmp_path, resolved_stub())
    store.initialise({"commit": "x"})
    payload = {"unit_id": "rf__f0__r0__nall", "experiment_id": "exp-abc", "value": 0.5}
    store.save_unit("rf__f0__r0__nall", payload)
    assert store.load_unit("rf__f0__r0__nall") == payload
    assert store.load_unit("rf__f1__r0__nall") is None
    with pytest.raises(FileExistsError):
        store.save_unit("rf__f0__r0__nall", payload)  # never overwritten
    path = store.unit_path("rf__f0__r0__nall")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["payload"]["value"] = 0.99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(IntegrityError, match="content hash"):
        store.load_unit("rf__f0__r0__nall")
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(IntegrityError, match="corrupted"):
        store.load_unit("rf__f0__r0__nall")
    other = ex.ResultStore(tmp_path, {**resolved_stub(), "identity_sha256": "2" * 64})
    with pytest.raises(IntegrityError, match="different experiment"):
        other.initialise(None)


def test_wrong_unit_payload_rejected(tmp_path: Path) -> None:
    store = ex.ResultStore(tmp_path, resolved_stub())
    store.initialise(None)
    store.save_unit("rf__f1__r0__nall", {"unit_id": "rf__f0__r0__nall", "experiment_id": "exp-abc"})
    with pytest.raises(IntegrityError, match="does not belong"):
        store.load_unit("rf__f1__r0__nall")


def test_failure_records_never_collide_with_equal_timestamps(tmp_path: Path, monkeypatch) -> None:
    """Regression: two attempts within one clock tick must both be kept, in order."""

    class FrozenClock:
        @staticmethod
        def now(tz=None):
            from datetime import datetime as real

            return real(2026, 11, 21, 12, 0, 0, 123456, tzinfo=tz)

    monkeypatch.setattr(ex, "datetime", FrozenClock)
    store = ex.ResultStore(tmp_path, resolved_stub())
    (store.dir / "failures").mkdir(parents=True)
    store.save_failure("gp__f0__r0__nall", {"error": {"category": "FAILED_NONFINITE"}, "n": 1})
    store.save_failure("gp__f0__r0__nall", {"error": {"category": "FAILED_NONFINITE"}, "n": 2})
    attempts = store.attempts("gp__f0__r0__nall")
    assert [(a["n"], a["attempt"]) for a in attempts] == [(1, 1), (2, 2)]
    assert store.attempts("gp__f1__r0__nall") == []


# ---------------------------------------------------------------- profiling
def test_process_tree_monitor_measures_child() -> None:
    code = "import time; a = bytearray(80 * 1024 * 1024); time.sleep(1.0)"
    proc = subprocess.Popen([sys.executable, "-c", code])
    with ProcessTreeMonitor(proc.pid, interval_s=0.05) as monitor:
        proc.wait()
    result = monitor.result()
    assert result["sampled_peak_tree_rss_bytes"] > 60 * 1024 * 1024
    assert result["n_samples"] > 3


def test_thread_configuration() -> None:
    info = thread_configuration()
    assert info["logical_cores"] >= 1
    assert "OMP_NUM_THREADS" in info["env"]


# ------------------------------------------------------- test-set isolation
def test_evaluation_never_touches_restricted_resources() -> None:
    for path in list((SRC / "evaluation").rglob("*.py")) + list((SRC / "profiling").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for forbidden in (
            "load_test_index",
            "load_test_embeddings",
            "restricted",
            "protocol_b",
            "test_index",
            "authorize(",
        ):
            assert forbidden not in text, f"{path.name} references {forbidden}"
