"""Baseline model registry.

Every family is an sklearn ``Pipeline`` so that all learned preprocessing is fitted
inside the training partition only:

* ``mlp``        StandardScaler -> MLPClassifier. With ``early_stopping=True`` sklearn
                 carves the internal validation split from the data passed to ``fit``
                 (i.e. the current training partition only).
* ``rf``         RandomForestClassifier (no scaling: trees are invariant to monotone
                 per-feature transforms).
* ``linear_svm`` StandardScaler -> LinearSVC (primal ``dual=False``; deterministic for
                 n_samples >> n_features). Scores = ``decision_function`` (uncalibrated).
* ``rbf_svm``    StandardScaler -> SVC(kernel="rbf") -- feasibility pilot / secondary analysis.
* ``gp``         [StandardScaler ->] MonitoredSymbolicClassifier (PHASE 5; ``standardize``
                 toggles scaling, fitted inside the training partition).

Continuous scores (for ROC-AUC): ``predict_proba[:, 1]`` for MLP/RF, ``decision_function``
for SVMs (higher = FAKE). Hard predictions: the model's own ``predict``.
The registry is open so that PHASE 5 can register ``gp`` with the same interface.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

Builder = Callable[[Mapping[str, Any], int, int], Pipeline]

_MLP_KEYS = {
    "hidden_layer_sizes", "activation", "alpha", "learning_rate_init", "max_iter",
    "early_stopping", "validation_fraction", "n_iter_no_change", "batch_size", "tol",
}  # fmt: skip
_RF_KEYS = {"n_estimators", "max_depth", "min_samples_leaf", "max_features", "bootstrap"}
_LSVM_KEYS = {"C", "max_iter", "tol"}
_RBF_KEYS = {"C", "gamma", "max_iter", "tol", "cache_size"}
_GP_KEYS = {
    "population_size", "generations", "tournament_size", "init_depth", "init_method",
    "parsimony_coefficient", "p_crossover", "p_subtree_mutation", "p_hoist_mutation",
    "p_point_mutation", "p_point_replace", "max_samples", "const_range", "standardize",
    "input_scale", "audit_rows",
}  # fmt: skip


def _check(params: Mapping[str, Any], allowed: set[str], family: str) -> dict[str, Any]:
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"unknown {family} hyperparameters: {sorted(unknown)}")
    return dict(params)


def build_mlp(params: Mapping[str, Any], seed: int, n_jobs: int = 1) -> Pipeline:
    p = _check(params, _MLP_KEYS, "mlp")
    p["hidden_layer_sizes"] = tuple(int(v) for v in p.get("hidden_layer_sizes", (100,)))
    return Pipeline([("scale", StandardScaler()), ("model", MLPClassifier(random_state=seed, **p))])


def build_rf(params: Mapping[str, Any], seed: int, n_jobs: int = 1) -> Pipeline:
    p = _check(params, _RF_KEYS, "rf")
    return Pipeline([("model", RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **p))])


def build_linear_svm(params: Mapping[str, Any], seed: int, n_jobs: int = 1) -> Pipeline:
    p = _check(params, _LSVM_KEYS, "linear_svm")
    model = LinearSVC(dual=False, penalty="l2", loss="squared_hinge", random_state=seed, **p)
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def build_rbf_svm(params: Mapping[str, Any], seed: int, n_jobs: int = 1) -> Pipeline:
    p = _check(params, _RBF_KEYS, "rbf_svm")
    model = SVC(kernel="rbf", random_state=seed, **p)  # `probability` deprecated in sklearn 1.9
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def build_gp(params: Mapping[str, Any], seed: int, n_jobs: int = 1) -> Pipeline:
    """[StandardScaler ->] fail-closed gplearn GP (approved function set, log-loss fitness)."""
    from vitgp.gp.estimator import MonitoredSymbolicClassifier

    p = _check(params, _GP_KEYS, "gp")
    standardize = bool(p.pop("standardize", True))
    # DIAGNOSTIC (PHASE 5 pilot S3b): constant factor applied after optional standardisation to
    # test the output-scale mechanism of the log-loss landscape. Default 1.0 = primary design.
    input_scale = float(p.pop("input_scale", 1.0))
    for key in ("init_depth", "const_range"):
        if key in p:
            p[key] = tuple(p[key])
    model = MonitoredSymbolicClassifier(random_state=seed, n_jobs=n_jobs, **p)
    steps: list = [("scale", StandardScaler())] if standardize else []
    if input_scale != 1.0:
        steps.append(
            ("input_scale", FunctionTransformer(_multiply, kw_args={"factor": input_scale}))
        )
    return Pipeline([*steps, ("model", model)])


def _multiply(X: np.ndarray, factor: float) -> np.ndarray:
    """Stateless constant rescaling (top-level so pipelines stay picklable)."""
    return np.asarray(X) * factor


REGISTRY: dict[str, Builder] = {
    "mlp": build_mlp,
    "rf": build_rf,
    "linear_svm": build_linear_svm,
    "rbf_svm": build_rbf_svm,
    "gp": build_gp,
}


def build_pipeline(family: str, params: Mapping[str, Any], seed: int, n_jobs: int = 1) -> Pipeline:
    try:
        builder = REGISTRY[family]
    except KeyError as exc:
        raise ValueError(f"unknown model family {family!r}") from exc
    return builder(params, seed, n_jobs)


def continuous_score(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Higher = more FAKE. Probability of class 1, or the decision function for SVMs."""
    model = pipeline[-1]
    classes = list(getattr(model, "classes_", [0, 1]))
    if classes != [0, 1]:
        raise ValueError(f"unexpected class order {classes}; FAKE must be label 1")
    if hasattr(model, "predict_proba") and not isinstance(model, (LinearSVC, SVC)):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def model_size_bytes(pipeline: Pipeline) -> int:
    """Serialized size (pickle protocol 5) of the fitted pipeline."""
    return len(pickle.dumps(pipeline, protocol=5))


def diagnostics(pipeline: Pipeline) -> dict[str, Any]:
    """Family-specific convergence and complexity diagnostics (not cross-family comparable)."""
    model = pipeline[-1]
    out: dict[str, Any] = {"estimator": type(model).__name__}
    if isinstance(model, MLPClassifier):
        out.update(
            n_iter=int(model.n_iter_),
            max_iter=int(model.max_iter),
            stopped_at_max_iter=bool(model.n_iter_ >= model.max_iter),
            best_validation_score=getattr(model, "best_validation_score_", None),
            n_parameters=int(
                sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)
            ),
            final_loss=float(model.loss_),
        )
    elif isinstance(model, RandomForestClassifier):
        trees = [e.tree_ for e in model.estimators_]
        out.update(
            n_trees=len(trees),
            total_nodes=int(sum(t.node_count for t in trees)),
            max_depth_observed=int(max(t.max_depth for t in trees)),
            mean_depth=float(np.mean([t.max_depth for t in trees])),
        )
    elif isinstance(model, LinearSVC):
        out.update(n_iter=int(np.max(model.n_iter_)), max_iter=int(model.max_iter))
    elif isinstance(model, SVC):
        out.update(n_support_vectors=int(model.n_support_.sum()))
    elif type(model).__name__ == "MonitoredSymbolicClassifier":
        out.update(model.summary())
    return out
