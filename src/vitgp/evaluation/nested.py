"""Nested cross-validation core (selection separated from performance estimation).

For one outer fold ``k``:

1. Outer training partition ``T_k`` and outer validation fold ``V_k`` (from the fold artifact).
2. Inner folds are drawn from ``T_k`` only (see ``splits.inner_splits``).
3. Each candidate is fitted on every inner training part and scored (ROC-AUC) on the
   matching inner validation part; the candidate with the highest mean inner ROC-AUC is
   selected (ties: earliest candidate in the deterministic order).
4. The selected candidate is refitted on all of ``T_k`` and evaluated **once** on ``V_k``.

``V_k`` is never seen by steps 2-3, so the outer metrics are estimates of the whole
selection procedure, not of a fixed tuned model. With a single candidate the inner loop
is skipped (fixed-hyperparameter evaluation).

Pipelines are constructed by a ``factory(params, seed) -> Pipeline`` so the same core can
evaluate any family (including GP in PHASE 5). All timings use ``time.perf_counter``;
``fit_s`` includes in-pipeline preprocessing (scaling).
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from vitgp.evaluation.metrics import binary_metrics
from vitgp.evaluation.models import continuous_score, diagnostics, model_size_bytes
from vitgp.evaluation.splits import assert_disjoint

Factory = Callable[[Mapping[str, Any], int], Pipeline]


def fit_and_evaluate(
    factory: Factory,
    params: Mapping[str, Any],
    seed: int,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    full_report: bool = False,
    train_metrics: bool = False,
) -> dict[str, Any]:
    """Fit on ``train_idx`` and evaluate on ``eval_idx`` (never overlapping)."""
    assert_disjoint(train_idx, eval_idx, "fit/evaluation")
    pipeline = factory(params, seed)
    X_train = np.asarray(X[train_idx], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = time.perf_counter()
        pipeline.fit(X_train, y[train_idx])
        fit_s = time.perf_counter() - start
    if train_metrics:  # diagnostic only (e.g. GP training ROC-AUC); never used for selection
        train_score = continuous_score(pipeline, X_train)
        train_result = binary_metrics(y[train_idx], pipeline.predict(X_train), train_score)
    del X_train
    X_eval = np.asarray(X[eval_idx], dtype=np.float32)
    start = time.perf_counter()
    score = continuous_score(pipeline, X_eval)
    pred = pipeline.predict(X_eval)
    infer_s = time.perf_counter() - start
    result: dict[str, Any] = {
        "fit_s": fit_s,
        "infer_s": infer_s,
        "metrics": binary_metrics(y[eval_idx], pred, score),
        "convergence_warnings": [
            str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
        ],
        "other_warnings": [
            f"{w.category.__name__}: {w.message}"
            for w in caught
            if not issubclass(w.category, ConvergenceWarning)
        ],
        "n_train": len(train_idx),
        "n_eval": len(eval_idx),
    }
    if train_metrics:
        result["train_metrics"] = train_result
    if full_report:
        result.update(
            throughput_per_s=len(eval_idx) / infer_s if infer_s > 0 else None,
            model_size_bytes=model_size_bytes(pipeline),
            diagnostics=diagnostics(pipeline),
        )
    return result


def select_candidate(
    factory: Factory,
    candidates: Sequence[Mapping[str, Any]],
    seed: int,
    X: np.ndarray,
    y: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[int, list[dict[str, Any]]]:
    """Mean inner ROC-AUC per candidate; returns (selected index, per-candidate records)."""
    records = []
    for index, params in enumerate(candidates):
        folds = [fit_and_evaluate(factory, params, seed, X, y, tr, va) for tr, va in splits]
        aucs = [f["metrics"]["roc_auc"] for f in folds]
        records.append(
            {
                "candidate": index,
                "params": dict(params),
                "inner_roc_auc": aucs,
                "mean_inner_roc_auc": float(np.mean(aucs)),
                "fit_s": [f["fit_s"] for f in folds],
                "convergence_warnings": sum(len(f["convergence_warnings"]) for f in folds),
            }
        )
    best = max(range(len(records)), key=lambda i: (records[i]["mean_inner_roc_auc"], -i))
    return best, records


def run_outer_fold(
    factory: Factory,
    candidates: Sequence[Mapping[str, Any]],
    *,
    X: np.ndarray,
    y: np.ndarray,
    outer_train: np.ndarray,
    outer_val: np.ndarray,
    inner: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int,
    train_metrics: bool = False,
) -> dict[str, Any]:
    """Selection on inner folds of ``outer_train``, then one refit and one outer evaluation."""
    assert_disjoint(outer_train, outer_val, "outer train/validation")
    for inner_train, inner_val in inner:
        if np.setdiff1d(np.concatenate([inner_train, inner_val]), outer_train).size:
            raise ValueError("inner folds must be drawn from the outer training partition only")
    start = time.perf_counter()
    if len(candidates) > 1:
        best, records = select_candidate(factory, candidates, seed, X, y, inner)
    else:
        best, records = 0, []
    search_s = time.perf_counter() - start
    outer = fit_and_evaluate(
        factory,
        candidates[best],
        seed,
        X,
        y,
        outer_train,
        outer_val,
        full_report=True,
        train_metrics=train_metrics,
    )
    return {
        "selected_candidate": best,
        "selected_params": dict(candidates[best]),
        "n_candidates": len(candidates),
        "n_inner_folds": len(inner) if len(candidates) > 1 else 0,
        "n_fits": len(candidates) * len(inner) + 1 if len(candidates) > 1 else 1,
        "search_s": search_s,
        "inner_results": records,
        "outer": outer,
    }
