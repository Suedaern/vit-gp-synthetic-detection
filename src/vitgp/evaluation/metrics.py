"""Centralised binary classification metrics.

Conventions (used by every model family, including GP in PHASE 5):

* Labels are ``0 = REAL`` and ``1 = FAKE``; **FAKE is the positive class**.
* ROC-AUC is computed from a *continuous* score (probability of FAKE or a decision
  function value; higher = more FAKE), never from hard predictions.
* Precision, recall and F1 refer to the positive class. When a denominator is zero
  the metric is defined as **0.0** (``zero_division=0``) and the event is reported in
  ``zero_division_events`` so it is never silent.
* Balanced accuracy = mean of recall(FAKE) and recall(REAL) (diagnostic).
* Hard predictions come from the model's own ``predict`` (decision threshold of the
  model family) and are passed in explicitly; this module never thresholds scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
METRIC_NAMES = ("roc_auc", "f1", "accuracy", "precision", "recall", "balanced_accuracy")


class MetricError(ValueError):
    """Invalid inputs for metric computation."""


def _as_labels(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise MetricError(f"{name} must be one-dimensional")
    if not np.isin(array, (NEGATIVE_LABEL, POSITIVE_LABEL)).all():
        raise MetricError(f"{name} must contain only 0 (REAL) and 1 (FAKE)")
    return array.astype(np.int64)


def binary_metrics(y_true, y_pred, y_score) -> dict[str, Any]:
    """All required metrics for one evaluation partition.

    Raises:
        MetricError: on shape mismatch, non-binary labels, non-finite scores, or a
            partition that contains only one class (ROC-AUC undefined).
    """
    t = _as_labels(y_true, "y_true")
    p = _as_labels(y_pred, "y_pred")
    s = np.asarray(y_score, dtype=np.float64)
    if not (len(t) == len(p) == len(s)) or len(t) == 0:
        raise MetricError("y_true, y_pred and y_score must have the same non-zero length")
    if s.ndim != 1 or not np.isfinite(s).all():
        raise MetricError("y_score must be a finite one-dimensional continuous score")
    if len(np.unique(t)) < 2:
        raise MetricError("ROC-AUC is undefined when y_true contains a single class")
    tp = int(((t == 1) & (p == 1)).sum())
    tn = int(((t == 0) & (p == 0)).sum())
    fp = int(((t == 0) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum())
    events: list[str] = []

    def ratio(num: int, den: int, name: str) -> float:
        if den == 0:
            events.append(name)
            return 0.0
        return num / den

    precision = ratio(tp, tp + fp, "precision")
    recall = ratio(tp, tp + fn, "recall")
    specificity = ratio(tn, tn + fp, "specificity")
    if precision + recall == 0:
        events.append("f1")
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "roc_auc": float(roc_auc_score(t, s)),
        "f1": f1,
        "accuracy": (tp + tn) / len(t),
        "precision": precision,
        "recall": recall,
        "balanced_accuracy": (recall + specificity) / 2,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n": len(t),
        "n_positive": int((t == 1).sum()),
        "zero_division_events": events,
    }


def summarise_folds(per_fold: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean, SD (ddof=1), min and max of each metric across folds (descriptive only).

    Folds share training data, so the SD describes fold-to-fold variation; it is not
    a standard error of generalisation performance.
    """
    out: dict[str, Any] = {"n_folds": len(per_fold)}
    for name in METRIC_NAMES:
        values = np.asarray([fold[name] for fold in per_fold], dtype=np.float64)
        if len(values) == 0:
            out[name] = {"mean": None, "sd": None, "min": None, "max": None}
            continue
        out[name] = {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else None,  # undefined for 1 fold
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return out
