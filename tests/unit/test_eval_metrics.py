"""Centralised binary metrics (positive class FAKE = 1)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from vitgp.evaluation.metrics import MetricError, binary_metrics, summarise_folds

Y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
PRED = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
SCORE = np.array([0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1, 0.05, 0.5])


def test_hand_computed_values() -> None:
    m = binary_metrics(Y, PRED, SCORE)
    assert m["confusion_matrix"] == {"tn": 5, "fp": 1, "fn": 1, "tp": 3}
    assert m["precision"] == pytest.approx(3 / 4)
    assert m["recall"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(3 / 4)
    assert m["accuracy"] == pytest.approx(8 / 10)
    assert m["balanced_accuracy"] == pytest.approx((3 / 4 + 5 / 6) / 2)
    assert m["n"] == 10
    assert m["n_positive"] == 4
    assert m["zero_division_events"] == []


def test_matches_sklearn_with_positive_label_one() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    score = y * 0.6 + rng.random(500)
    pred = (score > 0.8).astype(int)
    m = binary_metrics(y, pred, score)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, score))
    assert m["f1"] == pytest.approx(f1_score(y, pred, pos_label=1))
    assert m["precision"] == pytest.approx(precision_score(y, pred, pos_label=1))
    assert m["recall"] == pytest.approx(recall_score(y, pred, pos_label=1))
    assert m["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))


def test_roc_auc_uses_continuous_scores() -> None:
    m = binary_metrics(Y, PRED, SCORE)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(Y, SCORE))
    assert m["roc_auc"] != pytest.approx(roc_auc_score(Y, PRED))  # hard labels would differ


def test_positive_class_is_fake() -> None:
    swapped = binary_metrics(1 - Y, 1 - PRED, -SCORE)
    original = binary_metrics(Y, PRED, SCORE)
    assert swapped["precision"] != pytest.approx(
        original["precision"]
    )  # metrics are class-specific
    assert swapped["accuracy"] == pytest.approx(original["accuracy"])
    assert swapped["roc_auc"] == pytest.approx(original["roc_auc"])


def test_zero_division_is_explicit() -> None:
    y = np.array([1, 0, 1, 0])
    m = binary_metrics(y, np.zeros(4, int), np.array([0.1, 0.2, 0.3, 0.4]))
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert set(m["zero_division_events"]) == {"precision", "f1"}


@pytest.mark.parametrize(
    ("y", "pred", "score", "fragment"),
    [
        ([0, 2], [0, 1], [0.1, 0.2], "only 0"),
        ([0, 1], [0, 1], [0.1, np.nan], "finite"),
        ([1, 1], [1, 1], [0.1, 0.2], "single class"),
        ([0, 1], [0, 1, 1], [0.1, 0.2], "same non-zero length"),
        ([], [], [], "same non-zero length"),
    ],
)
def test_invalid_inputs(y, pred, score, fragment) -> None:
    with pytest.raises(MetricError, match=fragment):
        binary_metrics(np.asarray(y), np.asarray(pred), np.asarray(score, dtype=float))


def test_summary_and_serialisation() -> None:
    folds = [binary_metrics(Y, PRED, SCORE), binary_metrics(Y, PRED, SCORE[::-1])]
    summary = summarise_folds(folds)
    assert summary["n_folds"] == 2
    assert summary["accuracy"]["sd"] == pytest.approx(0.0)
    assert summary["roc_auc"]["min"] <= summary["roc_auc"]["max"]
    assert summarise_folds(folds[:1])["roc_auc"]["sd"] is None
    json.dumps(summary, allow_nan=False)
