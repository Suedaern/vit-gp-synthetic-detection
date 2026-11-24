"""Pre-registered statistics (docs/protocol.md §10): corrected resampled t, Holm, bootstrap.

All inference is exploratory/approximate; assumptions are documented in docs/final_evaluation.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats as sps


def nadeau_bengio(
    differences: Sequence[float], n_train: int, n_test: int, confidence: float = 0.95
) -> dict[str, float]:
    """Corrected resampled-t interval and two-sided p-value for K-fold differences.

    Variance correction (1/K + n_test/n_train) for overlapping training sets; assumes approximately
    normal fold differences. Exploratory with K = 5 correlated folds.
    """
    d = np.asarray(differences, dtype=np.float64)
    k = len(d)
    if k < 2:
        raise ValueError("need at least two fold differences")
    mean = float(d.mean())
    var = float(d.var(ddof=1)) * (1.0 / k + n_test / n_train)
    se = math.sqrt(var)
    tcrit = float(sps.t.ppf(0.5 + confidence / 2, k - 1))
    p = (0.0 if mean != 0 else 1.0) if se == 0 else float(2 * sps.t.sf(abs(mean / se), k - 1))
    return {"mean": mean, "se": se, "low": mean - tcrit * se, "high": mean + tcrit * se, "p": p}


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1), in input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def stratified_bootstrap_indices(y: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """``(n_resamples, n)`` resampled row indices, resampling within each class (class counts
    preserved). The same matrix is used for every model (paired comparisons)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    out = np.empty((n_resamples, len(y)), dtype=np.int64)
    for b in range(n_resamples):
        out[b, : len(pos)] = rng.choice(pos, size=len(pos), replace=True)
        out[b, len(pos) :] = rng.choice(neg, size=len(neg), replace=True)
    return out


def bootstrap_ci(values: np.ndarray, point: float, confidence: float = 0.95) -> dict[str, float]:
    """Percentile interval of bootstrap replicates around a point estimate."""
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(values, [alpha, 1 - alpha])
    return {
        "point": float(point),
        "low": float(lo),
        "high": float(hi),
        "sd": float(np.std(values, ddof=1)),
    }


def bootstrap_difference_p(diffs: np.ndarray) -> float:
    """Two-sided percentile-bootstrap p-value for H0: difference = 0 (exploratory)."""
    diffs = np.asarray(diffs)
    frac = min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return min(1.0, 2 * frac)


def replicate(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    y: np.ndarray,
    pred: np.ndarray,
    score: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Metric on every bootstrap resample (rows of ``indices``)."""
    return np.array([metric(y[i], pred[i], score[i]) for i in indices], dtype=np.float64)
