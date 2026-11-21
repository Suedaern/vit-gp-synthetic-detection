"""Fail-closed GP classifier: gplearn ``SymbolicClassifier`` evolved one generation at a time.

Why this exists: gplearn selects with ``np.argmin`` (log loss is minimised) in tournaments and
in the final choice, and ``np.argmin`` returns the first NaN. A single NaN fitness could
therefore win selection (``docs/compatibility_report.md`` section 4.10).

Mechanism (no gplearn modification, no custom fitness):

* The wrapped estimator is fitted with ``warm_start=True`` and ``generations = 1, 2, ..., G``.
  Each call evolves exactly one new generation; equivalence with a single G-generation run is
  verified by tests.
* After every generation the monitor checks, for *every* program of that generation, the raw
  fitness and the parsimony-adjusted fitness, plus the generation statistics in
  ``run_details_``. At the first non-finite value the fit stops and raises
  :class:`NonFiniteFitnessError` (fail-closed).
* Tournament selection for generation g+1 uses only the fitness values of generation g, which
  have already been checked. So **no non-finite fitness can take part in evolutionary
  selection**. Within the generation in which a non-finite value first appears, gplearn's own
  bookkeeping (best-program statistics, final-program choice if it is the last generation) may
  already use it, but that generation is rejected as a whole, so its results are never used.
* After fitting, the selected program's fitness and its training predictions are checked;
  ``predict_proba`` raises on non-finite outputs for any data (fail-closed at inference).

What this does *not* guarantee: that every candidate program produces finite outputs. gplearn's
log loss clips probabilities to ``[1e-15, 1 - 1e-15]``, so a program whose output is +/-inf on
some rows still receives a finite (large) fitness and is a legitimate participant under gplearn's
defined metric. The optional population audit (``audit_rows > 0``, default off) measures how
often this happens: after every generation it executes every program on a fixed, seeded
subsample of the *training* rows and records how many programs give non-finite or saturated
(probability-clipped) outputs. The audit is purely diagnostic: it does not change gplearn's
random stream, fitness, selection or the result.

The estimator is scikit-learn compatible (``get_params``/``clone``/``Pipeline``/pickle).
It exposes ``history_`` (per-generation statistics), ``complexity_`` and ``expression_``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from gplearn.genetic import SymbolicClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from vitgp.errors import VitgpError
from vitgp.gp.inspect import program_complexity

APPROVED_FUNCTION_SET = ("add", "sub", "mul", "div", "abs", "neg")
# |output| above which gplearn's log loss clips the sigmoid probability (eps = 1e-15).
SATURATION_THRESHOLD = float(-np.log(1e-15))
_AUDIT_SEED_SALT = 0x5EED_A0D1


class NonFiniteFitnessError(VitgpError):
    """A non-finite fitness, statistic or prediction was detected (category FAILED_NONFINITE)."""

    category = "FAILED_NONFINITE"

    def __init__(self, message: str, *, where: str, generation: int | None, count: int) -> None:
        super().__init__(message)
        self.where = where
        self.generation = generation
        self.count = count

    def details(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "where": self.where,
            "generation": self.generation,
            "count": self.count,
            "message": str(self),
        }


class MonitoredSymbolicClassifier(ClassifierMixin, BaseEstimator):
    """gplearn ``SymbolicClassifier`` with per-generation non-finite monitoring."""

    def __init__(
        self,
        population_size: int = 1000,
        generations: int = 20,
        tournament_size: int = 20,
        init_depth: tuple[int, int] = (2, 6),
        init_method: str = "half and half",
        function_set: tuple[str, ...] = APPROVED_FUNCTION_SET,
        parsimony_coefficient: float = 0.001,
        p_crossover: float = 0.9,
        p_subtree_mutation: float = 0.01,
        p_hoist_mutation: float = 0.01,
        p_point_mutation: float = 0.01,
        p_point_replace: float = 0.05,
        max_samples: float = 1.0,
        const_range: tuple[float, float] = (-1.0, 1.0),
        n_jobs: int = 1,
        random_state: int | None = None,
        audit_rows: int = 0,
    ) -> None:
        self.population_size = population_size
        self.generations = generations
        self.tournament_size = tournament_size
        self.init_depth = init_depth
        self.init_method = init_method
        self.function_set = function_set
        self.parsimony_coefficient = parsimony_coefficient
        self.p_crossover = p_crossover
        self.p_subtree_mutation = p_subtree_mutation
        self.p_hoist_mutation = p_hoist_mutation
        self.p_point_mutation = p_point_mutation
        self.p_point_replace = p_point_replace
        self.max_samples = max_samples
        self.const_range = const_range
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.audit_rows = audit_rows

    # ------------------------------------------------------------------ fitting
    def _make_estimator(self) -> SymbolicClassifier:
        if isinstance(self.parsimony_coefficient, str):
            raise ValueError("parsimony_coefficient must be a number; 'auto' is not allowed")
        if self.parsimony_coefficient < 0 or not np.isfinite(self.parsimony_coefficient):
            raise ValueError("parsimony_coefficient must be a finite value >= 0")
        return SymbolicClassifier(
            population_size=self.population_size,
            generations=1,
            tournament_size=self.tournament_size,
            init_depth=tuple(self.init_depth),
            init_method=self.init_method,
            function_set=tuple(self.function_set),
            transformer="sigmoid",
            metric="log loss",
            parsimony_coefficient=float(self.parsimony_coefficient),
            p_crossover=self.p_crossover,
            p_subtree_mutation=self.p_subtree_mutation,
            p_hoist_mutation=self.p_hoist_mutation,
            p_point_mutation=self.p_point_mutation,
            p_point_replace=self.p_point_replace,
            max_samples=self.max_samples,
            const_range=tuple(self.const_range),
            warm_start=True,
            low_memory=True,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbose=0,
        )

    @staticmethod
    def _check_generation(estimator: SymbolicClassifier, generation: int) -> dict[str, Any]:
        population = [p for p in estimator._programs[-1] if p is not None]  # private API (pinned)
        raw = np.asarray([p.raw_fitness_ for p in population], dtype=np.float64)
        adjusted = np.asarray([p.fitness_ for p in population], dtype=np.float64)
        lengths = np.asarray([p.length_ for p in population], dtype=np.float64)
        for name, values in (("raw_fitness", raw), ("parsimony_adjusted_fitness", adjusted)):
            bad = int((~np.isfinite(values)).sum())
            if bad:
                raise NonFiniteFitnessError(
                    f"{bad} non-finite {name} values in generation {generation}",
                    where=name,
                    generation=generation,
                    count=bad,
                )
        details = estimator.run_details_
        stats = {
            key: float(details[key][-1])
            for key in (
                "average_length",
                "average_fitness",
                "best_length",
                "best_fitness",
                "generation_time",
            )
        }
        for key, value in stats.items():
            if not np.isfinite(value):
                raise NonFiniteFitnessError(
                    f"non-finite run_details {key} in generation {generation}",
                    where=f"run_details.{key}",
                    generation=generation,
                    count=1,
                )
        return {
            "generation": generation,
            "population": len(population),
            "mean_length": float(lengths.mean()),
            "max_length": float(lengths.max()),
            "best_length": stats["best_length"],
            "mean_raw_fitness": float(raw.mean()),
            "best_raw_fitness": float(raw.min()),
            "best_adjusted_fitness": float(adjusted.min()),
            "generation_time_s": stats["generation_time"],
        }

    def _audit_subsample(self, X: np.ndarray) -> np.ndarray | None:
        """Fixed, seeded subsample of training rows for the population audit (or ``None``)."""
        rows = int(self.audit_rows)
        if rows < 0:
            raise ValueError("audit_rows must be >= 0")
        if rows == 0:
            return None
        if self.random_state is None:
            raise ValueError("audit_rows > 0 requires an integer random_state")
        n = X.shape[0]
        if rows >= n:
            return X
        # Independent generator: gplearn's own random stream is untouched.
        rng = np.random.default_rng([int(self.random_state), _AUDIT_SEED_SALT])
        return np.ascontiguousarray(X[np.sort(rng.choice(n, size=rows, replace=False))])

    @staticmethod
    def _audit_population(estimator: SymbolicClassifier, X_audit: np.ndarray) -> dict[str, Any]:
        """Count programs with non-finite / saturated outputs on the audit rows (diagnostic)."""
        population = [p for p in estimator._programs[-1] if p is not None]  # private API (pinned)
        nonfinite = saturated = 0
        best = min(population, key=lambda p: p.raw_fitness_)
        best_nonfinite = False
        with np.errstate(all="ignore"):
            for program in population:
                out = program.execute(X_audit)
                finite = np.isfinite(out)
                if not finite.all():
                    nonfinite += 1
                    if program is best:
                        best_nonfinite = True
                elif (np.abs(out) > SATURATION_THRESHOLD).any():
                    saturated += 1
        return {
            "audit_rows": int(X_audit.shape[0]),
            "audit_nonfinite_programs": nonfinite,
            "audit_saturated_programs": saturated,
            "audit_best_program_nonfinite": best_nonfinite,
        }

    def fit(self, X, y) -> MonitoredSymbolicClassifier:
        X = np.ascontiguousarray(X, dtype=np.float64)  # avoid a dtype copy at every generation
        X_audit = self._audit_subsample(X)
        estimator = self._make_estimator()
        history = []
        audit_time = 0.0
        start = time.perf_counter()
        for generation in range(1, int(self.generations) + 1):
            estimator.set_params(generations=generation)
            estimator.fit(X, y)
            record = self._check_generation(estimator, generation)
            if X_audit is not None:
                t0 = time.perf_counter()
                record.update(self._audit_population(estimator, X_audit))
                audit_time += time.perf_counter() - t0
            history.append(record)
        self.fit_time_s_ = time.perf_counter() - start
        self.audit_time_s_ = audit_time
        program = estimator._program
        if not (np.isfinite(program.raw_fitness_) and np.isfinite(program.fitness_)):
            raise NonFiniteFitnessError(
                "selected program has non-finite fitness",
                where="selected_program",
                generation=len(history),
                count=1,
            )
        train_scores = program.execute(X)
        bad = int((~np.isfinite(train_scores)).sum())
        if bad:
            raise NonFiniteFitnessError(
                f"selected program gives {bad} non-finite training outputs",
                where="training_predictions",
                generation=len(history),
                count=bad,
            )
        # Discard the validated final population (private attribute) so the fitted model holds
        # only the selected program; inference uses ``_program`` only, and per-generation
        # statistics are kept in ``history_``. Keeps serialized size and memory meaningful.
        estimator._programs = []
        self.estimator_ = estimator
        self.classes_ = estimator.classes_
        self.n_features_in_ = X.shape[1]
        self.history_ = history
        self.expression_ = str(program)
        self.complexity_ = program_complexity(program.program)
        self.raw_fitness_ = float(program.raw_fitness_)
        self.adjusted_fitness_ = float(program.fitness_)
        self.generations_completed_ = len(history)
        return self

    # --------------------------------------------------------------- prediction
    def decision_scores(self, X) -> np.ndarray:
        """Raw program output (before the sigmoid)."""
        check_is_fitted(self, "estimator_")
        scores = self.estimator_._program.execute(np.ascontiguousarray(X, dtype=np.float64))
        bad = int((~np.isfinite(scores)).sum())
        if bad:
            raise NonFiniteFitnessError(
                f"{bad} non-finite program outputs at inference",
                where="inference_outputs",
                generation=None,
                count=bad,
            )
        return scores

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        self.decision_scores(X)  # fail closed on non-finite raw outputs
        proba = self.estimator_.predict_proba(np.ascontiguousarray(X, dtype=np.float64))
        if not np.isfinite(proba).all():
            raise NonFiniteFitnessError(
                "non-finite probabilities",
                where="predict_proba",
                generation=None,
                count=int((~np.isfinite(proba)).sum()),
            )
        return proba

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_.take(np.argmax(proba, axis=1), axis=0)

    def summary(self) -> dict[str, Any]:
        check_is_fitted(self, "estimator_")
        c = self.complexity_
        return {
            "expression": self.expression_,
            "node_count": c.node_count,
            "depth": c.depth,
            "n_distinct_features": c.n_distinct_features,
            "feature_indices": list(c.feature_indices),
            "n_constants": c.n_constants,
            "raw_fitness": self.raw_fitness_,
            "parsimony_adjusted_fitness": self.adjusted_fitness_,
            "generations_completed": self.generations_completed_,
            "fit_time_s": self.fit_time_s_,
            "audit_time_s": self.audit_time_s_,
            "history": self.history_,
        }
