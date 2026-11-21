"""Failure, retry and continuation policy for evaluation units (PHASE 6A correction).

Every failed attempt is stored as its own immutable record
(``failures/<unit>__a<NNN>__<UTC>.json``); nothing is overwritten or deleted. The policy only
reads those records.

Categories
* ``FAILED_NONFINITE`` (worker exit 3): a fail-closed numerical failure (non-finite fitness,
  generation statistic, selected-program fitness or reported prediction). The unit keeps its
  seed and configuration. Exactly **one controlled retry** with the identical seed and
  configuration is allowed (deterministic policy: the code path is deterministic at
  ``n_jobs = 1``, so a genuine numerical failure must repeat). Two failures with the same
  signature (where, generation, count) = ``FAILED_NONFINITE_REPRODUCIBLE``; different
  signatures = ``FAILED_NONFINITE_INCONSISTENT``. Both are terminal: the unit is reported as a
  failure and never retried again; no new seed is ever substituted.
* ``FAILED_INFRASTRUCTURE`` (any other non-zero exit or missing result: crash, out of memory,
  killed process, I/O error): transient until proven otherwise; retried on a later invocation
  with the same seed, at most ``MAX_INFRASTRUCTURE_ATTEMPTS`` attempts, then terminal
  (``FAILED_INFRASTRUCTURE_REPEATED``, manual review).

Continuation (main experiments)
* blocking (stop the run, report, wait for the owner): an infrastructure failure; a successful
  retry after a ``FAILED_NONFINITE`` attempt (non-reproduced numerical failure =
  non-determinism; the result is kept with the review flag ``nonfinite_not_reproduced``);
  ``FAILED_NONFINITE_INCONSISTENT``; more than ``MAX_TERMINAL_NONFINITE_UNITS`` terminal
  numerical failures in the scenario; a unit exceeding its worst-case runtime estimate; the
  memory guard; any integrity error.
* non-blocking (recorded and reported): up to ``MAX_TERMINAL_NONFINITE_UNITS``
  ``FAILED_NONFINITE_REPRODUCIBLE`` units; GP audit review flags; a unit slower than
  ``SLOW_FACTOR`` times its expected estimate.
"""

from __future__ import annotations

from typing import Any

NONFINITE = "FAILED_NONFINITE"
INFRASTRUCTURE = "FAILED_INFRASTRUCTURE"
MAX_INFRASTRUCTURE_ATTEMPTS = 3
MAX_TERMINAL_NONFINITE_UNITS = 2
SLOW_FACTOR = 1.5
SIGNATURE_FIELDS = ("where", "generation", "count")


def category(attempt: dict[str, Any]) -> str:
    return NONFINITE if attempt.get("error", {}).get("category") == NONFINITE else INFRASTRUCTURE


def signature(attempt: dict[str, Any]) -> dict[str, Any]:
    error = attempt.get("error", {})
    return {k: error.get(k) for k in SIGNATURE_FIELDS}


def classify(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """Decide what to do with a unit that has no completed result, given its failed attempts."""
    nonfinite = [a for a in attempts if category(a) == NONFINITE]
    infra = [a for a in attempts if category(a) == INFRASTRUCTURE]
    base = {"attempts": len(attempts), "nonfinite": len(nonfinite), "infrastructure": len(infra)}
    if len(nonfinite) >= 2:
        same = signature(nonfinite[0]) == signature(nonfinite[1])
        status = "FAILED_NONFINITE_REPRODUCIBLE" if same else "FAILED_NONFINITE_INCONSISTENT"
        return {**base, "action": "terminal", "status": status, "blocking": not same}
    if len(infra) >= MAX_INFRASTRUCTURE_ATTEMPTS:
        return {
            **base,
            "action": "terminal",
            "status": "FAILED_INFRASTRUCTURE_REPEATED",
            "blocking": True,
        }
    if nonfinite:
        return {**base, "action": "run", "status": "CONTROLLED_RETRY", "blocking": False}
    if infra:
        return {**base, "action": "run", "status": "INFRASTRUCTURE_RETRY", "blocking": False}
    return {**base, "action": "run", "status": "FIRST_ATTEMPT", "blocking": False}


def is_terminal_nonfinite(decision: dict[str, Any]) -> bool:
    return decision["action"] == "terminal" and decision["status"].startswith(NONFINITE)
