"""Verified reuse of a grid-evaluation (sweep) unit as a seed-study unit (PHASE 6A correction).

A seed-study unit (family f, outer fold k, repetition r) refits the configuration selected for
fold k by the nested source experiment (repetition 0) with the model seed of repetition r. A
sweep unit (candidate c, fold k, repetition r) is *the same fit* when c is that selected
configuration, because data, preprocessing, parameters and seed coincide. It is reused only
if every identity field below matches; any difference, missing field or missing unit means
"do not reuse" and the seed-study fit is executed instead. Nothing is ever inferred.

Verified fields
* experiment level: dataset, embedding cache directory and manifest, fold manifest, protocol,
  master seed, project configuration hash, training subsample, kind, train-metrics flag,
  search-space hash, ``n_jobs`` and BLAS threads of the family;
* unit level: the nested source unit exists and selected exactly the seed study's parameters;
  the sweep unit exists with identical parameters (preprocessing, parsimony, population,
  generations, tournament, audit, all other model settings), identical model seed, identical
  training and validation sample ids (SHA-256 of image ids) and training size;
* determinism reference: the sweep unit (c, k, repetition 0) reproduces the nested refit of
  fold k exactly (same seed, expression and outer metrics). If not, no unit of fold k is reused.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vitgp.evaluation.experiment import unit_id
from vitgp.evaluation.worker import model_seed
from vitgp.utils.hashing import canonical_json, sha256_bytes

EXPERIMENT_FIELDS = (
    "dataset_id",
    "cache_dir",
    "cache_manifest_sha256",
    "fold_manifest_sha256",
    "protocol",
    "master_seed",
    "project_config_hash",
    "train_subsample",
    "kind",
    "train_metrics",
)
FAMILY_FIELDS = ("search_hash", "n_jobs", "blas_threads")
UNIT_FIELDS = ("outer_train_ids_sha256", "outer_val_ids_sha256", "n_outer_train", "n_outer_val")

Loader = Callable[[str], dict[str, Any] | None]


def payload_sha256(payload: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def _fit_identity(payload: dict[str, Any]) -> tuple[Any, ...]:
    outer = payload["outer"]
    return (
        payload["model_seed"],
        (outer.get("diagnostics") or {}).get("expression"),
        canonical_json(outer["metrics"]),
    )


def try_reuse(
    *,
    family: str,
    unit: dict[str, Any],
    study: dict[str, Any],
    sweep: dict[str, Any],
    load_source: Loader,
    load_sweep: Loader,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return ``(payload, record)``; ``payload`` is ``None`` when reuse is not permitted.

    ``study``/``sweep`` are resolved experiments; the loaders return verified unit payloads
    (``ResultStore.load_unit``) of the nested source and of the sweep experiment.
    """
    k, r = unit["outer_fold"], unit["repetition"]
    record: dict[str, Any] = {"reused": False, "sweep_experiment_id": sweep["experiment_id"]}

    def refuse(reason: str) -> tuple[None, dict[str, Any]]:
        return None, {**record, "reason": reason}

    if sweep.get("mode") != "grid_evaluation":
        return refuse("reuse source is not a grid_evaluation experiment")
    for field in EXPERIMENT_FIELDS:
        if study.get(field) != sweep.get(field):
            return refuse(f"experiment field differs: {field}")
    if family not in sweep["families"]:
        return refuse(f"reuse source has no family {family!r}")
    fam_study, fam_sweep = study["families"][family], sweep["families"][family]
    for field in FAMILY_FIELDS:
        if fam_study.get(field) != fam_sweep.get(field):
            return refuse(f"family field differs: {field}")
    selected = fam_study["selected_params_by_fold"][str(k)]
    source = load_source(unit_id(family, k, 0, None))
    if source is None or source.get("selected_params") != selected:
        return refuse("nested source unit missing or selection differs")
    try:
        cand = fam_sweep["candidates"].index(selected)
    except ValueError:
        return refuse("selected configuration is not a sweep candidate")
    reference = load_sweep(unit_id(family, k, 0, None, cand))
    if reference is None or _fit_identity(reference) != _fit_identity(source):
        return refuse("determinism reference failed (sweep repetition 0 != nested refit)")
    candidate_uid = unit_id(family, k, r, None, cand)
    payload = load_sweep(candidate_uid)
    if payload is None:
        return refuse(f"sweep unit {candidate_uid} not completed")
    if payload.get("selected_params") != selected:
        return refuse("sweep unit parameters differ")
    if payload.get("model_seed") != model_seed(study["master_seed"], family, r, k):
        return refuse("model seed differs")
    for field in UNIT_FIELDS:
        if payload.get(field) is None or payload.get(field) != source.get(field):
            return refuse(f"unit field differs or missing: {field}")
    record = {
        **record,
        "reused": True,
        "sweep_unit_id": candidate_uid,
        "sweep_content_sha256": payload_sha256(payload),
        "determinism_reference_unit_id": unit_id(family, k, 0, None, cand),
        "verified_fields": [
            *EXPERIMENT_FIELDS,
            *FAMILY_FIELDS,
            "selected_params",
            "model_seed",
            *UNIT_FIELDS,
            "determinism_reference",
        ],
    }
    reused = {
        **payload,
        **unit,
        "experiment_id": study["experiment_id"],
        "selected_candidate": None,
        "reuse": record,
    }
    return reused, record
