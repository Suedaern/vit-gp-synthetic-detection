"""Isolated subprocess executing one evaluation unit.

Usage (internal): ``python -m vitgp.evaluation.worker PROJECT_ROOT EXPERIMENT_DIR UNIT_ID OUT_PATH``

The worker reads only ``experiment.json`` (fully resolved: candidates, folds, seeds),
loads verified *training* embeddings, runs nested selection for one outer fold and writes a
JSON result to ``OUT_PATH``. Any exception exits with a non-zero status; the parent then
records a failure, never a success. Thread limits come from the parent's environment and
are re-applied with threadpoolctl.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from vitgp.evaluation.models import build_pipeline
from vitgp.evaluation.nested import run_outer_fold
from vitgp.evaluation.splits import (
    assert_groups_not_split,
    inner_seed,
    inner_splits,
    load_training_data,
    outer_split,
    stratified_subsample,
)
from vitgp.profiling.monitor import thread_configuration
from vitgp.utils.fileio import atomic_write_json
from vitgp.utils.resources import process_peak_rss_bytes
from vitgp.utils.seeding import derive_seed


def model_seed(master_seed: int, family: str, repetition: int, outer_fold: int) -> int:
    return derive_seed(master_seed, "model", family, "rep", repetition, "outer", outer_fold)


def execute(project_root: Path, spec: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any]:
    family = unit["family"]
    fam = spec["families"][family]
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=fam["blas_threads"])
    start = time.perf_counter()
    data = load_training_data(
        project_root / spec["dataset_dir"],
        project_root / spec["cache_dir"],
        spec["dataset_id"],
        spec["protocol"],
    )
    if data.cache_manifest_sha256 != spec["cache_manifest_sha256"]:
        raise RuntimeError("embedding cache manifest differs from the experiment specification")
    if data.fold_manifest_sha256 != spec["fold_manifest_sha256"]:
        raise RuntimeError("fold manifest differs from the experiment specification")
    load_s = time.perf_counter() - start
    k = unit["outer_fold"]
    outer_train, outer_val = outer_split(data.folds, k)
    groups = data.groups if spec["protocol"] == "C" else None
    if groups is not None:
        assert_groups_not_split(outer_train, outer_val, data.groups, "outer")
    sub = unit["train_subsample"]
    if sub is not None:
        outer_train = stratified_subsample(
            outer_train,
            data.y,
            groups,
            sub,
            derive_seed(spec["master_seed"], "subsample", spec["protocol"], k, sub),
        )
    seed_inner = inner_seed(spec["master_seed"], spec["protocol"], k, spec["inner_folds"])
    inner = (
        inner_splits(outer_train, data.y, groups, spec["inner_folds"], seed_inner)
        if len(fam["candidates"]) > 1
        else []
    )
    if groups is not None:
        for inner_train, inner_val in inner:
            assert_groups_not_split(inner_train, inner_val, data.groups, "inner")
    seed = model_seed(spec["master_seed"], family, unit["repetition"], k)
    result = run_outer_fold(
        lambda params, s: build_pipeline(family, params, s, fam["n_jobs"]),
        fam["candidates"],
        X=data.X,
        y=data.y,
        outer_train=outer_train,
        outer_val=outer_val,
        inner=inner,
        seed=seed,
    )
    return {
        **unit,
        "experiment_id": spec["experiment_id"],
        "kind": spec["kind"],
        "protocol": spec["protocol"],
        "model_seed": seed,
        "inner_seed": seed_inner if inner else None,
        "n_outer_train": len(outer_train),
        "n_outer_val": len(outer_val),
        "load_s": load_s,
        "threads": thread_configuration(),
        "n_jobs": fam["n_jobs"],
        "worker_process_peak_rss_bytes": process_peak_rss_bytes(),
        **result,
    }


def main(argv: list[str]) -> int:
    project_root, experiment_dir, uid, out_path = (
        Path(argv[0]),
        Path(argv[1]),
        argv[2],
        Path(argv[3]),
    )
    spec = json.loads((experiment_dir / "experiment.json").read_text(encoding="utf-8"))
    from vitgp.evaluation.experiment import plan_units

    unit = next(u for u in plan_units(spec) if u["unit_id"] == uid)
    atomic_write_json(out_path, execute(project_root, spec, unit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
