"""``vitgp eval ...`` command handlers (PHASE 4).

* ``plan``   resolve an experiment, list units and the number of model fits (no execution)
* ``run``    execute pending units, each in an isolated subprocess (resumable)
* ``status`` completed / failed / pending units and descriptive summaries

``main`` experiments require a clean Git working tree; ``pilot`` experiments are labelled
as such in every stored result and must never be used as research evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vitgp.data import acquire as acq
from vitgp.data.commands import EXIT_OK, Context, _tracked
from vitgp.data.manifest import manifest_sha256
from vitgp.errors import IntegrityError, RunStateError
from vitgp.evaluation.experiment import (
    ResultStore,
    fit_count,
    load_experiment_config,
    plan_units,
    resolve,
    unit_id,
)
from vitgp.evaluation.metrics import summarise_folds
from vitgp.evaluation.splits import FOLD_FILES
from vitgp.profiling.monitor import ProcessTreeMonitor
from vitgp.tracking import RunTracker
from vitgp.utils.resources import THREAD_ENV_VARS, check_resources

CACHE_ID = "0e18634ac2f81bca"  # PHASE 3 training cache (verified before every use)


def _resolve(ctx: Context, args: argparse.Namespace) -> dict[str, Any]:
    record = acq.require_acquisition(ctx.paths)
    did = record.dataset_id
    config = load_experiment_config(Path(args.experiment))
    dataset_dir = ctx.paths.dataset_dir(did)
    cache_dir = ctx.paths.artifacts_dir / "features" / did / args.cache_id / "train"
    kind, _ = FOLD_FILES[config.protocol]
    for spec in config.families.values():
        check_resources(
            ctx.config.resources.model_copy(
                update={"n_jobs": spec.n_jobs, "blas_threads": spec.blas_threads}
            )
        )
    selected: dict[str, dict[str, Any]] | None = None
    source_id: str | None = None
    if config.mode == "seed_study":
        selected, source_id = _selected_from_source(ctx, args, config)
    return resolve(
        config,
        project_root=ctx.paths.project_root,
        master_seed=ctx.config.seeds.master_seed,
        config_hash=ctx.config_hash,
        dataset_id=did,
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        cache_manifest_sha256=manifest_sha256(cache_dir),
        fold_manifest_sha256=manifest_sha256(dataset_dir / kind),
        selected_params=selected,
        selection_source_id=source_id,
    )


def _selected_from_source(
    ctx: Context, args: argparse.Namespace, config: Any
) -> tuple[dict[str, dict[str, Any]], str]:
    """Selected configuration per (family, outer fold) from a completed nested experiment."""
    source = Path(config.selection_source)
    if not source.is_absolute():  # project-relative, like search-file paths
        source = ctx.paths.project_root / source
    base_args = argparse.Namespace(**{**vars(args), "experiment": source})
    base = _resolve(ctx, base_args)
    if base["mode"] != "nested" or base["protocol"] != config.protocol:
        raise IntegrityError("seed_study source must be a nested experiment with the same protocol")
    store = _store(ctx, base)
    selected: dict[str, dict[str, Any]] = {}
    for family in config.families:
        if family not in base["families"]:
            raise IntegrityError(f"seed_study source has no family {family!r}")
        selected[family] = {}
        for fold in config.outer_folds:
            payload = store.load_unit(unit_id(family, fold, 0, None))
            if payload is None:
                raise IntegrityError(
                    f"seed_study source {base['experiment_id']} has no completed unit for "
                    f"{family} outer fold {fold} (repetition 0); run it first"
                )
            selected[family][str(fold)] = payload["selected_params"]
    return selected, base["experiment_id"]


def _store(ctx: Context, resolved: dict[str, Any]) -> ResultStore:
    return ResultStore(ctx.paths.artifacts_dir / "experiments", resolved)


def cmd_plan(ctx: Context, args: argparse.Namespace) -> int:
    resolved = _resolve(ctx, args)
    units = plan_units(resolved)
    print(
        json.dumps(
            {
                "experiment_id": resolved["experiment_id"],
                "kind": resolved["kind"],
                "protocol": resolved["protocol"],
                "n_units": len(units),
                "candidates": {f: len(s["candidates"]) for f, s in resolved["families"].items()},
                "fits": fit_count(resolved),
            },
            indent=1,
        )
    )
    return EXIT_OK


def _run_unit(
    ctx: Context, store: ResultStore, unit: dict[str, Any], family_spec: dict[str, Any]
) -> dict[str, Any]:
    env = dict(os.environ)
    for name in THREAD_ENV_VARS:
        env[name] = str(family_spec["blas_threads"])
    with tempfile.TemporaryDirectory(dir=store.dir) as tmp:
        out = Path(tmp) / "result.json"
        cmd = [
            sys.executable,
            "-m",
            "vitgp.evaluation.worker",
            str(ctx.paths.project_root),
            str(store.dir),
            unit["unit_id"],
            str(out),
        ]
        start = time.perf_counter()
        proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        with ProcessTreeMonitor(proc.pid) as monitor:
            stdout, stderr = proc.communicate()
        wall = time.perf_counter() - start
        if proc.returncode != 0 or not out.is_file():
            failure_file = Path(tmp) / "failure.json"
            category = (
                json.loads(failure_file.read_text(encoding="utf-8"))
                if failure_file.is_file()
                else {"category": "FAILED"}
            )
            store.save_failure(
                unit["unit_id"],
                {
                    **unit,
                    "returncode": proc.returncode,
                    "wall_s": wall,
                    "error": category,
                    "stderr_tail": stderr[-4000:],
                    "stdout_tail": stdout[-1000:],
                    **monitor.result(),
                },
            )
            raise RunStateError(
                f"unit {unit['unit_id']} failed [{category['category']}] (exit {proc.returncode})"
            )
        payload = json.loads(out.read_text(encoding="utf-8"))
    payload.update(unit_wall_s=wall, **monitor.result(), git=ctx.git)
    store.save_unit(unit["unit_id"], payload)
    return payload


def cmd_run(ctx: Context, args: argparse.Namespace) -> int:
    resolved = _resolve(ctx, args)
    if resolved["kind"] == "main" and ctx.git.get("dirty") is not False:
        raise RunStateError("main experiments require a clean Git working tree (commit first)")
    store = _store(ctx, resolved)

    def body(run: RunTracker) -> int:
        store.initialise(ctx.git)
        run.log_external_artifact(
            "experiment-spec", store.dir / "experiment.json", ctx.paths.project_root
        )
        done = failed = skipped = 0
        pending = []
        for unit in plan_units(resolved):
            if store.load_unit(unit["unit_id"]) is not None:
                skipped += 1
            else:
                pending.append(unit)
        if args.max_units is not None:
            pending = pending[: args.max_units]
        for unit in pending:
            label = f"[{resolved['kind']}] {unit['unit_id']}"
            print(f"{label}: running", flush=True)
            try:
                result = _run_unit(ctx, store, unit, resolved["families"][unit["family"]])
            except RunStateError as exc:
                failed += 1
                print(f"{label}: FAILED ({exc})", flush=True)
                continue
            done += 1
            m = result["outer"]["metrics"]
            print(
                f"{label}: outer ROC-AUC {m['roc_auc']:.4f} acc {m['accuracy']:.4f} | "
                f"search {result['search_s']:.1f}s refit {result['outer']['fit_s']:.1f}s | "
                f"peak tree RSS {result['sampled_peak_tree_rss_bytes'] / 2**20:.0f} MiB",
                flush=True,
            )
        run.log_metrics({"units_completed": done, "units_failed": failed, "units_skipped": skipped})
        print(
            f"{resolved['experiment_id']}: completed {done}, failed {failed}, "
            f"already done {skipped}"
        )
        if failed:
            raise RunStateError(f"{failed} unit(s) failed; see {store.dir / 'failures'}")
        return EXIT_OK

    return _tracked(ctx, f"eval-{resolved['name']}", body)


def summarise(store: ResultStore) -> dict[str, Any]:
    per_family: dict[str, list[dict[str, Any]]] = {}
    pending = []
    for unit in plan_units(store.resolved):
        payload = store.load_unit(unit["unit_id"])
        if payload is None:
            pending.append(unit["unit_id"])
        else:
            per_family.setdefault(unit["family"], []).append(payload)
    out: dict[str, Any] = {
        "experiment_id": store.resolved["experiment_id"],
        "kind": store.resolved["kind"],
        "label": "PILOT - exploratory, not research evidence"
        if store.resolved["kind"] == "pilot"
        else "main",
        "pending": pending,
        "failures": store.failures(),
        "families": {},
    }
    for family, units in per_family.items():
        out["families"][family] = {
            "n_units": len(units),
            "outer_summary": summarise_folds([u["outer"]["metrics"] for u in units]),
            "mean_search_s": sum(u["search_s"] for u in units) / len(units),
            "mean_refit_s": sum(u["outer"]["fit_s"] for u in units) / len(units),
            "max_tree_rss_mib": max(u["sampled_peak_tree_rss_bytes"] for u in units) / 2**20,
        }
    return out


def cmd_status(ctx: Context, args: argparse.Namespace) -> int:
    store = _store(ctx, _resolve(ctx, args))
    if not (store.dir / "experiment.json").exists():
        raise IntegrityError(f"experiment not started: {store.dir.name}")
    print(json.dumps(summarise(store), indent=1))
    return EXIT_OK


def add_eval_parser(commands: argparse._SubParsersAction, dispatch: Callable) -> None:
    ev = commands.add_parser("eval", help="training-only baseline evaluation (PHASE 4)")
    sub = ev.add_subparsers(dest="eval_command", metavar="SUBCOMMAND", required=True)

    def add(name: str, help_text: str, handler: Callable) -> argparse.ArgumentParser:
        parser = sub.add_parser(name, help=help_text, description=help_text)
        parser.add_argument(
            "--config",
            type=Path,
            default=None,
            help="project configuration (default: configs/default.yaml)",
        )
        parser.add_argument("--experiment", type=Path, required=True, help="experiment YAML file")
        parser.add_argument("--cache-id", default=CACHE_ID, help="training embedding cache id")
        parser.set_defaults(handler=lambda args, root=None: dispatch(handler, args))
        return parser

    add("plan", "resolve an experiment and count units and model fits (no execution)", cmd_plan)
    run = add("run", "run pending units in isolated subprocesses (resumable)", cmd_run)
    run.add_argument("--max-units", type=int, default=None, help="run at most N pending units")
    add("status", "summarise completed, failed and pending units", cmd_status)
