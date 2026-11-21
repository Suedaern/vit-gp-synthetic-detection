"""``vitgp eval ...`` command handlers (PHASE 4).

* ``plan``   resolve an experiment, list units and the number of model fits (no execution)
* ``run``    execute pending units, each in an isolated subprocess (resumable)
* ``status`` completed / failed / pending units and descriptive summaries
* ``matrix`` expand a scenario into the per-unit matrix and budget (configuration files only)
* ``freeze-check`` verify that a scenario is ready to be frozen (PHASE 6A; executes nothing)
* ``freeze`` write the immutable freeze manifest (all freeze checks must pass)
* ``stage`` run one stage (S1, ...) of a frozen scenario; ``--dry-run`` only inspects it

``main`` experiments require a clean Git working tree and a valid freeze manifest; ``pilot``
experiments are labelled as such in every stored result and must never be used as research evidence.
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
from vitgp.data.manifest import manifest_sha256, verify_artifact
from vitgp.errors import ConfigError, IntegrityError, RunStateError
from vitgp.evaluation.experiment import (
    ResultStore,
    fit_count,
    load_experiment_config,
    plan_units,
    resolve,
    unit_id,
)
from vitgp.evaluation.freeze import (
    build_freeze_manifest,
    manifest_path,
    require_frozen,
    require_scenario_frozen,
)
from vitgp.evaluation.matrix import build_matrix, load_scenario, matrix_csv
from vitgp.evaluation.metrics import summarise_folds
from vitgp.evaluation.policy import (
    INFRASTRUCTURE,
    MAX_TERMINAL_NONFINITE_UNITS,
    NONFINITE,
    SLOW_FACTOR,
    category,
    classify,
    is_terminal_nonfinite,
    signature,
)
from vitgp.evaluation.reuse import try_reuse
from vitgp.evaluation.splits import FOLD_FILES
from vitgp.profiling.monitor import ProcessTreeMonitor
from vitgp.tracking import RunTracker
from vitgp.utils.fileio import atomic_write_json, atomic_write_text
from vitgp.utils.hashing import sha256_file
from vitgp.utils.resources import THREAD_ENV_VARS, check_memory_guard, check_resources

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
    reuse_id: str | None = None
    if config.reuse_source is not None:
        reuse_args = argparse.Namespace(
            experiment=_project_path(ctx, config.reuse_source), cache_id=args.cache_id
        )
        reuse_id = _resolve(ctx, reuse_args)["experiment_id"]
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
        reuse_source_id=reuse_id,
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


class UnitFailure(RunStateError):
    """A unit attempt failed; ``record`` is the stored failure record."""

    def __init__(self, message: str, record: dict[str, Any]) -> None:
        super().__init__(message)
        self.record = record


def _run_unit(
    ctx: Context,
    store: ResultStore,
    unit: dict[str, Any],
    family_spec: dict[str, Any],
    extra: dict[str, Any] | None = None,
    flags: list[str] | None = None,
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
            error = (
                json.loads(failure_file.read_text(encoding="utf-8"))
                if failure_file.is_file()
                else {"category": INFRASTRUCTURE}
            )
            record = {
                **unit,
                **(extra or {}),
                "returncode": proc.returncode,
                "wall_s": wall,
                "error": error,
                "stderr_tail": stderr[-4000:],
                "stdout_tail": stdout[-1000:],
                "git": ctx.git,
                **monitor.result(),
            }
            store.save_failure(unit["unit_id"], record)
            raise UnitFailure(
                f"unit {unit['unit_id']} failed [{error['category']}] (exit {proc.returncode})",
                record,
            )
        payload = json.loads(out.read_text(encoding="utf-8"))
    payload.update(unit_wall_s=wall, **monitor.result(), git=ctx.git, **(extra or {}))
    if flags:
        payload["review_flags"] = [*payload.get("review_flags", []), *flags]
    store.save_unit(unit["unit_id"], payload)
    return payload


def _attempt_unit(
    ctx: Context,
    store: ResultStore,
    resolved: dict[str, Any],
    unit: dict[str, Any],
    label: str,
    extra: dict[str, Any],
) -> tuple[str, dict[str, Any] | None]:
    """Run one unit under the failure policy (``vitgp.evaluation.policy``).

    Returns ``(status, payload)``; ``payload`` is ``None`` for a terminal or infrastructure
    failure. A ``FAILED_NONFINITE`` attempt is followed by exactly one controlled retry with the
    identical seed and configuration; the seed is never changed.
    """
    family_spec = resolved["families"][unit["family"]]
    while True:
        attempts = store.attempts(unit["unit_id"])
        decision = classify(attempts)
        if decision["action"] == "terminal":
            return decision["status"], None
        retry = decision["status"] == "CONTROLLED_RETRY"
        info = dict(extra)
        if attempts:
            info["prior_attempts"] = [{"category": category(a), **signature(a)} for a in attempts]
        if retry:
            print(f"{label}: controlled retry (same seed and configuration)", flush=True)
        try:
            payload = _run_unit(
                ctx,
                store,
                unit,
                family_spec,
                info,
                flags=["nonfinite_not_reproduced"] if retry else None,
            )
        except UnitFailure as exc:
            print(f"{label}: FAILED ({exc})", flush=True)
            if category(exc.record) == NONFINITE:
                continue  # the policy decides: controlled retry or terminal
            return INFRASTRUCTURE, None
        return ("COMPLETED_AFTER_NONFINITE" if retry else "COMPLETED"), payload


def _project_path(ctx: Context, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ctx.paths.project_root / path


def _reuse_context(
    ctx: Context, args: argparse.Namespace, resolved: dict[str, Any]
) -> dict[str, Any] | None:
    config = load_experiment_config(Path(args.experiment))
    if config.reuse_source is None:
        return None
    base = {"experiment": None, "cache_id": args.cache_id}
    sweep = _resolve(
        ctx, argparse.Namespace(**{**base, "experiment": _project_path(ctx, config.reuse_source)})
    )
    if sweep["experiment_id"] != resolved.get("reuse_source_id"):
        raise IntegrityError("reuse source identity differs from the resolved experiment")
    sweep_store = _store(ctx, sweep)
    if not (sweep_store.dir / "experiment.json").exists():
        raise IntegrityError(f"reuse source {sweep['experiment_id']} not started; run it first")
    source = _resolve(
        ctx,
        argparse.Namespace(**{**base, "experiment": _project_path(ctx, config.selection_source)}),
    )
    return {"sweep": sweep, "sweep_store": sweep_store, "source_store": _store(ctx, source)}


def _terminal_units(store: ResultStore) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for unit in plan_units(store.resolved):
        uid = unit["unit_id"]
        if store.load_unit(uid) is None:
            decision = classify(store.attempts(uid))
            if decision["action"] == "terminal":
                out.append((uid, decision))
    return out


def cmd_run(ctx: Context, args: argparse.Namespace) -> int:
    resolved = _resolve(ctx, args)
    main_kind = resolved["kind"] == "main"
    if main_kind and ctx.git.get("dirty") is not False:
        raise RunStateError("main experiments require a clean Git working tree (commit first)")
    if main_kind:
        require_frozen(ctx.paths.project_root, _project_path(ctx, args.experiment))
    store = _store(ctx, resolved)
    reuse = _reuse_context(ctx, args, resolved)
    budget: dict[str, dict[str, float]] = getattr(args, "budget", None) or {}
    nonfinite_elsewhere = int(getattr(args, "nonfinite_elsewhere", 0))

    def body(run: RunTracker) -> int:
        store.initialise(ctx.git)
        run.log_external_artifact(
            "experiment-spec", store.dir / "experiment.json", ctx.paths.project_root
        )
        counts = dict.fromkeys(
            ("completed", "reused", "skipped", "terminal", "failed", "flagged", "slow"), 0
        )

        def stop(message: str) -> None:
            run.log_metrics({f"units_{k}": v for k, v in counts.items()})
            raise RunStateError(f"STOP ({resolved['experiment_id']}): {message}")

        terminal = _terminal_units(store)
        counts["terminal"] = len(terminal)

        def check_terminal() -> None:
            blocking = [uid for uid, d in terminal if d["blocking"]]
            n_nonfinite = sum(is_terminal_nonfinite(d) for _, d in terminal) + nonfinite_elsewhere
            if main_kind and blocking:
                stop(f"terminal failures need review: {blocking}")
            if main_kind and n_nonfinite > MAX_TERMINAL_NONFINITE_UNITS:
                stop(
                    f"{n_nonfinite} terminal FAILED_NONFINITE units "
                    f"(limit {MAX_TERMINAL_NONFINITE_UNITS})"
                )

        check_terminal()
        done_ids = {uid for uid, _ in terminal}
        pending = []
        for unit in plan_units(resolved):
            if unit["unit_id"] in done_ids:
                continue
            if store.load_unit(unit["unit_id"]) is not None:
                counts["skipped"] += 1
            else:
                pending.append(unit)
        if args.max_units is not None:
            pending = pending[: args.max_units]
        for unit in pending:
            uid = unit["unit_id"]
            label = f"[{resolved['kind']}] {uid}"
            extra: dict[str, Any] = {}
            if reuse is not None:
                payload, record = try_reuse(
                    family=unit["family"],
                    unit=unit,
                    study=resolved,
                    sweep=reuse["sweep"],
                    load_source=reuse["source_store"].load_unit,
                    load_sweep=reuse["sweep_store"].load_unit,
                )
                if payload is not None:
                    store.save_unit(uid, payload)
                    counts["reused"] += 1
                    print(f"{label}: reused verified sweep unit {record['sweep_unit_id']}")
                    continue
                print(f"{label}: reuse refused ({record['reason']}); executing the fit")
                extra["reuse"] = record
            check_memory_guard(ctx.config.resources.memory_guard_gb)
            print(f"{label}: running", flush=True)
            status, payload = _attempt_unit(ctx, store, resolved, unit, label, extra)
            if payload is None:
                if status == INFRASTRUCTURE:
                    counts["failed"] += 1
                    if main_kind:
                        stop(f"infrastructure failure in {uid}; see {store.dir / 'failures'}")
                    continue
                decision = classify(store.attempts(uid))
                terminal.append((uid, decision))
                counts["terminal"] += 1
                print(f"{label}: TERMINAL {decision['status']} (reported as a failure)")
                check_terminal()
                continue
            counts["completed"] += 1
            m = payload["outer"]["metrics"]
            flags = payload.get("review_flags", [])
            counts["flagged"] += bool(flags)
            print(
                f"{label}: outer ROC-AUC {m['roc_auc']:.4f} acc {m['accuracy']:.4f} | "
                f"search {payload['search_s']:.1f}s refit {payload['outer']['fit_s']:.1f}s | "
                f"wall {payload['unit_wall_s']:.0f}s | peak tree RSS "
                f"{payload['sampled_peak_tree_rss_bytes'] / 2**20:.0f} MiB"
                + (f" | REVIEW FLAGS {flags}" if flags else ""),
                flush=True,
            )
            if status == "COMPLETED_AFTER_NONFINITE" and main_kind:
                stop(f"{uid}: numerical failure not reproduced on retry (non-determinism)")
            estimate = budget.get(uid)
            if estimate:
                wall = payload["unit_wall_s"]
                if wall > estimate["worst"]:
                    stop(f"{uid} took {wall:.0f}s > worst-case estimate {estimate['worst']:.0f}s")
                if estimate["expected"] > 0 and wall > SLOW_FACTOR * estimate["expected"]:
                    counts["slow"] += 1
                    print(f"{label}: NOTE slower than {SLOW_FACTOR}x the expected estimate")
        run.log_metrics({f"units_{k}": v for k, v in counts.items()})
        print(
            f"{resolved['experiment_id']}: completed {counts['completed']}, failed "
            f"{counts['failed']}, reused {counts['reused']}, terminal {counts['terminal']}, "
            f"flagged {counts['flagged']}, already done {counts['skipped']}"
        )
        if counts["failed"]:
            raise RunStateError(f"{counts['failed']} unit(s) failed; see {store.dir / 'failures'}")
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


def cmd_matrix(ctx: Context, args: argparse.Namespace) -> int:
    """Write ``matrix_<scenario>.csv`` / ``.json`` (no data access, no execution)."""
    root = ctx.paths.project_root
    matrix = build_matrix(
        args.scenario, project_root=root, master_seed=ctx.config.seeds.master_seed
    )
    out = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    atomic_write_text(out / f"matrix_{matrix['scenario']}.csv", matrix_csv(matrix))
    atomic_write_json(out / f"matrix_{matrix['scenario']}.json", matrix)
    print(json.dumps({"matrix_sha256": matrix["matrix_sha256"], **matrix["summary"]}, indent=1))
    return EXIT_OK


def freeze_checks(ctx: Context, scenario_path: Path, cache_id: str) -> list[dict[str, Any]]:
    """Freeze-readiness checks for a scenario. Reads training artifacts only; runs nothing."""
    root = ctx.paths.project_root
    scenario = load_scenario(scenario_path)
    checks: list[dict[str, Any]] = []

    def check(name: str, fn: Callable[[], Any]) -> None:
        try:
            detail = fn()
            checks.append({"check": name, "ok": True, "detail": detail})
        except Exception as exc:  # noqa: BLE001 - every failure is reported, none swallowed
            checks.append({"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"})

    def git_clean() -> str:
        if not ctx.git.get("available") or ctx.git.get("dirty") is not False:
            raise RunStateError(f"Git working tree not clean or unavailable: {ctx.git}")
        return str(ctx.git["commit"])

    def artifacts() -> dict[str, str]:
        record = acq.require_acquisition(ctx.paths)
        did = record.dataset_id
        # archive SHA-256/size and presence/size of every extracted file (no image is read)
        acq.verify_acquisition(ctx.paths, record)
        dataset_dir = ctx.paths.dataset_dir(did)
        cache_dir = ctx.paths.artifacts_dir / "features" / did / cache_id / "train"
        verify_artifact(cache_dir, kind="embeddings_train", dataset_id=did)
        out = {
            "dataset_id": did,
            "archive_sha256": record.archive.sha256,
            "embeddings_train": manifest_sha256(cache_dir),
        }
        for kind, _ in FOLD_FILES.values():
            verify_artifact(dataset_dir / kind, kind=kind, dataset_id=did)
            out[kind] = manifest_sha256(dataset_dir / kind)
        verify_artifact(dataset_dir / "index", dataset_id=did)
        out["index"] = manifest_sha256(dataset_dir / "index")
        return out

    def ledger() -> dict[str, Any]:
        # Reads the access log only (JSON lines); no guarded resource is opened.
        log = ctx.paths.ledger
        text = log.read_text(encoding="utf-8") if log.exists() else ""
        entries = [json.loads(line) for line in text.splitlines() if line]
        if len(entries) != scenario.ledger_entries_at_freeze:
            raise IntegrityError(
                f"test-access ledger has {len(entries)} entries, expected "
                f"{scenario.ledger_entries_at_freeze} (test data accessed since freeze?)"
            )
        return {
            "entries": len(entries),
            "last": entries[-1].get("ts") if entries else None,
            "sha256": sha256_file(log) if log.exists() else None,
        }

    def resolves() -> dict[str, str]:
        ids = {}
        for entry in scenario.experiments:
            config = load_experiment_config(root / entry.path)
            if config.kind != "main":
                raise IntegrityError(f"{config.name} is not kind 'main'")
            if config.mode == "seed_study":  # source has no completed units before execution
                ids[config.name] = "seed_study (resolved after its source completes)"
                continue
            ns = argparse.Namespace(experiment=root / entry.path, cache_id=cache_id)
            resolved = _resolve(ctx, ns)
            store = _store(ctx, resolved)
            if store.dir.exists():
                raise IntegrityError(f"experiment directory already exists: {store.dir.name}")
            ids[config.name] = resolved["experiment_id"]
        return ids

    def matrix() -> dict[str, Any]:
        m = build_matrix(scenario_path, project_root=root, master_seed=ctx.config.seeds.master_seed)
        if not m["summary"]["gp_seed_requirement_met"]:
            raise IntegrityError(f"fewer than 5 GP seeds: {m['summary']['gp_seeds_by_protocol']}")
        stored = root / "docs" / "protocol" / f"matrix_{m['scenario']}.json"
        csv_file = stored.with_suffix(".csv")
        if not stored.is_file() or not csv_file.is_file():
            raise IntegrityError(f"matrix files missing; run `vitgp eval matrix` ({stored.name})")
        if json.loads(stored.read_text(encoding="utf-8")) != json.loads(json.dumps(m)):
            raise IntegrityError(f"{stored.name} is stale; regenerate with `vitgp eval matrix`")
        if csv_file.read_text(encoding="utf-8") != matrix_csv(m):
            raise IntegrityError(f"{csv_file.name} is stale; regenerate with `vitgp eval matrix`")
        return {"matrix_sha256": m["matrix_sha256"], "units": len(m["units"])}

    check("git_clean", git_clean)
    check("artifact_hashes", artifacts)
    check("test_access_ledger_unchanged", ledger)
    check("experiments_resolve_and_not_started", resolves)
    check("matrix_current_and_gp_seeds", matrix)
    return checks


def cmd_freeze_check(ctx: Context, args: argparse.Namespace) -> int:
    checks = freeze_checks(ctx, args.scenario, args.cache_id)
    print(json.dumps(checks, indent=1, default=str))
    failed = [c["check"] for c in checks if not c["ok"]]
    if failed:
        raise IntegrityError(f"freeze check failed: {failed}")
    return EXIT_OK


def cmd_freeze(ctx: Context, args: argparse.Namespace) -> int:
    """Write the immutable freeze manifest after every freeze check passes."""
    root = ctx.paths.project_root
    scenario_path = _project_path(ctx, args.scenario)
    scenario = load_scenario(scenario_path)
    target = manifest_path(root, scenario.name)
    if target.exists():
        raise IntegrityError(f"{target.name} exists; freeze manifests are immutable")
    checks = freeze_checks(ctx, scenario_path, args.cache_id)
    failed = [c["check"] for c in checks if not c["ok"]]
    if failed:
        print(json.dumps(checks, indent=1, default=str))
        raise IntegrityError(f"freeze check failed: {failed}")
    matrix = build_matrix(
        scenario_path, project_root=root, master_seed=ctx.config.seeds.master_seed
    )
    manifest = build_freeze_manifest(
        project_root=root,
        scenario=scenario,
        scenario_rel=scenario_path.resolve().relative_to(root.resolve()).as_posix(),
        git_commit=str(ctx.git["commit"]),
        checks=checks,
        matrix_sha256=matrix["matrix_sha256"],
    )
    atomic_write_json(target, manifest, overwrite=False)
    print(
        json.dumps(
            {
                "freeze_manifest": target.relative_to(root).as_posix(),
                "sha256": sha256_file(target),
                "git_commit": manifest["git_commit"],
                "files": len(manifest["files"]),
            },
            indent=1,
        )
    )
    return EXIT_OK


def cmd_stage(ctx: Context, args: argparse.Namespace) -> int:
    """Run (or with ``--dry-run`` only inspect) one execution stage of a frozen scenario."""
    root = ctx.paths.project_root
    scenario_path = _project_path(ctx, args.scenario)
    scenario = load_scenario(scenario_path)
    if args.stage not in scenario.stages:
        raise ConfigError(f"unknown stage {args.stage!r}; defined: {list(scenario.stages)}")
    manifest = require_scenario_frozen(root, scenario.name)
    matrix = build_matrix(
        scenario_path, project_root=root, master_seed=ctx.config.seeds.master_seed
    )
    if matrix["matrix_sha256"] != manifest["matrix_sha256"]:
        raise IntegrityError("experiment matrix differs from the frozen matrix")
    paths = {}
    for entry in scenario.experiments:
        paths[load_experiment_config(root / entry.path).name] = root / entry.path
    stage_names = scenario.stages[args.stage]
    report = []
    for name in stage_names:
        rows = [r for r in matrix["units"] if r["experiment"] == name]
        nonfinite_elsewhere = 0
        for other, path in paths.items():
            if other == name:
                continue
            try:
                other_store = _store(
                    ctx, _resolve(ctx, argparse.Namespace(experiment=path, cache_id=args.cache_id))
                )
            except IntegrityError:  # seed study whose source is incomplete: nothing run yet
                continue
            if (other_store.dir / "experiment.json").exists():
                nonfinite_elsewhere += sum(
                    is_terminal_nonfinite(d) for _, d in _terminal_units(other_store)
                )
        ns = argparse.Namespace(
            config=args.config,
            experiment=paths[name],
            cache_id=args.cache_id,
            max_units=args.max_units,
            budget={
                r["unit_id"]: {"expected": r["est_expected_s"], "worst": r["est_worst_s"]}
                for r in rows
            },
            nonfinite_elsewhere=nonfinite_elsewhere,
        )
        if args.dry_run:
            report.append(
                {
                    "experiment": name,
                    "units": len(rows),
                    "fits": sum(r["n_fits"] for r in rows),
                    "expected_h": round(sum(r["est_expected_s"] for r in rows) / 3600, 2),
                    "worst_h": round(sum(r["est_worst_s"] for r in rows) / 3600, 2),
                    "terminal_nonfinite_elsewhere": nonfinite_elsewhere,
                }
            )
            continue
        print(f"=== stage {args.stage}: {name} ===", flush=True)
        cmd_run(ctx, ns)
    if args.dry_run:
        print(json.dumps({"stage": args.stage, "dry_run": True, "experiments": report}, indent=1))
    else:
        print(f"stage {args.stage} complete: {stage_names}")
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

    def add_scenario(name: str, help_text: str, handler: Callable) -> argparse.ArgumentParser:
        parser = sub.add_parser(name, help=help_text, description=help_text)
        parser.add_argument("--config", type=Path, default=None, help="project configuration")
        parser.add_argument("--scenario", type=Path, required=True, help="scenario YAML file")
        parser.set_defaults(handler=lambda args, root=None: dispatch(handler, args))
        return parser

    matrix = add_scenario("matrix", "write the per-unit experiment matrix and budget", cmd_matrix)
    matrix.add_argument("--output-dir", type=Path, default=Path("docs/protocol"))
    freeze = add_scenario(
        "freeze-check", "verify freeze readiness (runs nothing)", cmd_freeze_check
    )
    freeze.add_argument("--cache-id", default=CACHE_ID, help="training embedding cache id")
    write = add_scenario("freeze", "write the immutable freeze manifest", cmd_freeze)
    write.add_argument("--cache-id", default=CACHE_ID, help="training embedding cache id")
    stage = add_scenario("stage", "run one stage of a frozen scenario (resumable)", cmd_stage)
    stage.add_argument("--stage", required=True, help="stage name, e.g. S1")
    stage.add_argument("--cache-id", default=CACHE_ID, help="training embedding cache id")
    stage.add_argument("--max-units", type=int, default=None, help="per experiment: at most N")
    stage.add_argument("--dry-run", action="store_true", help="inspect only; run nothing")
