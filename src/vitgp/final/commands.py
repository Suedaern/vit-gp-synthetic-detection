"""``vitgp final ...``: train (training only) -> freeze -> evaluate (one test event) -> report."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vitgp.data import acquire as acq
from vitgp.data.commands import EXIT_OK, Context, _tracked
from vitgp.errors import IntegrityError, RunStateError
from vitgp.evaluation.freeze import load_freeze_manifests, verify_frozen_files
from vitgp.evaluation.splits import load_training_data
from vitgp.final.config import FinalConfig, load_final_config
from vitgp.final.freeze import build_manifest, load_manifest, manifest_path, verify_manifest
from vitgp.utils.fileio import atomic_write_json

DEFAULT_CONFIG = Path("configs/final/final_eval_v1.yaml")


def _cfg(ctx: Context, args: argparse.Namespace) -> tuple[FinalConfig, str, Path]:
    root = ctx.paths.project_root
    path = args.final_config if args.final_config.is_absolute() else root / args.final_config
    cfg = load_final_config(path)
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    return cfg, rel, ctx.paths.artifacts_dir / "final" / cfg.name


def _require_clean(ctx: Context) -> None:
    if not ctx.git.get("available") or ctx.git.get("dirty") is not False:
        raise RunStateError("the final evaluation requires a clean Git working tree")


def _require_scenario(ctx: Context, cfg: FinalConfig) -> None:
    root = ctx.paths.project_root
    for path, manifest in load_freeze_manifests(root):
        if hashlib.sha256(path.read_bytes()).hexdigest() == cfg.scenario_manifest_sha256:
            verify_frozen_files(root, manifest)
            return
    raise IntegrityError("the original Scenario C freeze manifest is missing or changed")


def _ledger_state(ctx: Context) -> dict[str, Any]:
    log = ctx.paths.ledger
    text = log.read_text(encoding="utf-8") if log.exists() else ""
    entries = [line for line in text.splitlines() if line]
    return {
        "entries": len(entries),
        "sha256": hashlib.sha256(log.read_bytes()).hexdigest() if log.exists() else None,
    }


def _fit_label(m: dict[str, Any]) -> str | float:
    return "FAILED" if m.get("failed") else round(m["fit_s"], 1)


def cmd_train(ctx: Context, args: argparse.Namespace) -> int:
    cfg, _, out_dir = _cfg(ctx, args)
    _require_clean(ctx)
    _require_scenario(ctx, cfg)
    if manifest_path(ctx.paths.project_root, cfg).exists():
        raise RunStateError("final models are frozen; training is closed")
    from vitgp.final.train import run_training

    def body(run) -> int:
        did = acq.require_acquisition(ctx.paths).dataset_id
        cache = ctx.paths.artifacts_dir / "features" / did / cfg.cache_id / "train"
        data = load_training_data(ctx.paths.dataset_dir(did), cache, did, "A")
        summary = run_training(
            cfg,
            data,
            project_root=ctx.paths.project_root,
            out_dir=out_dir,
            master_seed=ctx.config.seeds.master_seed,
            families=args.family or None,
        )
        for family, s in summary.items():
            print(
                f"{family}: selected {s['selected_params']} | models "
                f"{ {r: _fit_label(m) for r, m in s['models'].items()} }"
            )
        return EXIT_OK

    return _tracked(ctx, f"final-train-{cfg.name}", body)


def cmd_freeze(ctx: Context, args: argparse.Namespace) -> int:
    cfg, rel, out_dir = _cfg(ctx, args)
    _require_clean(ctx)
    _require_scenario(ctx, cfg)
    target = manifest_path(ctx.paths.project_root, cfg)
    if target.exists():
        raise IntegrityError(f"{target.name} exists; the final-evaluation manifest is immutable")
    ledger = _ledger_state(ctx)
    if ledger["entries"] != cfg.ledger_entries_before:
        raise IntegrityError(
            f"ledger has {ledger['entries']} entries, expected {cfg.ledger_entries_before}"
        )
    if (out_dir / "predictions").exists():
        raise IntegrityError("predictions exist before the freeze")
    manifest = build_manifest(
        project_root=ctx.paths.project_root,
        cfg=cfg,
        config_rel=rel,
        out_dir=out_dir,
        master_seed=ctx.config.seeds.master_seed,
        git_commit=str(ctx.git["commit"]),
        ledger=ledger,
    )
    atomic_write_json(target, manifest, overwrite=False)
    print(
        json.dumps(
            {
                "final_manifest": target.name,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "git_commit": manifest["git_commit"],
                "models": len(manifest["models"]),
                "training_failures": list(manifest["training_failures"]),
            },
            indent=1,
        )
    )
    return EXIT_OK


def evaluation_gates(ctx: Context, cfg: FinalConfig, rel: str) -> dict[str, Any]:
    """All gates that must pass before any restricted access; returns the verified manifest."""
    if (ctx.paths.artifacts_dir / "final" / cfg.name / "predictions").exists():
        raise IntegrityError("predictions already exist: the final evaluation is never re-run")
    _require_clean(ctx)
    _require_scenario(ctx, cfg)
    manifest = load_manifest(manifest_path(ctx.paths.project_root, cfg))
    verify_manifest(ctx.paths.project_root, manifest)
    if manifest["config_file"] != rel:
        raise IntegrityError("final configuration differs from the frozen one")
    if _ledger_state(ctx) != manifest["ledger_before"]:
        raise IntegrityError("test-access ledger changed since the final freeze")
    if not manifest["models"]:
        raise RunStateError("no final models")
    return manifest


def cmd_evaluate(ctx: Context, args: argparse.Namespace) -> int:
    cfg, rel, out_dir = _cfg(ctx, args)
    manifest = evaluation_gates(ctx, cfg, rel)
    from vitgp.final.evaluate import run_evaluation

    def body(run) -> int:
        did = acq.require_acquisition(ctx.paths).dataset_id
        results = run_evaluation(
            cfg,
            manifest,
            project_root=ctx.paths.project_root,
            out_dir=out_dir,
            index_dir=ctx.paths.dataset_dir(did) / "index",
            test_cache_dir=ctx.paths.artifacts_dir
            / "features"
            / did
            / cfg.cache_id
            / "restricted"
            / "test",
            mask_dir=ctx.paths.artifact_dir(did, "protocol_b_mask"),
            dataset_id=did,
            ledger=ctx.paths.ledger,
        )
        for proto, r in results["protocols"].items():
            print(f"Protocol {proto} (n={r['n']}):")
            for key, m in r["per_model"].items():
                print(
                    f"  {key}: ROC-AUC {m['roc_auc']:.4f} acc {m['accuracy']:.4f} F1 {m['f1']:.4f}"
                )
        return EXIT_OK

    return _tracked(ctx, f"final-evaluate-{cfg.name}", body)


def cmd_report(ctx: Context, args: argparse.Namespace) -> int:
    cfg, _, out_dir = _cfg(ctx, args)
    from vitgp.final.report import build_report

    summary = build_report(ctx, cfg, out_dir)
    print(json.dumps(summary, indent=1, default=str)[:4000])
    return EXIT_OK


def add_final_parser(commands: argparse._SubParsersAction, dispatch: Callable) -> None:
    fin = commands.add_parser("final", help="PHASE 7 final evaluation")
    sub = fin.add_subparsers(dest="final_command", metavar="SUBCOMMAND", required=True)

    def add(name: str, help_text: str, handler: Callable) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--config", type=Path, default=None, help="project configuration")
        p.add_argument("--final-config", type=Path, default=DEFAULT_CONFIG)
        p.set_defaults(handler=lambda args, root=None: dispatch(handler, args))
        return p

    train = add("train", "training-only final selection and refit (resumable)", cmd_train)
    train.add_argument("--family", action="append", help="restrict to a family (repeatable)")
    add("freeze", "write the immutable final-evaluation manifest", cmd_freeze)
    add("evaluate", "single authorised test evaluation (Protocol A and B)", cmd_evaluate)
    add("report", "publication tables and figures from stored results", cmd_report)
