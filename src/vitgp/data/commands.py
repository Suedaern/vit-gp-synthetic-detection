"""``vitgp data ...`` command handlers.

Pipeline order (each step requires the previous one):

    acquire -> validate -> index -> audit -> integrity -> folds      (+ status, verify)

Every step except ``status``/``verify`` runs inside a ``RunTracker`` run that
records wall/CPU time, memory and hashed references to the artifacts it wrote.
Existing artifacts are verified and reported, never regenerated or overwritten;
to recompute one, delete its directory deliberately.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vitgp.config import (
    DEFAULT_CONFIG_RELPATH,
    ProjectConfig,
    config_hash,
    load_config,
    resolve_paths,
)
from vitgp.data import acquire as acq
from vitgp.data.audit import run_audit
from vitgp.data.folds import (
    FOLDS_NAME,
    GROUP_FOLDS_NAME,
    assign_folds,
    assign_group_folds,
    fold_parameters,
    group_fold_parameters,
    group_fold_spread,
    read_folds,
    validate_fold_table,
    validate_group_fold_table,
    write_folds,
)
from vitgp.data.index import (
    TEST_INDEX_RELPATH,
    TRAIN_INDEX_NAME,
    build_index_records,
    load_train_index,
    write_index,
)
from vitgp.data.integrity import STATUS_PASS, integrity_procedure, run_integrity_check
from vitgp.data.layout import ARTIFACT_KINDS, DataPaths
from vitgp.data.manifest import (
    build_manifest,
    load_artifact_manifest,
    manifest_sha256,
    staged_artifact,
    verify_artifact,
    write_manifest,
)
from vitgp.data.protocol_b import DEFINITION as PROTOCOL_B_DEFINITION
from vitgp.data.protocol_b import MASK_RELPATH, exact_overlap_mask, write_mask
from vitgp.data.restricted import load_test_index
from vitgp.data.validation import validate_dataset
from vitgp.errors import ConfigError, DataError, IntegrityError, ValidationFailedError
from vitgp.tracking import RunTracker
from vitgp.utils.environment import collect_environment
from vitgp.utils.fileio import atomic_write_json
from vitgp.utils.git import git_info
from vitgp.utils.hashing import sha256_file
from vitgp.utils.resources import ResourceMonitor, apply_thread_limits, check_memory_guard

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_REVIEW_REQUIRED = 7


@dataclass(frozen=True)
class Context:
    config: ProjectConfig
    config_hash: str
    paths: DataPaths
    runs_dir: Path
    git: dict[str, Any]


def _context(args: argparse.Namespace, project_root: Path | None) -> Context:
    if project_root is None:
        raise ConfigError("no project root found; run inside the repository or pass --project-root")
    config_path = Path(args.config) if args.config else project_root / DEFAULT_CONFIG_RELPATH
    config = load_config(config_path)
    return Context(
        config=config,
        config_hash=config_hash(config),
        paths=DataPaths.from_config(config, project_root),
        runs_dir=resolve_paths(config, project_root).runs_dir,
        git=git_info(project_root).to_dict(),
    )


def _tracked(ctx: Context, name: str, body: Callable[[RunTracker], int]) -> int:
    apply_thread_limits(ctx.config.resources.blas_threads)
    check_memory_guard(ctx.config.resources.memory_guard_gb)
    with RunTracker(
        ctx.runs_dir,
        name=f"data-{name}",
        config=ctx.config.model_dump(mode="json"),
        config_hash=ctx.config_hash,
        git=ctx.git,
        environment=collect_environment(ctx.paths.project_root),
    ) as run:
        with ResourceMonitor() as monitor:
            code = body(run)
        res = monitor.result
        run.log_metrics({f"resource.{k}": v for k, v in res.items() if v is not None})
        print(
            f"[{name}] wall {res['wall_time_s']:.1f} s, CPU {res['cpu_time_s']:.1f} s, "
            f"peak RSS {(res['process_peak_rss_bytes'] or 0) / 2**20:.0f} MiB "
            f"(run {run.run_id})"
        )
    return code


def _record_artifact(run: RunTracker, ctx: Context, kind: str, directory: Path) -> None:
    run.log_external_artifact(
        f"{kind}-manifest", directory / "manifest.json", ctx.paths.project_root
    )


def _dataset_base(ctx: Context, record: acq.AcquisitionRecord) -> Path:
    return ctx.paths.project_root / record.extraction.root_relpath


def _existing(directory: Path, kind: str, dataset_id: str) -> bool:
    if directory.exists():
        verify_artifact(directory, kind=kind, dataset_id=dataset_id)
        print(
            f"{kind}: existing artifact verified ({directory.name}/manifest.json "
            f"sha256 {manifest_sha256(directory)[:16]}); not regenerated"
        )
        return True
    return False


def _require(directory: Path, kind: str, dataset_id: str, hint: str) -> None:
    if not directory.exists():
        raise DataError(f"{kind} artifact missing; run 'vitgp data {hint}' first")
    verify_artifact(directory, kind=kind, dataset_id=dataset_id)


# ---------------------------------------------------------------------- acquire
def cmd_acquire(ctx: Context, args: argparse.Namespace) -> int:
    def body(run: RunTracker) -> int:
        if args.archive:
            record, created = acq.import_archive(ctx.config.dataset, ctx.paths, Path(args.archive))
        else:
            record, created = acq.acquire_from_kaggle(ctx.config.dataset, ctx.paths)
        run.log_metrics(
            {
                "archive_size_bytes": record.archive.size_bytes,
                "n_files": record.extraction.n_files,
                "created": int(created),
            }
        )
        run.log_external_artifact(
            "acquisition-manifest", ctx.paths.acquisition_manifest, ctx.paths.project_root
        )
        state = (
            "acquired"
            if created
            else "already acquired and verified (nothing downloaded or copied)"
        )
        print(
            f"Dataset {state}: id {record.dataset_id}, archive sha256 {record.archive.sha256}, "
            f"{record.extraction.n_files} files, source {record.source}, "
            f"version: {record.version_info}"
        )
        return EXIT_OK

    return _tracked(ctx, "acquire", body)


# --------------------------------------------------------------------- validate
def cmd_validate(ctx: Context, args: argparse.Namespace) -> int:
    record = acq.require_acquisition(ctx.paths)
    target = ctx.paths.artifact_dir(record.dataset_id, "validation")
    if _existing(target, "validation", record.dataset_id):
        status = load_artifact_manifest(target).summary["status"]
        print(f"validation status: {status}")
        return EXIT_OK if status == "PASS" else 5

    def body(run: RunTracker) -> int:
        acq.verify_acquisition(ctx.paths, record)
        report = validate_dataset(
            _dataset_base(ctx, record), ctx.config.dataset, n_jobs=ctx.config.resources.n_jobs
        )
        with staged_artifact(target) as staging:
            atomic_write_json(staging / "validation_report.json", report)
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="validation",
                    dataset_id=record.dataset_id,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters={"dataset": ctx.config.dataset.model_dump(mode="json")},
                    inputs={
                        "acquisition_manifest_sha256": sha256_file(ctx.paths.acquisition_manifest)
                    },
                    summary={
                        "status": report["status"],
                        "counts": report["counts"],
                        "n_fatal": report["n_fatal"],
                        "n_warnings": report["n_warnings"],
                    },
                ),
            )
        _record_artifact(run, ctx, "validation", target)
        run.log_metrics(
            {
                "n_images": report["n_images"],
                "n_fatal": report["n_fatal"],
                "n_warnings": report["n_warnings"],
            }
        )
        print(
            json.dumps(
                {k: report[k] for k in ("status", "counts", "formats", "image_sizes", "modes")},
                indent=1,
            )
        )
        for item in report["fatal"]:
            print(
                f"FATAL {item['code']}: {item['count']} ({item['message']}) "
                f"e.g. {item['examples'][:3]}"
            )
        for item in report["warnings"]:
            print(f"WARNING {item['code']}: {item['count']} ({item['message']})")
        if report["status"] != "PASS":
            raise ValidationFailedError(
                f"validation FAILED with {report['n_fatal']} fatal finding(s); see report"
            )
        return EXIT_OK

    return _tracked(ctx, "validate", body)


# ------------------------------------------------------------------------ index
def cmd_index(ctx: Context, args: argparse.Namespace) -> int:
    record = acq.require_acquisition(ctx.paths)
    validation = ctx.paths.artifact_dir(record.dataset_id, "validation")
    _require(validation, "validation", record.dataset_id, "validate")
    vmanifest = load_artifact_manifest(validation)
    if vmanifest.summary["status"] != "PASS":
        raise ValidationFailedError("validation did not pass; indexing is refused")
    target = ctx.paths.artifact_dir(record.dataset_id, "index")
    if _existing(target, "index", record.dataset_id):
        return EXIT_OK

    def body(run: RunTracker) -> int:
        root, records = build_index_records(
            _dataset_base(ctx, record), ctx.config.dataset, n_jobs=ctx.config.resources.n_jobs
        )
        train = [r for r in records if r.split == "train"]
        test = [r for r in records if r.split == "test"]
        counts = {
            s: {
                c: sum(1 for r in records if r.split == s and r.class_name == c)
                for c in ("REAL", "FAKE")
            }
            for s in ("train", "test")
        }
        if counts != vmanifest.summary["counts"]:
            raise IntegrityError(
                f"index counts {counts} differ from validated counts {vmanifest.summary['counts']}"
            )
        with staged_artifact(target) as staging:
            write_index(staging / TRAIN_INDEX_NAME, train)
            write_index(staging / TEST_INDEX_RELPATH, test)
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="index",
                    dataset_id=record.dataset_id,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters={
                        "index_schema_version": 1,
                        "dataset_root": ctx.paths.rel(root),
                        "ordering": "image_id ascending (Unicode code points)",
                        "test_index_access": "vitgp.data.restricted only",
                    },
                    inputs={
                        "acquisition_manifest_sha256": sha256_file(ctx.paths.acquisition_manifest),
                        "validation_manifest_sha256": manifest_sha256(validation),
                    },
                    summary={"counts": counts, "n_train": len(train), "n_test": len(test)},
                ),
            )
        _record_artifact(run, ctx, "index", target)
        run.log_metrics({"n_train": len(train), "n_test": len(test)})
        print(f"Index written: {len(train)} train records, {len(test)} test records (restricted)")
        return EXIT_OK

    return _tracked(ctx, "index", body)


# ------------------------------------------------------------------------ audit
def cmd_audit(ctx: Context, args: argparse.Namespace) -> int:
    record = acq.require_acquisition(ctx.paths)
    index_dir = ctx.paths.artifact_dir(record.dataset_id, "index")
    _require(index_dir, "index", record.dataset_id, "index")
    target = ctx.paths.artifact_dir(record.dataset_id, "audit")
    if _existing(target, "audit", record.dataset_id):
        return EXIT_OK

    def body(run: RunTracker) -> int:
        train = load_train_index(index_dir, record.dataset_id)
        root = ctx.paths.project_root / load_artifact_manifest(index_dir).parameters["dataset_root"]
        with staged_artifact(target) as staging:
            report = run_audit(
                root,
                train,
                threshold=ctx.config.audit.phash_hamming_threshold,
                preview_pairs=ctx.config.audit.preview_pairs,
                out_dir=staging,
                n_jobs=ctx.config.resources.n_jobs,
            )
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="audit",
                    dataset_id=record.dataset_id,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters={
                        "scope": "train",
                        **ctx.config.audit.model_dump(mode="json"),
                        "phash": "64-bit DCT pHash, imagehash-compatible",
                    },
                    inputs={"index_manifest_sha256": manifest_sha256(index_dir)},
                    summary={
                        "exact_duplicates": report["exact_duplicates"],
                        "near_duplicate_candidate_pairs": report["near_duplicates"][
                            "n_candidate_pairs"
                        ],
                        "near_duplicate_components": report["near_duplicates"]["n_components"],
                    },
                ),
            )
        _record_artifact(run, ctx, "audit", target)
        run.log_metrics(
            {
                "n_images": report["n_images"],
                "near_candidate_pairs": report["near_duplicates"]["n_candidate_pairs"],
            }
        )
        print((target / "audit_summary.md").read_text(encoding="utf-8"))
        return EXIT_OK

    return _tracked(ctx, "audit", body)


def _train_phashes(audit_dir: Path, train_ids: list[str]) -> np.ndarray:
    with (audit_dir / "train_audit_features.csv").open(encoding="utf-8", newline="") as handle:
        rows = [(row["image_id"], int(row["phash"], 16)) for row in csv.DictReader(handle)]
    if [r[0] for r in rows] != train_ids:
        raise IntegrityError("audit features do not align with the training index")
    return np.asarray([r[1] for r in rows], dtype=np.uint64)


# -------------------------------------------------------------------- integrity
def cmd_integrity(ctx: Context, args: argparse.Namespace) -> int:
    record = acq.require_acquisition(ctx.paths)
    did = record.dataset_id
    index_dir = ctx.paths.artifact_dir(did, "index")
    audit_dir = ctx.paths.artifact_dir(did, "audit")
    _require(index_dir, "index", did, "index")
    _require(audit_dir, "audit", did, "audit")
    threshold = ctx.config.audit.phash_hamming_threshold
    procedure = integrity_procedure(threshold)
    proc_dir = ctx.paths.artifact_dir(did, "integrity_procedure")
    if proc_dir.exists():
        verify_artifact(proc_dir, kind="integrity_procedure", dataset_id=did)
        recorded = json.loads((proc_dir / "procedure.json").read_text(encoding="utf-8"))
        if recorded != procedure:
            raise IntegrityError(
                "the recorded integrity procedure differs from the current configuration; "
                "the procedure is frozen once recorded"
            )
    else:
        with staged_artifact(proc_dir) as staging:  # recorded BEFORE execution
            atomic_write_json(staging / "procedure.json", procedure)
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="integrity_procedure",
                    dataset_id=did,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters=procedure,
                ),
            )
        print(
            "Integrity procedure recorded before execution: "
            f"sha256 {manifest_sha256(proc_dir)[:16]}"
        )
    target = ctx.paths.artifact_dir(did, "integrity")
    if _existing(target, "integrity", did):
        status = load_artifact_manifest(target).summary["status"]
        print(f"integrity status: {status}")
        return EXIT_OK if status == STATUS_PASS else EXIT_REVIEW_REQUIRED

    def body(run: RunTracker) -> int:
        train = load_train_index(index_dir, did)
        train_phashes = _train_phashes(audit_dir, [r.image_id for r in train])
        test = load_test_index(
            index_dir,
            did,
            purpose="cross_split_integrity",
            ledger=ctx.paths.ledger,
            project_root=ctx.paths.project_root,
        )
        root = ctx.paths.project_root / load_artifact_manifest(index_dir).parameters["dataset_root"]
        report = run_integrity_check(
            root,
            train,
            train_phashes,
            test,
            threshold=threshold,
            n_jobs=ctx.config.resources.n_jobs,
        )
        with staged_artifact(target) as staging:
            atomic_write_json(staging / "integrity_report.json", report)
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="integrity",
                    dataset_id=did,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters={"procedure_version": procedure["procedure_version"]},
                    inputs={
                        "procedure_manifest_sha256": manifest_sha256(proc_dir),
                        "index_manifest_sha256": manifest_sha256(index_dir),
                        "audit_manifest_sha256": manifest_sha256(audit_dir),
                    },
                    summary={k: v for k, v in report.items() if k != "note"},
                ),
            )
        _record_artifact(run, ctx, "integrity", target)
        run.log_metrics({k: v for k, v in report.items() if k.startswith("n_")})
        print(json.dumps(report, indent=1))
        if report["status"] != STATUS_PASS:
            print(
                "Overlap detected: document as a benchmark limitation and escalate for review. "
                "The official split was not modified."
            )
            return EXIT_REVIEW_REQUIRED
        return EXIT_OK

    return _tracked(ctx, "integrity", body)


# ------------------------------------------------------------------------ folds
def _duplicate_groups(audit_dir: Path) -> dict[str, list[list[str]]] | None:
    path = audit_dir / "train_duplicate_groups.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "exact_pixel_sha256_groups": data["exact_pixel_sha256_groups"],
        "near_duplicate_components": data["near_duplicate_candidates"]["components"],
    }


def cmd_folds(ctx: Context, args: argparse.Namespace) -> int:
    import sklearn

    record = acq.require_acquisition(ctx.paths)
    did = record.dataset_id
    index_dir = ctx.paths.artifact_dir(did, "index")
    _require(index_dir, "index", did, "index")
    train = load_train_index(index_dir, did)
    params = fold_parameters(
        ctx.config.seeds.master_seed,
        ctx.config.cv.seed_name,
        ctx.config.cv.n_splits,
        sha256_file(index_dir / TRAIN_INDEX_NAME),
    )
    target = ctx.paths.artifact_dir(did, "folds")
    if target.exists():
        manifest = verify_artifact(target, kind="folds", dataset_id=did)
        if manifest.parameters != params:
            raise IntegrityError(
                "existing fold artifact is incompatible with the current configuration/index; "
                "refusing to regenerate. Review and remove it manually if intended."
            )
        validate_fold_table(read_folds(target / FOLDS_NAME), train, ctx.config.cv.n_splits)
        print(
            f"folds: existing artifact verified and compatible (seed {params['seed']}); "
            "not regenerated"
        )
        return EXIT_OK

    def body(run: RunTracker) -> int:
        folds = assign_folds(train, n_splits=params["n_splits"], seed=params["seed"])
        rows = [(r.image_id, r.label, f) for r, f in zip(train, folds, strict=True)]
        per_fold = validate_fold_table(rows, train, params["n_splits"])
        fold_of = {r[0]: r[2] for r in rows}
        audit_dir = ctx.paths.artifact_dir(did, "audit")
        groups = _duplicate_groups(audit_dir) if audit_dir.exists() else None
        spread = (
            {name: group_fold_spread(g, fold_of) for name, g in groups.items()}
            if groups is not None
            else "audit not available"
        )
        with staged_artifact(target) as staging:
            write_folds(staging / FOLDS_NAME, train, folds)
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="folds",
                    dataset_id=did,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters=params,
                    inputs={"index_manifest_sha256": manifest_sha256(index_dir)},
                    summary={
                        "per_fold_counts": per_fold,
                        "sklearn_version": sklearn.__version__,
                        "duplicate_group_fold_spread": spread,
                        "note": "Stratified (not group-aware) folds; "
                        "groups spanning folds are reported only.",
                    },
                ),
            )
        _record_artifact(run, ctx, "folds", target)
        print(
            json.dumps(
                {"seed": params["seed"], "per_fold_counts": per_fold, "group_spread": spread},
                indent=1,
            )
        )
        return EXIT_OK

    return _tracked(ctx, "folds", body)


# ------------------------------------------------------------------ status/verify
def cmd_status(ctx: Context, args: argparse.Namespace) -> int:
    creds = acq.credentials_status()
    print(f"Kaggle credentials present: {creds['available']} (values are never read)")
    record = acq.load_acquisition(ctx.paths)
    if record is None:
        print("Dataset: not acquired")
        return EXIT_OK
    print(
        f"Dataset: {record.dataset_name} id {record.dataset_id} "
        f"({record.source}, acquired {record.acquired_at})"
    )
    for kind in ARTIFACT_KINDS:
        directory = ctx.paths.artifact_dir(record.dataset_id, kind)
        state = "present" if directory.exists() else "missing"
        if directory.exists():
            summary = load_artifact_manifest(directory).summary
            if "status" in summary:
                state += f" ({summary['status']})"
        print(f"  {kind:<20} {state}")
    return EXIT_OK


def cmd_verify(ctx: Context, args: argparse.Namespace) -> int:
    record = acq.require_acquisition(ctx.paths)
    result = acq.verify_acquisition(ctx.paths, record, deep=args.deep)
    print(f"acquisition: OK ({result['n_files']} files, deep={result['deep']})")
    for kind in ARTIFACT_KINDS:
        directory = ctx.paths.artifact_dir(record.dataset_id, kind)
        if not directory.exists():
            print(f"{kind}: missing")
            continue
        verify_artifact(directory, kind=kind, dataset_id=record.dataset_id)
        if kind in ("folds", "group_folds"):
            train = load_train_index(
                ctx.paths.artifact_dir(record.dataset_id, "index"), record.dataset_id
            )
            if kind == "folds":
                rows = read_folds(directory / FOLDS_NAME)
                validate_fold_table(rows, train, ctx.config.cv.n_splits)
            else:
                rows = read_folds(directory / GROUP_FOLDS_NAME)
                validate_group_fold_table(rows, train, ctx.config.cv.n_splits)
        print(f"{kind}: OK (manifest sha256 {manifest_sha256(directory)[:16]})")
    return EXIT_OK


# ------------------------------------------------------------- Protocol C / B
def cmd_group_folds(ctx: Context, args: argparse.Namespace) -> int:
    """Protocol C: separate group-aware fold artifact (original folds are untouched)."""
    import sklearn

    record = acq.require_acquisition(ctx.paths)
    did = record.dataset_id
    index_dir = ctx.paths.artifact_dir(did, "index")
    _require(index_dir, "index", did, "index")
    train = load_train_index(index_dir, did)
    params = group_fold_parameters(
        ctx.config.seeds.master_seed,
        ctx.config.cv.group_seed_name,
        ctx.config.cv.n_splits,
        sha256_file(index_dir / TRAIN_INDEX_NAME),
    )
    target = ctx.paths.artifact_dir(did, "group_folds")
    if target.exists():
        manifest = verify_artifact(target, kind="group_folds", dataset_id=did)
        if manifest.parameters != params:
            raise IntegrityError(
                "existing group-aware fold artifact is incompatible with the current "
                "configuration/index; refusing to regenerate"
            )
        validate_group_fold_table(
            read_folds(target / GROUP_FOLDS_NAME), train, ctx.config.cv.n_splits
        )
        print("group_folds: existing artifact verified and compatible; not regenerated")
        return EXIT_OK

    def body(run: RunTracker) -> int:
        folds = assign_group_folds(train, n_splits=params["n_splits"], seed=params["seed"])
        rows = [(r.image_id, r.label, f) for r, f in zip(train, folds, strict=True)]
        summary = validate_group_fold_table(rows, train, params["n_splits"])
        original = ctx.paths.artifact_dir(did, "folds")
        inputs = {"index_manifest_sha256": manifest_sha256(index_dir)}
        if original.exists():
            verify_artifact(original, kind="folds", dataset_id=did)
            inputs["original_folds_manifest_sha256"] = manifest_sha256(original)
            original_fold = {i: f for i, _, f in read_folds(original / FOLDS_NAME)}
            summary["n_images_with_different_fold_than_original"] = sum(
                original_fold[i] != f for i, _, f in rows
            )
        with staged_artifact(target) as staging:
            write_folds(staging / GROUP_FOLDS_NAME, train, folds)
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="group_folds",
                    dataset_id=did,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters=params,
                    inputs=inputs,
                    summary={**summary, "sklearn_version": sklearn.__version__},
                ),
            )
        _record_artifact(run, ctx, "group_folds", target)
        print(json.dumps({"seed": params["seed"], **summary}, indent=1))
        return EXIT_OK

    return _tracked(ctx, "group-folds", body)


def cmd_protocol_b_mask(ctx: Context, args: argparse.Namespace) -> int:
    """Protocol B: restricted exact-overlap exclusion mask (written once, not readable now)."""
    record = acq.require_acquisition(ctx.paths)
    did = record.dataset_id
    index_dir = ctx.paths.artifact_dir(did, "index")
    integrity_dir = ctx.paths.artifact_dir(did, "integrity")
    _require(index_dir, "index", did, "index")
    _require(integrity_dir, "integrity", did, "integrity")
    target = ctx.paths.artifact_dir(did, "protocol_b_mask")
    if _existing(target, "protocol_b_mask", did):
        return EXIT_OK
    expected = load_artifact_manifest(integrity_dir).summary["n_test_with_exact_pixel_match"]

    def body(run: RunTracker) -> int:
        train = load_train_index(index_dir, did)
        test = load_test_index(
            index_dir,
            did,
            purpose="protocol_b_exclusion_mask",
            ledger=ctx.paths.ledger,
            project_root=ctx.paths.project_root,
        )
        mask = exact_overlap_mask(train, test)
        n_excluded = sum(mask)
        if n_excluded != expected:
            raise IntegrityError(
                f"Protocol B mask excludes {n_excluded} images but the frozen integrity "
                f"check reported {expected} exact matches; refusing to write the mask"
            )
        with staged_artifact(target) as staging:
            write_mask(staging / MASK_RELPATH, test, mask)
            write_manifest(
                staging,
                build_manifest(
                    staging,
                    kind="protocol_b_mask",
                    dataset_id=did,
                    config_hash=ctx.config_hash,
                    git=ctx.git,
                    parameters={
                        "protocol": "B (exact-overlap-excluded test sensitivity)",
                        "definition": PROTOCOL_B_DEFINITION,
                        "access": "vitgp.data.protocol_b.load_protocol_b_mask "
                        "(final evaluation only)",
                    },
                    inputs={
                        "index_manifest_sha256": manifest_sha256(index_dir),
                        "integrity_manifest_sha256": manifest_sha256(integrity_dir),
                    },
                    summary={
                        "n_test": len(test),
                        "n_excluded": n_excluded,
                        "n_retained": len(test) - n_excluded,
                    },
                ),
            )
        _record_artifact(run, ctx, "protocol_b_mask", target)
        print(
            f"Protocol B mask written (restricted): {n_excluded} of {len(test)} test images "
            "excluded; mask not readable before final evaluation"
        )
        return EXIT_OK

    return _tracked(ctx, "protocol-b-mask", body)


# ------------------------------------------------------------------------ parser
def add_data_parser(commands: argparse._SubParsersAction, dispatch: Callable) -> None:
    data = commands.add_parser(
        "data", help="CIFAKE dataset engineering (acquire, validate, index, ...)"
    )
    sub = data.add_subparsers(dest="data_command", metavar="SUBCOMMAND", required=True)

    def add(name: str, help_text: str, handler: Callable) -> argparse.ArgumentParser:
        parser = sub.add_parser(name, help=help_text, description=help_text)
        parser.add_argument(
            "--config",
            type=Path,
            default=None,
            help="configuration file (default: <project-root>/configs/default.yaml)",
        )
        parser.set_defaults(handler=lambda args, root=None: dispatch(handler, args))
        return parser

    acquire = add(
        "acquire",
        "explicitly acquire the official dataset (Kaggle API or a manual archive)",
        cmd_acquire,
    )
    source = acquire.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--kaggle", action="store_true", help="download with the Kaggle CLI (needs credentials)"
    )
    source.add_argument(
        "--archive", type=Path, help="import a manually downloaded zip archive (copied, not moved)"
    )
    add("status", "show acquisition and artifact state (no changes)", cmd_status)
    add(
        "validate", "validate split structure, counts, formats, sizes and readability", cmd_validate
    )
    add("index", "build deterministic train/test indexes (test index is restricted)", cmd_index)
    add("audit", "training-only exploratory audit (duplicates, compression, statistics)", cmd_audit)
    add(
        "integrity",
        "predefined count-only train/test overlap check (exit 7 if overlap)",
        cmd_integrity,
    )
    add(
        "folds", "generate or verify stratified 5-fold assignments (training split only)", cmd_folds
    )
    add(
        "group-folds",
        "Protocol C: group-aware 5-fold sensitivity artifact (exact duplicates kept together)",
        cmd_group_folds,
    )
    add(
        "protocol-b-mask",
        "Protocol B: restricted exact-overlap test exclusion mask (not readable before PHASE 7)",
        cmd_protocol_b_mask,
    )
    verify = add("verify", "verify acquisition and all artifact hashes", cmd_verify)
    verify.add_argument("--deep", action="store_true", help="also CRC-check every extracted file")
