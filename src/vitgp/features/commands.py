"""``vitgp features ...`` command handlers (PHASE 3).

Order: check -> download -> verify-model -> benchmark -> extract --split train ->
extract --split test -> verify. Nothing here trains a classifier or computes
test metrics. The test split is accessed only via the restricted guard with the
approved ``feature_extraction`` purpose.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vitgp.data import acquire as acq
from vitgp.data.commands import EXIT_OK, Context, _record_artifact, _require, _tracked
from vitgp.data.index import TRAIN_INDEX_NAME, IndexRecord, load_train_index
from vitgp.data.manifest import load_artifact_manifest, manifest_sha256
from vitgp.data.restricted import authorize, load_test_index
from vitgp.errors import DataError, ResourceError
from vitgp.features import cache as fc
from vitgp.features.checkpoint import checkpoint_dir, download_checkpoint, verify_checkpoint
from vitgp.features.model import (
    ATTN_IMPLEMENTATION,
    ViTEmbedder,
    check_processor,
    load_encoder,
    load_processor,
    parameter_checksum,
    resolve_device,
    verify_cls_representation,
)
from vitgp.tracking import RunTracker
from vitgp.utils.fileio import atomic_write_json
from vitgp.utils.hashing import sha256_file

EMBED_DIM = 768


def _model_dir(ctx: Context) -> Path:
    f = ctx.config.features
    return checkpoint_dir(ctx.paths.project_root / f.model_cache_dir, f.checkpoint, f.revision)


def _features_root(ctx: Context) -> Path:
    return ctx.paths.artifacts_dir / "features"


def _image_root(ctx: Context) -> Path:
    record = acq.require_acquisition(ctx.paths)
    index_dir = ctx.paths.artifact_dir(record.dataset_id, "index")
    return ctx.paths.project_root / load_artifact_manifest(index_dir).parameters["dataset_root"]


def _versions() -> dict[str, str]:
    return {name: md.version(name) for name in ("torch", "transformers", "huggingface_hub")}


def _cuda_metrics(device: Any) -> dict[str, float]:
    import torch

    if device.type != "cuda":
        return {}
    return {
        "cuda.max_memory_allocated_bytes": float(torch.cuda.max_memory_allocated(device)),
        "cuda.max_memory_reserved_bytes": float(torch.cuda.max_memory_reserved(device)),
    }


def _reset_cuda(device: Any) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _load(ctx: Context, device_name: str | None = None) -> tuple[Any, Any, Any, dict[str, Any]]:
    model_dir = _model_dir(ctx)
    ckpt = verify_checkpoint(model_dir)
    if ckpt["revision"] != ctx.config.features.revision:
        raise DataError("checkpoint manifest revision differs from the configured revision")
    device = resolve_device(device_name or ctx.config.features.device)
    processor = load_processor(model_dir)
    processor_settings = check_processor(processor)
    model = load_encoder(model_dir, device)
    return model, processor, device, {"checkpoint": ckpt, "processor": processor_settings}


def _sample_train_images(ctx: Context, n: int) -> tuple[list[IndexRecord], list[Any]]:
    record = acq.require_acquisition(ctx.paths)
    train = load_train_index(ctx.paths.artifact_dir(record.dataset_id, "index"), record.dataset_id)
    root = _image_root(ctx)
    rows = train[:n]
    return rows, [fc._load_rgb(root / r.relpath, r.image_id) for r in rows]


# ----------------------------------------------------------------------- check
def cmd_check(ctx: Context, args: argparse.Namespace) -> int:
    import torch

    info = {
        **_versions(),
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info.update(
            device=torch.cuda.get_device_name(0),
            capability=".".join(map(str, torch.cuda.get_device_capability(0))),
            arch_list=torch.cuda.get_arch_list(),
            memory_free_mib=round(free / 2**20),
            memory_total_mib=round(total / 2**20),
        )
        cap = "sm_" + "".join(map(str, torch.cuda.get_device_capability(0)))
        info["native_kernels_for_device"] = cap in torch.cuda.get_arch_list()
    print(json.dumps(info, indent=1))
    if ctx.config.features.device == "cuda" and not info["cuda_available"]:
        raise ResourceError("features.device is 'cuda' but CUDA is unavailable")
    return EXIT_OK


# -------------------------------------------------------------------- download
def cmd_download(ctx: Context, args: argparse.Namespace) -> int:
    f = ctx.config.features

    def body(run: RunTracker) -> int:
        manifest = download_checkpoint(
            f.checkpoint, f.revision, ctx.paths.project_root / f.model_cache_dir
        )
        manifest_path = _model_dir(ctx) / "checkpoint_manifest.json"
        run.log_external_artifact("checkpoint-manifest", manifest_path, ctx.paths.project_root)
        print(
            json.dumps(
                {
                    "repo_id": manifest["repo_id"],
                    "revision": manifest["revision"],
                    "files": manifest["files"],
                },
                indent=1,
            )
        )
        return EXIT_OK

    return _tracked(ctx, "features-download", body)


# ---------------------------------------------------------------- verify-model
def cmd_verify_model(ctx: Context, args: argparse.Namespace) -> int:
    import torch

    def body(run: RunTracker) -> int:
        model, processor, device, meta = _load(ctx)
        before = parameter_checksum(model)
        rows, images = _sample_train_images(ctx, 8)
        pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        report: dict[str, Any] = {
            "device": str(device),
            "processor": meta["processor"],
            "pixel_values_shape": list(pixel_values.shape),
            "representation": verify_cls_representation(model, pixel_values),
        }
        embedder = ViTEmbedder(model, processor, device)
        first, second = embedder(images), embedder(images)
        report["repeat_bitwise_identical"] = bool(np.array_equal(first, second))
        singles = np.concatenate([embedder([img]) for img in images])
        report["batch8_vs_single_max_abs_diff"] = float(np.abs(first - singles).max())
        report["batch8_vs_single_bitwise_identical"] = bool(np.array_equal(first, singles))
        if device.type == "cuda":
            cpu_model = load_encoder(_model_dir(ctx), torch.device("cpu"))
            cpu = ViTEmbedder(cpu_model, processor, torch.device("cpu"))(images)
            report["cuda_vs_cpu_max_abs_diff"] = float(np.abs(first - cpu).max())
            report["cuda_vs_cpu_bitwise_identical"] = bool(np.array_equal(first, cpu))
            del cpu_model
        report["parameters_unchanged"] = parameter_checksum(model) == before
        report["requires_grad_any"] = any(p.requires_grad for p in model.parameters())
        report["training_mode"] = bool(model.training)
        report["finite"] = bool(np.isfinite(first).all())
        report["sample_image_ids"] = [r.image_id for r in rows]
        rep = report["representation"]
        ok = (
            rep["shape"] == [len(images), EMBED_DIM]
            and rep["equals_layernorm_hook_output"]
            and rep["max_abs_diff_vs_manual_layernorm"] == 0.0
            and rep["max_abs_diff_vs_pre_layernorm"] > 0.0
            and not rep["pooler_present"]
            and rep["pooler_output_is_none"]
            and report["parameters_unchanged"]
            and not report["requires_grad_any"]
            and not report["training_mode"]
            and report["finite"]
        )
        report["status"] = "PASS" if ok else "FAIL"
        path = run.artifact_path("model_verification.json")
        atomic_write_json(path, report)
        run.log_artifact("model-verification", path)
        print(json.dumps(report, indent=1))
        if not ok:
            raise DataError("model/representation verification FAILED; see report")
        return EXIT_OK

    return _tracked(ctx, "features-verify-model", body)


# ------------------------------------------------------------------- benchmark
def cmd_benchmark(ctx: Context, args: argparse.Namespace) -> int:
    import torch

    sizes = [int(s) for s in args.batch_sizes.split(",")]

    def body(run: RunTracker) -> int:
        model, processor, device, _ = _load(ctx)
        _, images = _sample_train_images(ctx, max(sizes) * (args.batches + 1))
        embedder = ViTEmbedder(model, processor, device)
        results = []
        for size in sizes:
            _reset_cuda(device)
            entry: dict[str, Any] = {"batch_size": size}
            try:
                embedder(images[:size])  # warm-up
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                n = 0
                for b in range(1, args.batches + 1):
                    batch = images[b * size : (b + 1) * size]
                    embedder(batch)
                    n += len(batch)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                entry.update(
                    images=n,
                    seconds=round(elapsed, 3),
                    images_per_s=round(n / elapsed, 1),
                    **{k: round(v / 2**20, 1) for k, v in _cuda_metrics(device).items()},
                )
                entry["status"] = "ok"
            except torch.OutOfMemoryError:
                entry["status"] = "out_of_memory"
                results.append(entry)
                print(json.dumps(entry))
                break
            results.append(entry)
            print(json.dumps(entry))
        total = torch.cuda.mem_get_info()[1] / 2**20 if device.type == "cuda" else None
        path = run.artifact_path("batch_size_benchmark.json")
        atomic_write_json(
            path,
            {
                "device": str(device),
                "total_mib": total,
                "results": results,
                "note": "peak values in MiB (allocator level, excludes CUDA context)",
            },
        )
        run.log_artifact("batch-size-benchmark", path)
        return EXIT_OK

    return _tracked(ctx, "features-benchmark", body)


# --------------------------------------------------------------------- extract
def _identity(ctx: Context, dataset_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    f = ctx.config.features
    files = meta["checkpoint"]["files"]
    return {
        "cache_schema_version": fc.CACHE_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "checkpoint": f.checkpoint,
        "revision": f.revision,
        "checkpoint_file_sha256": {name: files[name]["sha256"] for name in sorted(files)},
        "processor": meta["processor"],
        "representation": f.representation,
        "dtype": f.dtype,
        "device": f.device,
        "batch_size": f.batch_size,
        "attn_implementation": ATTN_IMPLEMENTATION,
        "library_versions": _versions(),
    }


def cmd_extract(ctx: Context, args: argparse.Namespace) -> int:
    record = acq.require_acquisition(ctx.paths)
    did = record.dataset_id
    index_dir = ctx.paths.artifact_dir(did, "index")
    _require(index_dir, "index", did, "index")
    f = ctx.config.features
    split = args.split

    def body(run: RunTracker) -> int:
        model, processor, device, meta = _load(ctx)
        identity = _identity(ctx, did, meta)
        cid = fc.cache_id(identity)
        final_dir, work_dir = fc.split_dirs(_features_root(ctx), did, cid, split)
        if split == "train":
            records = load_train_index(index_dir, did)
            index_file = index_dir / TRAIN_INDEX_NAME
        else:
            records = load_test_index(
                index_dir,
                did,
                purpose="feature_extraction",
                ledger=ctx.paths.ledger,
                project_root=ctx.paths.project_root,
            )
            index_file = index_dir / "restricted" / "test_index.csv"
        kind = f"embeddings_{split}"
        ids = [r.image_id for r in records]
        if final_dir.exists():
            if split == "test":
                authorize(
                    "test_embeddings",
                    "feature_extraction",
                    ledger=ctx.paths.ledger,
                    project_root=ctx.paths.project_root,
                    detail={"dataset_id": did, "cache": cid},
                )
            result = fc.validate_cache(
                final_dir,
                kind=kind,
                dataset_id=did,
                expected_ids=ids,
                dim=EMBED_DIM,
                restricted_access_logged=split == "test",
            )
            print(f"{split} cache {cid} already complete and verified; not recomputed")
            print(json.dumps({k: result[k] for k in ("shape", "dtype", "manifest_sha256")}))
            return EXIT_OK
        before = parameter_checksum(model)
        _reset_cuda(device)
        start = time.perf_counter()
        shards = fc.extract_split(
            records,
            _image_root(ctx),
            ViTEmbedder(model, processor, device),
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=f.shard_size,
            batch_size=f.batch_size,
            dim=EMBED_DIM,
            identity=identity,
            progress=lambda message: print(f"[{split}] {message}", flush=True),
        )
        elapsed = time.perf_counter() - start
        cuda = _cuda_metrics(device)
        if parameter_checksum(model) != before:
            raise DataError("model parameters changed during extraction")
        summary = fc.consolidate(
            records,
            final_dir=final_dir,
            work_dir=work_dir,
            shard_size=f.shard_size,
            dim=EMBED_DIM,
            kind=kind,
            dataset_id=did,
            config_hash=ctx.config_hash,
            git=ctx.git,
            parameters={**identity, "cache_id": cid, "split": split},
            inputs={
                "index_manifest_sha256": manifest_sha256(index_dir),
                f"{split}_index_sha256": sha256_file(index_file),
                "checkpoint_manifest_sha256": sha256_file(
                    _model_dir(ctx) / "checkpoint_manifest.json"
                ),
            },
            extra_summary={
                **shards,
                "extraction_seconds_this_run": round(elapsed, 1),
                **cuda,
            },
        )
        if split == "test":
            authorize(
                "test_embeddings",
                "feature_extraction",
                ledger=ctx.paths.ledger,
                project_root=ctx.paths.project_root,
                detail={"dataset_id": did, "cache": cid},
            )
        result = fc.validate_cache(
            final_dir,
            kind=kind,
            dataset_id=did,
            expected_ids=ids,
            dim=EMBED_DIM,
            restricted_access_logged=split == "test",
        )
        run.log_metrics(
            {
                f"{split}.n": summary["n"],
                f"{split}.seconds": elapsed,
                f"{split}.images_per_s": summary["n"] / max(elapsed, 1e-9),
                f"{split}.shards_resumed": shards["shards_resumed"],
                **cuda,
            }
        )
        _record_artifact(run, ctx, f"embeddings-{split}", final_dir)
        print(
            json.dumps(
                {
                    "cache_id": cid,
                    "split": split,
                    "shape": result["shape"],
                    "dtype": result["dtype"],
                    "manifest_sha256": result["manifest_sha256"],
                    "stats": result["stats"],
                    **shards,
                },
                indent=1,
            )
        )
        return EXIT_OK

    return _tracked(ctx, f"features-extract-{split}", body)


# ---------------------------------------------------------------------- verify
def cmd_verify(ctx: Context, args: argparse.Namespace) -> int:
    record = acq.require_acquisition(ctx.paths)
    did = record.dataset_id
    index_dir = ctx.paths.artifact_dir(did, "index")
    _require(index_dir, "index", did, "index")
    verify_checkpoint(_model_dir(ctx))
    root = _features_root(ctx) / did
    caches = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not caches:
        raise DataError("no embedding caches found; run 'vitgp features extract' first")
    train_ids = [r.image_id for r in load_train_index(index_dir, did)]
    for base in caches:
        train_dir = base / "train"
        if train_dir.exists():
            r = fc.validate_cache(
                train_dir,
                kind="embeddings_train",
                dataset_id=did,
                expected_ids=train_ids,
                dim=EMBED_DIM,
            )
            print(
                f"{base.name}/train: OK {r['shape']} {r['dtype']} "
                f"manifest {r['manifest_sha256'][:16]}"
            )
        test_dir = base / "restricted" / "test"
        if test_dir.exists():
            test = load_test_index(
                index_dir,
                did,
                purpose="feature_extraction",
                ledger=ctx.paths.ledger,
                project_root=ctx.paths.project_root,
            )
            authorize(
                "test_embeddings",
                "feature_extraction",
                ledger=ctx.paths.ledger,
                project_root=ctx.paths.project_root,
                detail={"dataset_id": did, "cache": base.name},
            )
            r = fc.validate_cache(
                test_dir,
                kind="embeddings_test",
                dataset_id=did,
                expected_ids=[t.image_id for t in test],
                dim=EMBED_DIM,
                restricted_access_logged=True,
            )
            print(
                f"{base.name}/restricted/test: OK {r['shape']} {r['dtype']} "
                f"manifest {r['manifest_sha256'][:16]}"
            )
    return EXIT_OK


# ---------------------------------------------------------------------- parser
def add_features_parser(commands: argparse._SubParsersAction, dispatch: Callable) -> None:
    features = commands.add_parser("features", help="frozen ViT feature extraction (PHASE 3)")
    sub = features.add_subparsers(dest="features_command", metavar="SUBCOMMAND", required=True)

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

    add("check", "report PyTorch/Transformers/CUDA compatibility (no downloads)", cmd_check)
    add(
        "download",
        "EXPLICITLY download the pinned checkpoint files and record provenance",
        cmd_download,
    )
    add(
        "verify-model",
        "verify preprocessing, CLS-after-LayerNorm output, freezing, determinism",
        cmd_verify_model,
    )
    bench = add("benchmark", "measure throughput and peak GPU memory per batch size", cmd_benchmark)
    bench.add_argument("--batch-sizes", default="1,4,8,16,32", help="comma-separated batch sizes")
    bench.add_argument("--batches", type=int, default=4, help="timed batches per size")
    extract = add("extract", "extract (or resume) embeddings for one split", cmd_extract)
    extract.add_argument("--split", choices=["train", "test"], required=True)
    add("verify", "verify checkpoint files and all embedding caches", cmd_verify)
