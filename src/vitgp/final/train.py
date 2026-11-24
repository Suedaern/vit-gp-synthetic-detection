"""Training-only final selection and refit (pre-registered procedure, docs/protocol.md §7).

For every approved family: the existing frozen candidate grid is scored by mean ROC-AUC over 3
stratified folds of the *full* official training set (seed ``derive_seed(master, "final_cv", 3)``);
the selected configuration is refitted on all training rows with the family's final seeds
(``derive_seed(master, "final_model", family, "rep", r)``; GP: r = 0..4, baselines: r = 0). No test
resource is touched. Outputs are immutable and resumable: a completed selection or model is never
recomputed or overwritten.
"""

from __future__ import annotations

import json
import pickle
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from vitgp.errors import IntegrityError
from vitgp.evaluation.models import build_pipeline, diagnostics
from vitgp.evaluation.nested import select_candidate
from vitgp.evaluation.search import candidates, load_search_config, search_hash
from vitgp.evaluation.splits import TrainingData, inner_splits
from vitgp.evaluation.worker import ids_sha256
from vitgp.final.config import FinalConfig
from vitgp.gp.estimator import NonFiniteFitnessError
from vitgp.utils.fileio import atomic_write_bytes, atomic_write_json
from vitgp.utils.hashing import canonical_json, sha256_bytes, sha256_file
from vitgp.utils.resources import process_peak_rss_bytes


def _write_once(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(
        path,
        {
            "content_sha256": sha256_bytes(canonical_json(payload).encode("utf-8")),
            "payload": payload,
        },
        overwrite=False,
    )


def read_verified(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["content_sha256"] != sha256_bytes(canonical_json(data["payload"]).encode("utf-8")):
        raise IntegrityError(f"{path} fails its content hash")
    return data["payload"]


def _preprocessing(pipeline: Any) -> dict[str, Any]:
    """Fitted preprocessing parameters (training data only)."""
    out: dict[str, Any] = {"steps": [name for name, _ in pipeline.steps]}
    if "scale" in pipeline.named_steps:
        scaler = pipeline.named_steps["scale"]
        out["scaler_mean"] = [float(v) for v in scaler.mean_]
        out["scaler_scale"] = [float(v) for v in scaler.scale_]
        out["scaler_n_samples_seen"] = int(scaler.n_samples_seen_)
    if "input_scale" in pipeline.named_steps:
        out["input_scale"] = pipeline.named_steps["input_scale"].kw_args["factor"]
    return out


def run_training(
    cfg: FinalConfig,
    data: TrainingData,
    *,
    project_root: Path,
    out_dir: Path,
    master_seed: int,
    families: list[str] | None = None,
) -> dict[str, Any]:
    """Run (or resume) selection and refits; returns a summary of what exists afterwards."""
    X, y = data.X, data.y
    all_idx = np.arange(len(y))
    split_seed = cfg.selection_seed(master_seed)
    splits = inner_splits(all_idx, y, None, cfg.selection.inner_folds, split_seed)
    split_fp = sha256_bytes(b"".join(np.sort(va).astype(np.int64).tobytes() for _, va in splits))
    train_ids = ids_sha256(data.image_ids, all_idx)
    summary: dict[str, Any] = {}
    for family in families or list(cfg.families):
        fam = cfg.families[family]
        search = load_search_config(project_root / fam.search)
        cands = candidates(search, master_seed)
        seed0 = cfg.model_seed(master_seed, family, 0)

        def factory(params, seed, _family=family, _jobs=fam.n_jobs):
            return build_pipeline(_family, params, seed, _jobs)

        sel_path = out_dir / "selection" / f"{family}.json"
        if not sel_path.exists():
            start = time.perf_counter()
            with threadpool_limits(limits=fam.blas_threads):
                if len(cands) > 1:
                    best, records = select_candidate(factory, cands, seed0, X, y, splits)
                else:
                    best, records = 0, []
            _write_once(
                sel_path,
                {
                    "family": family,
                    "search_file": Path(fam.search).as_posix(),
                    "search_hash": search_hash(search),
                    "candidates": cands,
                    "selection_records": records,
                    "selected_candidate": best,
                    "selected_params": dict(cands[best]),
                    "selection_model_seed": seed0,
                    "split_seed": split_seed,
                    "split_fingerprint": split_fp,
                    "inner_folds": cfg.selection.inner_folds,
                    "n_train": len(y),
                    "train_ids_sha256": train_ids,
                    "cache_manifest_sha256": data.cache_manifest_sha256,
                    "selection_s": time.perf_counter() - start,
                    "peak_rss_bytes": process_peak_rss_bytes(),
                },
            )
        selection = read_verified(sel_path)
        if selection["split_fingerprint"] != split_fp or selection["train_ids_sha256"] != train_ids:
            raise IntegrityError(f"{sel_path}: selection was made on different splits or rows")
        params = selection["selected_params"]
        summary[family] = {"selected_params": params, "models": {}}
        for rep in fam.repetitions:
            meta_path = out_dir / "models" / f"{family}__r{rep}.json"
            fail_path = out_dir / "failures" / f"{family}__r{rep}.json"
            if meta_path.exists():
                summary[family]["models"][rep] = read_verified(meta_path)
                continue
            if fail_path.exists():
                summary[family]["models"][rep] = {"failed": True, **read_verified(fail_path)}
                continue
            seed = cfg.model_seed(master_seed, family, rep)
            attempts = []
            pipeline = None
            for _attempt in range(2):  # FAILED_NONFINITE: one controlled retry, same seed/config
                pipeline = factory(params, seed)
                try:
                    with (
                        threadpool_limits(limits=fam.blas_threads),
                        warnings.catch_warnings(record=True) as caught,
                    ):
                        warnings.simplefilter("always", ConvergenceWarning)
                        start = time.perf_counter()
                        pipeline.fit(np.asarray(X, dtype=np.float32), y)
                        fit_s = time.perf_counter() - start
                    break
                except NonFiniteFitnessError as exc:
                    attempts.append(exc.details())
                    pipeline = None
            if pipeline is None:
                same = (
                    attempts[0]["where"] == attempts[1]["where"]
                    and attempts[0]["generation"] == attempts[1]["generation"]
                    and attempts[0]["count"] == attempts[1]["count"]
                )
                status = (
                    "FAILED_NONFINITE_REPRODUCIBLE" if same else "FAILED_NONFINITE_INCONSISTENT"
                )
                _write_once(
                    fail_path,
                    {
                        "family": family,
                        "repetition": rep,
                        "seed": seed,
                        "params": params,
                        "status": status,
                        "attempts": attempts,
                    },
                )
                summary[family]["models"][rep] = {"failed": True, "status": status}
                continue
            blob = pickle.dumps(pipeline, protocol=5)
            model_path = out_dir / "models" / f"{family}__r{rep}.pkl"
            atomic_write_bytes(model_path, blob, overwrite=False)
            meta = {
                "family": family,
                "repetition": rep,
                "seed": seed,
                "params": params,
                "model_file": model_path.name,
                "model_sha256": sha256_file(model_path),
                "model_size_bytes": len(blob),
                "fit_s": fit_s,
                "n_train": len(y),
                "train_ids_sha256": train_ids,
                "preprocessing": _preprocessing(pipeline),
                "diagnostics": diagnostics(pipeline),
                "convergence_warnings": [
                    str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
                ],
                "nonfinite_attempts_before_success": attempts,
                "review_flags": ["nonfinite_not_reproduced"] if attempts else [],
                "peak_rss_bytes": process_peak_rss_bytes(),
            }
            _write_once(meta_path, meta)
            summary[family]["models"][rep] = meta
    return summary
