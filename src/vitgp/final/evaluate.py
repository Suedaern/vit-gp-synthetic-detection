"""Single authorised final evaluation on the official test split (Protocol A and B).

Opens restricted resources only through the guarded loaders with purpose ``final_evaluation``
(every access ledgered). Writes predictions first (immutable), then metrics, bootstrap intervals
and paired comparisons. Any error after test access stops the run; nothing is retried silently.
"""

from __future__ import annotations

import csv
import io
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from vitgp.data.protocol_b import load_protocol_b_mask
from vitgp.data.restricted import load_test_index
from vitgp.errors import IntegrityError
from vitgp.evaluation.metrics import binary_metrics
from vitgp.evaluation.models import continuous_score
from vitgp.features.cache import load_test_embeddings
from vitgp.final import stats
from vitgp.final.config import FinalConfig
from vitgp.final.freeze import PURPOSE
from vitgp.utils.fileio import atomic_write_json, atomic_write_text
from vitgp.utils.hashing import sha256_file

BOOT_METRICS = ("roc_auc", "accuracy", "f1", "balanced_accuracy")


def _fast(metric: str):
    def roc(y, p, s):
        return float(roc_auc_score(y, s))

    def acc(y, p, s):
        return float((y == p).mean())

    def f1(y, p, s):
        tp = float(((y == 1) & (p == 1)).sum())
        fp = float(((y == 0) & (p == 1)).sum())
        fn = float(((y == 1) & (p == 0)).sum())
        return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0

    def bal(y, p, s):
        return float(
            (
                ((p == 1) & (y == 1)).sum() / (y == 1).sum()
                + ((p == 0) & (y == 0)).sum() / (y == 0).sum()
            )
            / 2
        )

    return {"roc_auc": roc, "accuracy": acc, "f1": f1, "balanced_accuracy": bal}[metric]


def _predictions_csv(ids, y, score, pred, excluded) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["image_id", "label", "score", "pred", "protocol_b_excluded"])
    for row in zip(ids, y, score, pred, excluded, strict=True):
        w.writerow([row[0], int(row[1]), repr(float(row[2])), int(row[3]), int(row[4])])
    return buf.getvalue()


def run_evaluation(
    cfg: FinalConfig,
    manifest: dict[str, Any],
    *,
    project_root: Path,
    out_dir: Path,
    index_dir: Path,
    test_cache_dir: Path,
    mask_dir: Path,
    dataset_id: str,
    ledger: Path,
) -> dict[str, Any]:
    pred_dir = out_dir / "predictions"
    if pred_dir.exists():
        raise IntegrityError("predictions already exist: the final evaluation is never re-run")
    # ---- restricted access (ledgered) ----
    records = load_test_index(
        index_dir, dataset_id, purpose=PURPOSE, ledger=ledger, project_root=project_root
    )
    ids, X = load_test_embeddings(
        test_cache_dir, dataset_id, purpose=PURPOSE, ledger=ledger, project_root=project_root
    )
    mask = load_protocol_b_mask(
        mask_dir, dataset_id, purpose=PURPOSE, ledger=ledger, project_root=project_root
    )
    # ---- alignment and integrity ----
    if ids != [r.image_id for r in records]:
        raise IntegrityError("test embeddings are not aligned with the test index")
    if len(ids) != cfg.expected_test_rows:
        raise IntegrityError(f"expected {cfg.expected_test_rows} test rows, found {len(ids)}")
    if set(mask) != set(ids):
        raise IntegrityError("Protocol B mask ids differ from the test ids")
    y = np.asarray([r.label for r in records], dtype=np.int64)
    excluded = np.asarray([mask[i] for i in ids], dtype=np.int64)
    if int(excluded.sum()) != cfg.expected_protocol_b_excluded:
        raise IntegrityError(
            f"Protocol B mask excludes {int(excluded.sum())} images, expected "
            f"{cfg.expected_protocol_b_excluded}"
        )
    keep = np.flatnonzero(excluded == 0)
    X32 = np.asarray(X, dtype=np.float32)
    data_info = {
        "n_test": len(ids),
        "test_class_counts": {"real_0": int((y == 0).sum()), "fake_1": int((y == 1).sum())},
        "protocol_b_excluded": int(excluded.sum()),
        "protocol_b_excluded_class_counts": {
            "real_0": int(((y == 0) & (excluded == 1)).sum()),
            "fake_1": int(((y == 1) & (excluded == 1)).sum()),
        },
        "protocol_b_retained": len(keep),
        "protocol_b_class_counts": {
            "real_0": int((y[keep] == 0).sum()),
            "fake_1": int((y[keep] == 1).sum()),
        },
    }
    # ---- predictions (written first, immutable) ----
    preds: dict[str, dict[str, Any]] = {}
    for key, m in sorted(manifest["models"].items()):
        model_path = project_root / m["model_file"]
        if sha256_file(model_path) != m["model_sha256"]:
            raise IntegrityError(f"{key}: model file changed since the freeze")
        pipeline = pickle.loads(model_path.read_bytes())  # own, hash-verified artifact
        score = np.asarray(continuous_score(pipeline, X32), dtype=np.float64)
        pred = np.asarray(pipeline.predict(X32), dtype=np.int64)
        if not np.isfinite(score).all():
            raise IntegrityError(f"{key}: non-finite test scores (fail-closed)")
        path = pred_dir / f"{key}.csv"
        atomic_write_text(path, _predictions_csv(ids, y, score, pred, excluded), overwrite=False)
        preds[key] = {
            "family": m["family"],
            "repetition": m["repetition"],
            "seed": m["seed"],
            "score": score,
            "pred": pred,
            "file": path.name,
            "sha256": sha256_file(path),
        }
    # ---- metrics, bootstrap, paired comparisons ----
    master = manifest["seeds"]["master_seed"]
    protocols = {"A": np.arange(len(ids)), "B": keep}
    results: dict[str, Any] = {"data": data_info, "protocols": {}}
    for proto, rows in protocols.items():
        yy = y[rows]
        boot = stats.stratified_bootstrap_indices(
            yy, cfg.bootstrap.n_resamples, cfg.bootstrap_seed(master, proto)
        )
        per_model, reps = {}, {}
        for key, p in preds.items():
            sc, pr = p["score"][rows], p["pred"][rows]
            per_model[key] = binary_metrics(yy, pr, sc)
            reps[key] = {m: stats.replicate(_fast(m), yy, pr, sc, boot) for m in BOOT_METRICS}
            per_model[key]["bootstrap_ci"] = {
                m: stats.bootstrap_ci(reps[key][m], per_model[key][m], cfg.bootstrap.confidence)
                for m in BOOT_METRICS
            }
        gp_keys = sorted(k for k in preds if preds[k]["family"] == "gp")
        gp: dict[str, Any] = {}
        comparisons: dict[str, Any] = {}
        if gp_keys:
            for m in (*BOOT_METRICS, "precision", "recall"):
                vals = [per_model[k][m] for k in gp_keys]
                gp[m] = {
                    "mean": float(np.mean(vals)),
                    "sd_over_seeds": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(min(vals)),
                    "max": float(max(vals)),
                    "per_seed": vals,
                }
            gp_rep = {m: np.mean([reps[k][m] for k in gp_keys], axis=0) for m in BOOT_METRICS}
            gp["bootstrap_ci_of_seed_mean"] = {
                m: stats.bootstrap_ci(gp_rep[m], gp[m]["mean"], cfg.bootstrap.confidence)
                for m in BOOT_METRICS
            }
            baselines = sorted(k for k in preds if preds[k]["family"] != "gp")
            for m in BOOT_METRICS:
                rows_m = {}
                for b in baselines:
                    diff = gp_rep[m] - reps[b][m]
                    rows_m[b] = {
                        **stats.bootstrap_ci(
                            diff, gp[m]["mean"] - per_model[b][m], cfg.bootstrap.confidence
                        ),
                        "p_two_sided": stats.bootstrap_difference_p(diff),
                    }
                adj = stats.holm([rows_m[b]["p_two_sided"] for b in baselines])
                for b, a in zip(baselines, adj, strict=True):
                    rows_m[b]["p_holm"] = a
                comparisons[m] = rows_m
        results["protocols"][proto] = {
            "n": len(rows),
            "per_model": per_model,
            "gp_aggregate": gp,
            "gp_minus_baseline": comparisons,
        }
    results["predictions"] = {
        k: {kk: v[kk] for kk in ("family", "repetition", "seed", "file", "sha256")}
        for k, v in preds.items()
    }
    results["final_manifest_git_commit"] = manifest["git_commit"]
    atomic_write_json(out_dir / "results.json", results, overwrite=False)
    return results
