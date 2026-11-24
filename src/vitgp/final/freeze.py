"""Final-evaluation freeze manifest (written once, before any test access).

Records the hashes of the final-evaluation code, configuration, search grids, training-only
selections and every final model, together with seeds, metric/threshold definitions, prediction
format, Protocol B procedure, bootstrap configuration, failure policy, authorised purposes and the
ledger state. ``vitgp final evaluate`` refuses to run unless every hash still matches.
"""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import vitgp
from vitgp.errors import IntegrityError, RunStateError
from vitgp.final.config import FinalConfig
from vitgp.final.train import read_verified
from vitgp.utils.hashing import sha256_file

FREEZE_SCHEMA_VERSION = 1
CODE_FILES = (
    "src/vitgp/final/__init__.py",
    "src/vitgp/final/config.py",
    "src/vitgp/final/train.py",
    "src/vitgp/final/freeze.py",
    "src/vitgp/final/evaluate.py",
    "src/vitgp/final/stats.py",
    "src/vitgp/final/commands.py",
    "src/vitgp/evaluation/metrics.py",
    "src/vitgp/evaluation/models.py",
    "src/vitgp/evaluation/nested.py",
    "src/vitgp/evaluation/splits.py",
    "src/vitgp/evaluation/search.py",
    "src/vitgp/gp/estimator.py",
    "src/vitgp/data/restricted.py",
    "src/vitgp/data/protocol_b.py",
    "src/vitgp/features/cache.py",
)
PURPOSE = "final_evaluation"
DEFINITIONS = {
    "metrics": "vitgp.evaluation.metrics.binary_metrics: ROC-AUC on the continuous score; F1, "
    "accuracy, precision, recall, balanced accuracy and confusion matrix on predicted labels; "
    "positive class = FAKE (label 1)",
    "scores_and_thresholds": "score = predict_proba[:, 1] (MLP, RF, GP: sigmoid of the program "
    "output) or decision_function (LinearSVC); label = estimator.predict (probability argmax, "
    "i.e. threshold 0.5; LinearSVC decision > 0). No threshold is tuned.",
    "gp_seed_policy": "GP: the selected configuration refitted with repetitions 0-4; every seed "
    "is evaluated and reported; aggregate = mean (and SD) over seeds of each metric; no best-seed "
    "selection, no ensemble. Baselines: repetition 0.",
    "predictions": "predictions/<family>__r<rep>.csv with columns image_id,label,score,pred,"
    "protocol_b_excluded; SHA-256 of every file recorded in results.json",
    "protocol_b": "the same locked predictions re-scored after removing the test images flagged by "
    "the pre-computed exact-overlap mask (expected 378); no retraining",
    "bootstrap": "stratified percentile bootstrap over test images (class counts preserved), "
    "identical resample indices for all models within a protocol; paired differences GP(mean over "
    "seeds) - baseline; two-sided bootstrap p-values Holm-adjusted over the three baselines "
    "(exploratory). Test-sample uncertainty only; training-seed variability reported separately.",
    "failure_policy": "training: FAILED_NONFINITE -> one controlled retry with the same seed, "
    "then recorded as a failed seed (never substituted). Evaluation: a non-finite score fails "
    "closed and stops; any error after test access stops with all artifacts preserved; the "
    "evaluation is never re-run silently (an existing predictions directory blocks re-running).",
}


def code_root() -> Path:
    """Root that contains ``src/vitgp`` of the *imported* package (the code that actually runs)."""
    return Path(vitgp.__file__).resolve().parent.parent.parent


def manifest_path(project_root: Path, cfg: FinalConfig) -> Path:
    return project_root / "docs" / "protocol" / f"final_eval_manifest_{cfg.name}.json"


def _hash_all(project_root: Path, relpaths: list[str]) -> dict[str, str]:
    missing = [r for r in relpaths if not (project_root / r).is_file()]
    if missing:
        raise IntegrityError(f"files missing for the final freeze: {missing}")
    return {r: sha256_file(project_root / r) for r in relpaths}


def build_manifest(
    *,
    project_root: Path,
    cfg: FinalConfig,
    config_rel: str,
    out_dir: Path,
    master_seed: int,
    git_commit: str,
    ledger: dict[str, Any],
) -> dict[str, Any]:
    out_rel = out_dir.resolve().relative_to(project_root.resolve()).as_posix()
    selections, models, failures = {}, {}, {}
    for family, fam in cfg.families.items():
        sel = out_dir / "selection" / f"{family}.json"
        if not sel.is_file():
            raise RunStateError(f"final selection for {family} missing; run `vitgp final train`")
        payload = read_verified(sel)
        selections[family] = {
            "file": f"{out_rel}/selection/{family}.json",
            "sha256": sha256_file(sel),
            "selected_params": payload["selected_params"],
            "selected_candidate": payload["selected_candidate"],
        }
        for rep in fam.repetitions:
            meta = out_dir / "models" / f"{family}__r{rep}.json"
            fail = out_dir / "failures" / f"{family}__r{rep}.json"
            key = f"{family}__r{rep}"
            if meta.is_file():
                m = read_verified(meta)
                models[key] = {
                    "meta_file": f"{out_rel}/models/{key}.json",
                    "meta_sha256": sha256_file(meta),
                    "model_file": f"{out_rel}/models/{m['model_file']}",
                    "model_sha256": m["model_sha256"],
                    "seed": m["seed"],
                    "family": family,
                    "repetition": rep,
                }
            elif fail.is_file():
                failures[key] = {
                    "file": f"{out_rel}/failures/{key}.json",
                    "sha256": sha256_file(fail),
                }
            else:
                raise RunStateError(f"final model {key} missing; run `vitgp final train`")
    search_files = sorted({fam.search for fam in cfg.families.values()})
    return {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "name": cfg.name,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "scenario_manifest_sha256": cfg.scenario_manifest_sha256,
        "config_file": config_rel,
        "output_dir": out_rel,
        "files": _hash_all(project_root, [config_rel, *search_files]),
        "code": _hash_all(code_root(), list(CODE_FILES)),
        "selections": selections,
        "models": models,
        "training_failures": failures,
        "seeds": {
            "master_seed": master_seed,
            "selection_split_seed": cfg.selection_seed(master_seed),
            "model_seeds": {k: v["seed"] for k, v in models.items()},
            "bootstrap_seed_A": cfg.bootstrap_seed(master_seed, "A"),
            "bootstrap_seed_B": cfg.bootstrap_seed(master_seed, "B"),
        },
        "bootstrap": cfg.bootstrap.model_dump(),
        "definitions": DEFINITIONS,
        "authorised_purposes": {
            "test_index": PURPOSE,
            "test_embeddings": PURPOSE,
            "protocol_b_mask": PURPOSE,
        },
        "expected": {
            "test_rows": cfg.expected_test_rows,
            "protocol_b_excluded": cfg.expected_protocol_b_excluded,
        },
        "ledger_before": ledger,
        "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in ("numpy", "scipy", "scikit-learn", "gplearn")},
    }


def verify_manifest(project_root: Path, manifest: dict[str, Any]) -> None:
    """Every frozen file, selection and model must still have its frozen hash."""
    checks = dict(manifest["files"])
    checks.update({v["file"]: v["sha256"] for v in manifest["selections"].values()})
    for v in manifest["models"].values():
        checks[v["meta_file"]] = v["meta_sha256"]
        checks[v["model_file"]] = v["model_sha256"]
    checks.update({v["file"]: v["sha256"] for v in manifest["training_failures"].values()})
    changed = [
        rel
        for rel, digest in checks.items()
        if not (project_root / rel).is_file() or sha256_file(project_root / rel) != digest
    ]
    code = code_root()
    changed += [
        rel
        for rel, digest in manifest["code"].items()
        if not (code / rel).is_file() or sha256_file(code / rel) != digest
    ]
    if changed:
        raise IntegrityError(f"final-evaluation files changed since the freeze: {changed}")


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RunStateError(f"final-evaluation manifest missing: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))
