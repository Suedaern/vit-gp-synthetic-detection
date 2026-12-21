"""Verified, read-only inputs of the publication figures.

Every input is checked against the hash chain that already exists (unit content hashes, final
manifest, ``results.json``, artifact manifests) and recorded with its SHA-256 for the provenance
manifest. Paths inside restricted artifacts (test index, test embeddings, Protocol B mask) are
refused. Stored predictions are the published output of the single final evaluation, not a guarded
resource; image ids are dropped on loading.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from vitgp.errors import IntegrityError
from vitgp.evaluation.freeze import verify_frozen_files
from vitgp.final.freeze import verify_manifest
from vitgp.final.report import EXPERIMENTS, _load, structure_tables, sweep_table
from vitgp.final.train import read_verified
from vitgp.utils.seeding import derive_rng

SCENARIO_MANIFEST = "docs/protocol/freeze_manifest_scenario_c_v1.json"
FINAL_MANIFEST = "docs/protocol/final_eval_manifest_final_eval_v1.json"
LEDGER = "artifacts/ledger/test_access.jsonl"
FINAL_DIR = "artifacts/final/final_eval_v1"
RUNS = {
    "extract_train": "data-features-extract-train",
    "extract_test": "data-features-extract-test",
    "final_train": "data-final-train-final_eval_v1",
    "final_evaluate": "data-final-evaluate-final_eval_v1",
}
N_EXAMPLES = 8
GUARDED = ("restricted", "protocol_b_mask", "raw/cifake/test", "data/test")


def refuse_guarded(rel: str) -> str:
    """Return ``rel`` unless it points into a guarded (test-derived) resource."""
    if any(part in rel for part in GUARDED):
        raise IntegrityError(f"publication figures must not read guarded resources: {rel}")
    return rel


@dataclass
class Sources:
    """Validated inputs; ``files`` maps a source group to ``{relative path: sha256}``."""

    root: Path
    R: dict[str, dict[str, Any]] = field(default_factory=dict)
    final: dict[str, Any] = field(default_factory=dict)
    preds: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    duplicates: dict[str, Any] = field(default_factory=dict)
    examples: list[dict[str, Any]] = field(default_factory=list)
    runs: dict[str, dict[str, float]] = field(default_factory=dict)
    files: dict[str, dict[str, str]] = field(default_factory=dict)

    def read(self, group: str, rel: str) -> bytes:
        data = (self.root / refuse_guarded(rel)).read_bytes()
        self.files.setdefault(group, {})[rel] = hashlib.sha256(data).hexdigest()
        return data

    def read_json(self, group: str, rel: str) -> Any:
        return json.loads(self.read(group, rel).decode("utf-8"))


def _artifact_file(src: Sources, group: str, directory: str, name: str) -> bytes:
    """One file of a data artifact, verified against that artifact's manifest entry only."""
    manifest = src.read_json(group, f"{directory}/manifest.json")
    data = src.read(group, f"{directory}/{name}")
    expected = {f["relpath"]: f["sha256"] for f in manifest["files"]}
    if hashlib.sha256(data).hexdigest() != expected.get(name):
        raise IntegrityError(f"{directory}/{name} does not match its artifact manifest")
    return data


def _one(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise IntegrityError(f"expected exactly one {what}, found {len(paths)}")
    return paths[0]


def _load_experiments(src: Sources) -> None:
    frozen = json.loads((src.root / SCENARIO_MANIFEST).read_text(encoding="utf-8"))
    exp_root = src.root / "artifacts" / "experiments"
    for key, prefix in EXPERIMENTS.items():
        src.R[key] = _load(exp_root, prefix)  # verifies every unit's content hash
        directory = _one([p for p in exp_root.iterdir() if p.name.startswith(prefix + "-")], prefix)
        frozen_id = frozen["experiment_ids"].get(prefix, "")
        if not (frozen_id == directory.name or frozen_id.startswith("seed_study")):
            raise IntegrityError(f"{directory.name} is not the frozen experiment {frozen_id}")
        for path in sorted(directory.glob("units/*.json")):
            src.read(f"exp:{prefix}", path.relative_to(src.root).as_posix())


def _load_final(src: Sources) -> None:
    manifest = json.loads((src.root / FINAL_MANIFEST).read_text(encoding="utf-8"))
    src.final = src.read_json("final:results", f"{FINAL_DIR}/results.json")
    for key in manifest["models"]:
        rel = f"{FINAL_DIR}/models/{key}.json"
        src.read("final:models", rel)
        src.models[key] = read_verified(src.root / rel)
        info = src.final["predictions"][key]
        rel = f"{FINAL_DIR}/predictions/{info['file']}"
        text = src.read("final:predictions", rel)
        if src.files["final:predictions"][rel] != info["sha256"]:
            raise IntegrityError(f"{rel} differs from the hash in results.json")
        rows = list(csv.DictReader(io.StringIO(text.decode("utf-8"))))
        pred = {
            "label": np.array([int(r["label"]) for r in rows]),
            "score": np.array([float(r["score"]) for r in rows]),
            "pred": np.array([int(r["pred"]) for r in rows]),
            "excluded": np.array([int(r["protocol_b_excluded"]) for r in rows]),
        }
        stored = src.final["protocols"]["A"]["per_model"][key]["roc_auc"]
        if not np.isfinite(pred["score"]).all() or len(rows) != src.final["data"]["n_test"]:
            raise IntegrityError(f"{rel}: invalid scores or row count")
        if abs(roc_auc_score(pred["label"], pred["score"]) - stored) > 1e-12:
            raise IntegrityError(f"{key}: ROC-AUC of the stored scores differs from results.json")
        src.preds[key] = pred


def _load_data(src: Sources, master_seed: int) -> None:
    base = _one(sorted((src.root / "artifacts/data/cifake").iterdir()), "dataset directory")
    rel = base.relative_to(src.root).as_posix()
    index = list(
        csv.DictReader(
            io.StringIO(
                _artifact_file(src, "data:train_index", f"{rel}/index", "train_index.csv").decode()
            )
        )
    )
    fold_of = {
        r["image_id"]: r["fold"]
        for r in csv.DictReader(
            io.StringIO(_artifact_file(src, "data:folds", f"{rel}/folds", "folds.csv").decode())
        )
    }
    integrity = json.loads(
        _artifact_file(src, "data:integrity", f"{rel}/integrity", "integrity_report.json")
    )
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in index:
        groups[r["pixel_sha256"]].append(r)
    dup = [g for g in groups.values() if len(g) > 1]
    src.duplicates = {
        "n_train": len(index),
        "n_test": integrity["n_test"],
        "groups": len(dup),
        "group_sizes": sorted({len(g) for g in dup}),
        "images": sum(len(g) for g in dup),
        "fake_groups": sum(all(r["class_name"] == "FAKE" for r in g) for g in dup),
        "groups_spanning_A_folds": sum(len({fold_of[r["image_id"]] for r in g}) > 1 for g in dup),
        "test_overlap": integrity["n_test_with_exact_pixel_match"],
    }
    raw = src.root / "data/raw/cifake"
    for cls in ("REAL", "FAKE"):
        pool = sorted((r for r in index if r["class_name"] == cls), key=lambda r: r["image_id"])
        rng = derive_rng(master_seed, "publication_figures", "fig02", cls)
        for i in sorted(rng.choice(len(pool), size=N_EXAMPLES, replace=False).tolist()):
            r = pool[i]
            path = (raw / r["relpath"]).relative_to(src.root).as_posix()
            data = src.read("data:examples", path)
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise IntegrityError(f"{path} differs from the training index")
            with Image.open(io.BytesIO(data)) as image:
                pixels = np.asarray(image.convert("RGB"))
            src.examples.append({"image_id": r["image_id"], "class_name": cls, "pixels": pixels})


def load_sources(root: Path, master_seed: int) -> Sources:
    """Load and verify everything; raises :class:`IntegrityError` on the first inconsistency."""
    src = Sources(root=root)
    for rel, verify in (
        (SCENARIO_MANIFEST, verify_frozen_files),
        (FINAL_MANIFEST, verify_manifest),
    ):
        verify(root, src.read_json("frozen:manifests", rel))
    _load_experiments(src)
    _load_final(src)
    _load_data(src, master_seed)
    for key, suffix in RUNS.items():
        directory = _one(
            [
                p
                for p in (root / "artifacts/runs").iterdir()
                if f"-{suffix}-" in p.name
                and json.loads((p / "manifest.json").read_text("utf-8"))["status"] == "COMPLETED"
            ],
            f"completed run {suffix}",
        )
        rel = (directory / "manifest.json").relative_to(root).as_posix()
        src.runs[key] = src.read_json("runs", rel)["metrics"]
    return src


# --------------------------------------------------------------- consistency
#: Rounded reference values given with the manuscript task: (name, expected, tolerance).
REFERENCE: tuple[tuple[str, float, float], ...] = (
    ("train_images", 100000, 0),
    ("test_images", 20000, 0),
    ("duplicate_pairs", 920, 0),
    ("train_test_overlaps", 378, 0),
    ("protocol_b_retained", 19622, 0),
    ("mandatory_units", 220, 0),
    ("reused_units", 20, 0),
    ("gp_population", 500, 0),
    ("gp_generations", 30, 0),
    ("gp_tournament", 3, 0),
    ("test_auc_mlp", 0.9967, 5e-5),
    ("test_auc_linear_svm", 0.9904, 5e-5),
    ("test_auc_rf", 0.9766, 5e-5),
    ("test_auc_gp_mean", 0.8266, 5e-5),
    ("test_auc_gp_r0", 0.8542, 5e-5),
    ("test_auc_gp_r1", 0.7962, 5e-5),
    ("test_auc_gp_r2", 0.8358, 5e-5),
    ("test_auc_gp_r3", 0.8343, 5e-5),
    ("test_auc_gp_r4", 0.8123, 5e-5),
    ("sweep_auc_0", 0.8240, 5e-5),
    ("sweep_auc_0.0001", 0.8231, 5e-5),
    ("sweep_auc_0.001", 0.8097, 5e-5),
    ("sweep_auc_0.003", 0.7385, 5e-5),
    ("sweep_nodes_0", 133, 0),
    ("sweep_nodes_0.0001", 123, 0),
    ("sweep_nodes_0.001", 80, 0),
    ("sweep_nodes_0.003", 27, 0),
    ("linear_0", 13, 0),
    ("linear_0.0001", 20, 0),
    ("linear_0.001", 24, 0),
    ("linear_0.003", 25, 0),
)


def observed_values(src: Sources) -> dict[str, float]:
    a = src.final["protocols"]["A"]
    params = src.models["gp__r0"]["params"]
    units = [u for group in src.R.values() for u in group.values()]
    out: dict[str, float] = {
        "train_images": src.duplicates["n_train"],
        "test_images": src.final["data"]["n_test"],
        "duplicate_pairs": src.duplicates["groups"],
        "train_test_overlaps": src.duplicates["test_overlap"],
        "protocol_b_retained": src.final["data"]["protocol_b_retained"],
        "mandatory_units": len(units),
        "reused_units": sum(bool((u.get("reuse") or {}).get("reused")) for u in units),
        "gp_population": params["population_size"],
        "gp_generations": params["generations"],
        "gp_tournament": params["tournament_size"],
        "test_auc_gp_mean": a["gp_aggregate"]["roc_auc"]["mean"],
    }
    for key, m in a["per_model"].items():
        out[
            f"test_auc_{key if key.startswith('gp') else key.split('__')[0]}".replace("__", "_")
        ] = m["roc_auc"]
    for r in sweep_table(src.R)[1]:
        out[f"sweep_auc_{r['parsimony']:g}"] = r["roc_auc_fold_mean"]
        out[f"sweep_nodes_{r['parsimony']:g}"] = r["nodes_median"]
    for r in structure_tables(src.R)[1]:
        if r["group"] == "A-sweep":
            out[f"linear_{r['parsimony']:g}"] = r["exactly_linear"]
    return out


def check_reference(src: Sources) -> list[dict[str, Any]]:
    """Compare artifacts with the rounded reference values; fail closed on any discrepancy."""
    observed = observed_values(src)
    rows = [
        {
            "check": name,
            "reference": ref,
            "artifact": observed[name],
            "ok": abs(observed[name] - ref) <= tol * (1 + 1e-9),
        }
        for name, ref, tol in REFERENCE
    ]
    bad = [r["check"] for r in rows if not r["ok"]]
    if bad:
        raise IntegrityError(f"artifacts disagree with the reference values: {bad}")
    return rows
