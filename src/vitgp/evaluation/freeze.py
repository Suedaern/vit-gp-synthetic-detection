"""Frozen protocol manifest (PHASE 6A freeze) and its enforcement for main experiments.

``docs/protocol/freeze_manifest_<scenario>.json`` records the SHA-256 of every file that
defines the scientific protocol (scenario, estimate model, project configuration, experiment
and search files, protocol documents, generated matrices, dependency constraints), the
verified data-artifact manifests, the test-access ledger state, the resolved experiment ids,
package versions and the Git commit at freeze time. It is written once (never overwritten).

Before any ``main`` experiment runs, :func:`require_frozen` checks that the experiment file is
listed in a freeze manifest and that **every** protocol file of that manifest still has its
frozen hash. Any change refuses to run: it requires a documented deviation and approval (and a
new scenario version with its own freeze).
"""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from vitgp.errors import IntegrityError, RunStateError
from vitgp.evaluation.experiment import load_experiment_config
from vitgp.utils.hashing import sha256_file

FREEZE_SCHEMA_VERSION = 1
FREEZE_DIR = Path("docs/protocol")
STATIC_FILES = (
    "configs/default.yaml",
    "docs/protocol.md",
    "docs/deviations.md",
    "requirements/constraints-py312.txt",
    "pyproject.toml",
)
PACKAGES = ("numpy", "scipy", "scikit-learn", "gplearn", "joblib", "threadpoolctl")


def manifest_path(project_root: Path, scenario_name: str) -> Path:
    return project_root / FREEZE_DIR / f"freeze_manifest_{scenario_name}.json"


def protocol_files(project_root: Path, scenario: Any, scenario_rel: str) -> list[str]:
    """Project-relative POSIX paths of every file that defines the frozen protocol."""
    files = {scenario_rel, scenario.estimates, *STATIC_FILES}
    for entry in scenario.experiments:
        files.add(entry.path)
        config = load_experiment_config(project_root / entry.path)
        files.update(spec.search for spec in config.families.values())
    files.add((FREEZE_DIR / f"matrix_{scenario.name}.csv").as_posix())
    files.add((FREEZE_DIR / f"matrix_{scenario.name}.json").as_posix())
    return sorted(Path(f).as_posix() for f in files)


def file_hashes(project_root: Path, relpaths: list[str]) -> dict[str, str]:
    missing = [r for r in relpaths if not (project_root / r).is_file()]
    if missing:
        raise IntegrityError(f"protocol files missing: {missing}")
    return {r: sha256_file(project_root / r) for r in relpaths}


def build_freeze_manifest(
    *,
    project_root: Path,
    scenario: Any,
    scenario_rel: str,
    git_commit: str,
    checks: list[dict[str, Any]],
    matrix_sha256: str,
) -> dict[str, Any]:
    details = {c["check"]: c["detail"] for c in checks}
    return {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "scenario": scenario.name,
        "scenario_file": scenario_rel,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "experiments": [Path(e.path).as_posix() for e in scenario.experiments],
        "files": file_hashes(project_root, protocol_files(project_root, scenario, scenario_rel)),
        "data_artifacts": details["artifact_hashes"],
        "test_access_ledger": details["test_access_ledger_unchanged"],
        "experiment_ids": details["experiments_resolve_and_not_started"],
        "matrix_sha256": matrix_sha256,
        "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in PACKAGES},
    }


def load_freeze_manifests(project_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    folder = project_root / FREEZE_DIR
    return [
        (p, json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(folder.glob("freeze_manifest_*.json"))
    ]


def verify_frozen_files(project_root: Path, manifest: dict[str, Any]) -> None:
    changed = [
        rel
        for rel, digest in manifest["files"].items()
        if not (project_root / rel).is_file() or sha256_file(project_root / rel) != digest
    ]
    if changed:
        raise IntegrityError(
            f"protocol files changed since the freeze of {manifest['scenario']}: {changed}; "
            "a documented deviation, approval and a new frozen scenario version are required"
        )


def require_frozen(project_root: Path, experiment_path: Path) -> dict[str, Any]:
    """Return the freeze manifest covering a main experiment, after verifying all its hashes."""
    path = experiment_path if experiment_path.is_absolute() else project_root / experiment_path
    try:
        rel = path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as exc:
        raise RunStateError(f"main experiment outside the project: {path}") from exc
    for _, manifest in load_freeze_manifests(project_root):
        if rel in manifest["experiments"]:
            verify_frozen_files(project_root, manifest)
            return manifest
    raise RunStateError(f"main experiment {rel} is not covered by a frozen protocol manifest")


def require_scenario_frozen(project_root: Path, scenario_name: str) -> dict[str, Any]:
    path = manifest_path(project_root, scenario_name)
    if not path.is_file():
        raise RunStateError(f"scenario {scenario_name} has no freeze manifest ({path.name})")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    verify_frozen_files(project_root, manifest)
    return manifest
