"""Experiment configuration, identity, unit planning and the resumable result store.

An experiment file (``configs/experiments/*.yaml``) is resolved into ``experiment.json``
(written once) inside ``artifacts/experiments/<name>-<hash10>/``. The hash covers the
resolved experiment (candidates, folds, seeds, subsample sizes, resource settings), the
project configuration hash, the embedding cache manifest and the fold manifest; any change
yields a new experiment directory, never an overwrite.

Units = family x outer fold x repetition x training-subsample size. A completed unit is
``units/<unit_id>.json`` with a ``content_sha256`` of its payload; failures are recorded in
``failures/`` and retried on the next run; completed units are never recomputed or
overwritten, and a corrupted unit file stops the run (manual review required).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vitgp.errors import ConfigError, IntegrityError
from vitgp.evaluation.search import candidates, load_search_config, search_hash
from vitgp.utils.fileio import atomic_write_json, ensure_dir
from vitgp.utils.hashing import canonical_json, sha256_bytes, sha256_json

EXPERIMENT_SCHEMA_VERSION = 1


class FamilySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    search: str
    n_jobs: int = Field(default=1, ge=1, le=8)
    blas_threads: int = Field(default=1, ge=1, le=8)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    kind: Literal["pilot", "main"]
    description: str
    protocol: Literal["A", "C"]
    families: dict[Literal["mlp", "rf", "linear_svm", "rbf_svm", "gp"], FamilySpec]
    outer_folds: list[int] = Field(min_length=1)
    inner_folds: int = Field(ge=2, le=10)
    repetitions: list[int] = Field(min_length=1)
    train_subsample: list[int | None] = Field(default_factory=lambda: [None])
    #: nested (default): selection on inner folds + one outer evaluation.
    #: grid_evaluation: every candidate evaluated separately on each outer fold. Descriptive
    #: only (e.g. the RQ2 parsimony sweep); these outer scores are NEVER used for selection.
    #: seed_study: refit each outer fold's selected configuration (from ``selection_source``,
    #: repetition 0) with new seeds; isolates training randomness from selection variability.
    mode: Literal["nested", "grid_evaluation", "seed_study"] = "nested"
    selection_source: str | None = None
    #: seed_study only: a grid_evaluation experiment whose unit (fold k, repetition r, selected
    #: candidate) may be reused instead of refitting, but only if every identity field matches
    #: (``vitgp.evaluation.reuse``); otherwise the seed-study fit is executed.
    reuse_source: str | None = None
    #: also compute metrics on the training partition (diagnostic; never used for selection)
    train_metrics: bool = False

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        if any(k < 0 or k > 4 for k in self.outer_folds) or len(set(self.outer_folds)) != len(
            self.outer_folds
        ):
            raise ValueError("outer_folds must be distinct values in 0..4")
        if any(n is not None and n < 100 for n in self.train_subsample):
            raise ValueError("train_subsample sizes must be >= 100 or null")
        if self.kind == "main" and any(n is not None for n in self.train_subsample):
            raise ValueError("main experiments must use full outer training partitions")
        if (self.mode == "seed_study") != (self.selection_source is not None):
            raise ValueError("seed_study requires selection_source (and only seed_study uses it)")
        if self.reuse_source is not None and self.mode != "seed_study":
            raise ValueError("reuse_source is only allowed for seed_study experiments")
        if self.mode == "seed_study" and 0 in self.repetitions:
            raise ValueError(
                "seed_study repetitions must exclude 0 (repetition 0 is the nested run)"
            )
        return self


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    try:
        return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise ConfigError(f"experiment configuration not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid experiment configuration {path}: {exc}") from exc


def unit_id(
    family: str, fold: int, rep: int, subsample: int | None, candidate: int | None = None
) -> str:
    cand = "" if candidate is None else f"__c{candidate}"
    return f"{family}{cand}__f{fold}__r{rep}__n{'all' if subsample is None else subsample}"


def resolve(
    config: ExperimentConfig,
    *,
    project_root: Path,
    master_seed: int,
    config_hash: str,
    dataset_id: str,
    dataset_dir: Path,
    cache_dir: Path,
    cache_manifest_sha256: str,
    fold_manifest_sha256: str,
    selected_params: dict[str, dict[str, Any]] | None = None,
    selection_source_id: str | None = None,
    reuse_source_id: str | None = None,
) -> dict[str, Any]:
    families = {}
    for family, spec in config.families.items():
        search_path = project_root / spec.search
        search = load_search_config(search_path)
        if search.family != family:
            raise ConfigError(
                f"{spec.search} declares family {search.family!r}, expected {family!r}"
            )
        families[family] = {
            "search_file": Path(spec.search).as_posix(),
            "search_hash": search_hash(search),
            "candidates": candidates(search, master_seed),
            "n_jobs": spec.n_jobs,
            "blas_threads": spec.blas_threads,
        }
        if config.mode == "seed_study":
            if not selected_params or family not in selected_params:
                raise ConfigError(f"seed_study: no selected parameters for {family!r}")
            families[family]["selected_params_by_fold"] = selected_params[family]
    body = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "name": config.name,
        "kind": config.kind,
        "description": config.description,
        "protocol": config.protocol,
        "dataset_id": dataset_id,
        "dataset_dir": dataset_dir.resolve().relative_to(project_root.resolve()).as_posix(),
        "cache_dir": cache_dir.resolve().relative_to(project_root.resolve()).as_posix(),
        "cache_manifest_sha256": cache_manifest_sha256,
        "fold_manifest_sha256": fold_manifest_sha256,
        "master_seed": master_seed,
        "project_config_hash": config_hash,
        "outer_folds": list(config.outer_folds),
        "inner_folds": config.inner_folds,
        "repetitions": list(config.repetitions),
        "train_subsample": list(config.train_subsample),
        "mode": config.mode,
        "selection_source_id": selection_source_id,
        "train_metrics": config.train_metrics,
        "families": families,
    }
    if reuse_source_id is not None:  # key added only when used: existing identities unchanged
        body["reuse_source_id"] = reuse_source_id
    identity = sha256_json(body)
    return {**body, "experiment_id": f"{config.name}-{identity[:10]}", "identity_sha256": identity}


def plan_units(resolved: dict[str, Any]) -> list[dict[str, Any]]:
    grid = resolved.get("mode", "nested") == "grid_evaluation"
    units = []
    for family in sorted(resolved["families"]):
        n_cand = len(resolved["families"][family]["candidates"])
        for cand in range(n_cand) if grid else [None]:
            for fold in resolved["outer_folds"]:
                for rep in resolved["repetitions"]:
                    for sub in resolved["train_subsample"]:
                        units.append(
                            {
                                "unit_id": unit_id(family, fold, rep, sub, cand),
                                "family": family,
                                "candidate": cand,
                                "outer_fold": fold,
                                "repetition": rep,
                                "train_subsample": sub,
                            }
                        )
    return units


def fit_count(resolved: dict[str, Any]) -> dict[str, int]:
    """Number of model fits per family for the whole experiment."""
    k = resolved["inner_folds"]
    mode = resolved.get("mode", "nested")
    per_unit = {
        f: (
            len(s["candidates"])
            if mode == "grid_evaluation"
            else 1
            if mode == "seed_study" or len(s["candidates"]) <= 1
            else len(s["candidates"]) * k + 1
        )
        for f, s in resolved["families"].items()
    }
    n_units = (
        len(resolved["outer_folds"])
        * len(resolved["repetitions"])
        * len(resolved["train_subsample"])
    )
    return {family: n * n_units for family, n in per_unit.items()}


class ResultStore:
    """``artifacts/experiments/<experiment_id>/`` with immutable unit results."""

    def __init__(self, root: Path, resolved: dict[str, Any]) -> None:
        self.dir = root / resolved["experiment_id"]
        self.resolved = resolved

    def initialise(self, git: dict[str, Any] | None) -> None:
        spec_path = self.dir / "experiment.json"
        if spec_path.exists():
            stored = json.loads(spec_path.read_text(encoding="utf-8"))
            if stored.get("identity_sha256") != self.resolved["identity_sha256"]:
                raise IntegrityError(f"{spec_path} belongs to a different experiment identity")
            return
        ensure_dir(self.dir / "units")
        ensure_dir(self.dir / "failures")
        payload = {
            **self.resolved,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_at_creation": git,
        }
        atomic_write_json(spec_path, payload, overwrite=False)

    def unit_path(self, uid: str) -> Path:
        return self.dir / "units" / f"{uid}.json"

    def load_unit(self, uid: str) -> dict[str, Any] | None:
        path = self.unit_path(uid)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            payload = data["payload"]
            ok = data["content_sha256"] == sha256_bytes(canonical_json(payload).encode("utf-8"))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise IntegrityError(f"unit result {path} is corrupted: {exc}") from exc
        if not ok:
            raise IntegrityError(
                f"unit result {path} fails its content hash; manual review required"
            )
        if (
            payload.get("unit_id") != uid
            or payload.get("experiment_id") != self.resolved["experiment_id"]
        ):
            raise IntegrityError(f"unit result {path} does not belong to this experiment/unit")
        return payload

    def save_unit(self, uid: str, payload: dict[str, Any]) -> Path:
        content = {
            "content_sha256": sha256_bytes(canonical_json(payload).encode("utf-8")),
            "payload": payload,
        }
        return atomic_write_json(self.unit_path(uid), content, overwrite=False)

    def save_failure(self, uid: str, info: dict[str, Any]) -> Path:
        # The attempt number keeps names unique and ordered even when two attempts share a
        # timestamp (coarse clocks); records are never overwritten.
        attempt = len(self.attempts(uid)) + 1
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        return atomic_write_json(
            self.dir / "failures" / f"{uid}__a{attempt:03d}__{stamp}.json",
            {**info, "attempt": attempt},
            overwrite=False,
        )

    def attempts(self, uid: str) -> list[dict[str, Any]]:
        """Stored failed attempts of one unit, oldest first (immutable records)."""
        folder = self.dir / "failures"
        if not folder.exists():
            return []
        return [
            json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{uid}__*.json"))
        ]

    def failures(self) -> list[str]:
        return (
            sorted(p.name for p in (self.dir / "failures").glob("*.json"))
            if self.dir.exists()
            else []
        )
