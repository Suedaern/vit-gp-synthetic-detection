"""Filesystem layout for raw data and derived dataset artifacts.

Raw data (git-ignored, under ``paths.data_dir``)::

    data/archives/<sha256>.zip         preserved original archive (never modified)
    data/downloads/kaggle/             staging area for Kaggle API downloads
    data/raw/<name>/                   extracted dataset (read-only by convention)
    data/<name>_acquisition.json       acquisition manifest

Derived artifacts (git-ignored, under ``paths.artifacts_dir``)::

    artifacts/data/<name>/<dataset_id>/validation/
    artifacts/data/<name>/<dataset_id>/index/              train index
    artifacts/data/<name>/<dataset_id>/index/restricted/   test index (guarded)
    artifacts/data/<name>/<dataset_id>/audit/
    artifacts/data/<name>/<dataset_id>/integrity_procedure/
    artifacts/data/<name>/<dataset_id>/integrity/
    artifacts/data/<name>/<dataset_id>/folds/
    artifacts/ledger/test_access.jsonl

``dataset_id`` is the first 16 hex characters of the archive SHA-256, so every
derived artifact is bound to one exact copy of the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vitgp.config import ProjectConfig, resolve_paths

ARTIFACT_KINDS = (
    "validation",
    "index",
    "audit",
    "integrity_procedure",
    "integrity",
    "folds",
    "group_folds",  # Protocol C (PHASE 3)
    "protocol_b_mask",  # restricted (PHASE 3)
)


@dataclass(frozen=True)
class DataPaths:
    """Absolute runtime paths for one dataset (never persisted as absolute paths)."""

    project_root: Path
    name: str
    data_dir: Path
    artifacts_dir: Path

    @classmethod
    def from_config(cls, config: ProjectConfig, project_root: str | Path) -> DataPaths:
        resolved = resolve_paths(config, project_root)
        return cls(
            project_root=resolved.project_root,
            name=config.dataset.name,
            data_dir=resolved.data_dir,
            artifacts_dir=resolved.artifacts_dir,
        )

    @property
    def archives_dir(self) -> Path:
        return self.data_dir / "archives"

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads" / "kaggle"

    @property
    def raw_root(self) -> Path:
        return self.data_dir / "raw" / self.name

    @property
    def acquisition_manifest(self) -> Path:
        return self.data_dir / f"{self.name}_acquisition.json"

    @property
    def ledger(self) -> Path:
        return self.artifacts_dir / "ledger" / "test_access.jsonl"

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.artifacts_dir / "data" / self.name / dataset_id

    def artifact_dir(self, dataset_id: str, kind: str) -> Path:
        if kind not in ARTIFACT_KINDS:
            raise ValueError(f"unknown artifact kind {kind!r}")
        return self.dataset_dir(dataset_id) / kind

    def rel(self, path: str | Path) -> str:
        """Project-relative POSIX path (raises ``ValueError`` if outside the project)."""
        return Path(path).resolve().relative_to(self.project_root).as_posix()
