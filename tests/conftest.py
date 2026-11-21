"""Shared test fixtures. Tests use temporary directories and synthetic data only."""

from __future__ import annotations

import copy
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@pytest.fixture(autouse=True)
def _restore_thread_env():
    """CLI commands run in-process set BLAS thread variables; restore them after each test.

    (``monkeypatch.delenv(raising=False)`` on an absent variable records nothing, so
    a value set later would leak; save and restore explicitly instead.)
    """
    import os

    saved = {name: os.environ.get(name) for name in _THREAD_VARS}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture
def valid_config_dict() -> dict[str, Any]:
    """A fresh, valid configuration mapping (parsed from the committed default)."""
    with DEFAULT_CONFIG.open(encoding="utf-8") as handle:
        return copy.deepcopy(yaml.safe_load(handle))


@pytest.fixture
def write_yaml(tmp_path: Path) -> Callable[[Any, str], Path]:
    """Write an object (or raw text) as YAML into tmp_path and return the path."""

    def _write(content: Any, name: str = "config.yaml") -> Path:
        path = tmp_path / name
        text = content if isinstance(content, str) else yaml.safe_dump(content, sort_keys=False)
        path.write_text(text, encoding="utf-8")
        return path

    return _write


@pytest.fixture
def data_project(tmp_path: Path):
    """(project_root, DataPaths, ProjectConfig) for a fixture-sized CIFAKE project."""
    from cifake_fixture import make_project
    from vitgp.config import load_config
    from vitgp.data.layout import DataPaths

    root = make_project(tmp_path)
    config = load_config(root / "configs" / "default.yaml")
    return root, DataPaths.from_config(config, root), config


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    """A minimal project layout (pyproject.toml + configs/default.yaml) in tmp_path."""
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "tmp"\n', encoding="utf-8")
    shutil.copy(DEFAULT_CONFIG, root / "configs" / "default.yaml")
    return root
