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
def project_dir(tmp_path: Path) -> Path:
    """A minimal project layout (pyproject.toml + configs/default.yaml) in tmp_path."""
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "tmp"\n', encoding="utf-8")
    shutil.copy(DEFAULT_CONFIG, root / "configs" / "default.yaml")
    return root
