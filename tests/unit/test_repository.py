"""Repository hygiene: ignore rules and committed configuration stay safe."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def gitignore() -> set[str]:
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


@pytest.mark.parametrize(
    "pattern",
    [
        "/data/",  # raw datasets
        "/artifacts/",  # generated outputs
        "*.safetensors",  # model weights
        "*.pt",
        "*.npy",  # embedding caches
        "*.joblib",  # trained models
        ".venv/",  # virtual environments
        "kaggle.json",  # credentials
        ".env",
        "*.tmp",  # temporary files
        "!configs/**",  # configs stay versioned
        "!tests/fixtures/**",  # small fixtures stay versioned
    ],
)
def test_gitignore_contains(gitignore: set[str], pattern: str) -> None:
    assert pattern in gitignore


def test_committed_configs_have_no_absolute_paths_or_secrets() -> None:
    for path in (ROOT / "configs").rglob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?m):\s*([A-Za-z]:[\\/]|/(home|Users|mnt)/)", text), path
        assert not re.search(r"(?i)(api[_-]?key|token|password|secret)\s*:", text), path


def test_project_rules_present() -> None:
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "Never start the next phase without explicit approval" in agents
