"""Version-controlled search spaces and reproducible candidate generation.

A search file (``configs/search/*.yaml``) declares one family:

    family: mlp
    strategy: grid            # grid | random
    n_candidates: null        # required for random (sampled without replacement from the grid)
    seed_name: search_mlp_v1  # random sampling seed = derive_seed(master, "search", seed_name)
    fixed: {...}              # hyperparameters common to all candidates
    space: {name: [values]}   # explicit value lists (grid axes)

Candidates are ordered deterministically (grid order, or seeded sample order), and
ties in model selection are broken by this order. Equal candidate counts do not imply
equal computational cost; actual costs are measured per fit.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vitgp.errors import ConfigError
from vitgp.utils.hashing import sha256_json
from vitgp.utils.seeding import derive_rng


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    family: Literal["mlp", "rf", "linear_svm", "rbf_svm", "gp"]
    strategy: Literal["grid", "random"]
    n_candidates: int | None = Field(default=None, ge=1)
    seed_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    fixed: dict[str, Any] = Field(default_factory=dict)
    space: dict[str, list[Any]]

    @model_validator(mode="after")
    def _check(self) -> SearchConfig:
        if any(len(values) == 0 for values in self.space.values()):
            raise ValueError("every search axis needs at least one value")
        overlap = set(self.fixed) & set(self.space)
        if overlap:
            raise ValueError(f"parameters both fixed and searched: {sorted(overlap)}")
        if self.strategy == "random" and self.n_candidates is None:
            raise ValueError("random search requires n_candidates")
        return self

    @property
    def grid_size(self) -> int:
        size = 1
        for values in self.space.values():
            size *= len(values)
        return size


def load_search_config(path: str | Path) -> SearchConfig:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return SearchConfig.model_validate(data)
    except FileNotFoundError as exc:
        raise ConfigError(f"search configuration not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid search configuration {path}: {exc}") from exc


def candidates(config: SearchConfig, master_seed: int) -> list[dict[str, Any]]:
    """Deterministic candidate list (fixed parameters merged into each candidate)."""
    names = sorted(config.space)
    grid = [
        dict(zip(names, combo, strict=True))
        for combo in itertools.product(*(config.space[n] for n in names))
    ]
    if config.strategy == "random":
        n = min(config.n_candidates or len(grid), len(grid))
        order = derive_rng(master_seed, "search", config.seed_name).permutation(len(grid))[:n]
        grid = [grid[i] for i in order]
    return [{**config.fixed, **combo} for combo in grid]


def search_hash(config: SearchConfig) -> str:
    return sha256_json(config.model_dump(mode="json"))
