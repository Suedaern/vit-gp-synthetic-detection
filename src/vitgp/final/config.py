"""Final-evaluation configuration (``configs/final/*.yaml``), validated strictly."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vitgp.errors import ConfigError
from vitgp.utils.seeding import derive_seed

FAMILIES = ("linear_svm", "mlp", "rf", "gp")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Selection(_Model):
    inner_folds: int = Field(ge=2, le=10)
    seed_name: str


class FinalFamily(_Model):
    search: str
    n_jobs: int = Field(default=1, ge=1, le=8)
    blas_threads: int = Field(default=1, ge=1, le=8)
    repetitions: list[int] = Field(min_length=1)


class Bootstrap(_Model):
    n_resamples: int = Field(ge=100)
    confidence: float = Field(gt=0, lt=1)
    seed_name: str


class FinalConfig(_Model):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    scenario_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cache_id: str
    selection: Selection
    model_seed_name: str
    families: dict[str, FinalFamily]
    bootstrap: Bootstrap
    expected_test_rows: int = Field(gt=0)
    expected_protocol_b_excluded: int = Field(ge=0)
    ledger_entries_before: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> FinalConfig:
        unknown = set(self.families) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unapproved families: {sorted(unknown)}")
        for name, fam in self.families.items():
            if len(set(fam.repetitions)) != len(fam.repetitions) or min(fam.repetitions) < 0:
                raise ValueError(f"{name}: repetitions must be distinct and >= 0")
        return self

    # ------------------------------------------------------------- seeds
    def selection_seed(self, master_seed: int) -> int:
        return derive_seed(master_seed, self.selection.seed_name, self.selection.inner_folds)

    def model_seed(self, master_seed: int, family: str, repetition: int) -> int:
        return derive_seed(master_seed, self.model_seed_name, family, "rep", repetition)

    def bootstrap_seed(self, master_seed: int, protocol: str) -> int:
        if protocol == "A":
            return derive_seed(master_seed, self.bootstrap.seed_name)
        return derive_seed(master_seed, self.bootstrap.seed_name, protocol)


def load_final_config(path: str | Path) -> FinalConfig:
    path = Path(path)
    try:
        return FinalConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise ConfigError(f"final configuration not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid final configuration {path}: {exc}") from exc
