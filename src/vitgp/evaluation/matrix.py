"""Machine-readable main-experiment matrix and budget estimate (PHASE 6A).

A *scenario* (``configs/scenarios/*.yaml``) is an ordered list of experiment files plus an
estimate model (``configs/scenarios/estimates_v1.yaml``). :func:`build_matrix` expands it into
one row per executable unit, using configuration files only: no data, embeddings, folds or
guarded test resources are read. Seeds are derived with the same functions the worker uses, so
the matrix states exactly which seed every unit will use.

Durations are *planning estimates* from stored pilot measurements, never results. Conventions:

* nested unit = ``n_candidates x inner_folds`` inner fits (on ``(K-1)/K`` of the outer
  training rows) + one refit; the refit is costed as the most expensive candidate because the
  selection is unknown in advance (conservative);
* seed-study unit = one refit of the (unknown) selected candidate, costed the same way; with a
  ``reuse_source`` the *expected* cost is a verified reuse (0 fits) while the conservative and
  worst estimates assume reuse is refused and the fit is executed;
* grid-evaluation unit = one fit of its candidate;
* expected/conservative/worst = expected x 1 / x ``conservative_factor`` / x ``worst_factor``.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vitgp.errors import ConfigError
from vitgp.evaluation.experiment import ExperimentConfig, load_experiment_config, unit_id
from vitgp.evaluation.search import candidates, load_search_config, search_hash
from vitgp.evaluation.splits import inner_seed
from vitgp.evaluation.worker import model_seed
from vitgp.utils.hashing import sha256_json

MATRIX_SCHEMA_VERSION = 1
MIN_GP_SEEDS = 5


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScenarioEntry(_Model):
    path: str
    optional: bool = False


class Scenario(_Model):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    description: str
    estimates: str
    ledger_entries_at_freeze: int = Field(ge=0)
    experiments: list[ScenarioEntry] = Field(min_length=1)
    #: ordered execution stages (S1, S2, ...): experiment names, each listed exactly once
    stages: dict[str, list[str]] = Field(default_factory=dict)


class FamilyEstimate(_Model):
    seconds_full: float = Field(gt=0)
    size_exponent: float = Field(default=1.0, gt=0)
    peak_rss_mib: float = Field(gt=0)


class GPEstimate(_Model):
    seconds_reference: float = Field(gt=0)
    reference_population: int = Field(gt=0)
    reference_generations: int = Field(gt=0)
    generation_exponent: float = Field(gt=0)
    size_exponent: float = Field(default=1.0, gt=0)
    audit_overhead: float = Field(ge=0)
    peak_rss_mib: float = Field(gt=0)
    parsimony_multipliers: dict[float, float]


class Estimates(_Model):
    n_outer_train: int = Field(gt=0)
    unit_overhead_s: float = Field(ge=0)
    unit_disk_kib: float = Field(gt=0)
    conservative_factor: float = Field(ge=1)
    worst_factor: float = Field(ge=1)
    families: dict[str, FamilyEstimate]
    gp: GPEstimate


def _load_yaml_model(model: type[_Model], path: Path) -> Any:
    try:
        return model.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise ConfigError(f"file not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid {model.__name__} file {path}: {exc}") from exc


def load_scenario(path: str | Path) -> Scenario:
    return _load_yaml_model(Scenario, Path(path))


def load_estimates(path: str | Path) -> Estimates:
    return _load_yaml_model(Estimates, Path(path))


# ----------------------------------------------------------------- cost model
def fit_seconds(family: str, params: dict[str, Any], n_train: float, est: Estimates) -> float:
    """Expected wall time of one fit (+ evaluation) on ``n_train`` rows."""
    if family == "gp":
        g = est.gp
        c = float(params["parsimony_coefficient"])
        if c not in g.parsimony_multipliers:
            raise ConfigError(f"no measured runtime multiplier for parsimony coefficient {c}")
        seconds = (
            g.seconds_reference
            * (params["population_size"] / g.reference_population)
            * (params["generations"] / g.reference_generations) ** g.generation_exponent
            * g.parsimony_multipliers[c]
            * (n_train / est.n_outer_train) ** g.size_exponent
        )
        if int(params.get("audit_rows", 0)) > 0:
            seconds *= 1.0 + g.audit_overhead
        return seconds
    try:
        f = est.families[family]
    except KeyError as exc:
        raise ConfigError(f"no runtime estimate for family {family!r}") from exc
    return f.seconds_full * (n_train / est.n_outer_train) ** f.size_exponent


def peak_rss_mib(family: str, est: Estimates) -> float:
    return est.gp.peak_rss_mib if family == "gp" else est.families[family].peak_rss_mib


# ------------------------------------------------------------------ expansion
def _experiment_rows(
    order: int,
    entry: ScenarioEntry,
    config: ExperimentConfig,
    *,
    stage: str,
    project_root: Path,
    master_seed: int,
    est: Estimates,
    source_names: dict[str, str],
    reuse_names: dict[str, str],
) -> list[dict[str, Any]]:
    rows = []
    n_full = est.n_outer_train
    k_inner = config.inner_folds
    n_inner = n_full * (k_inner - 1) / k_inner
    for family in sorted(config.families):
        spec = config.families[family]
        search = load_search_config(project_root / spec.search)
        cands = candidates(search, master_seed)
        n_cand = len(cands)
        refit_s = max(fit_seconds(family, c, n_full, est) for c in cands)
        if config.mode == "grid_evaluation":
            variants = [(i, cands[i]) for i in range(n_cand)]
        else:
            variants = [(None, None)]
        for cand_index, cand in variants:
            for fold in config.outer_folds:
                for rep in config.repetitions:
                    uid = unit_id(family, fold, rep, None, cand_index)
                    seed_inner = None
                    depends = ""
                    reuse_source = ""
                    if config.mode == "nested" and n_cand > 1:
                        n_inner_fits, n_refit, n_grid = n_cand * k_inner, 1, 0
                        inner_s = sum(fit_seconds(family, c, n_inner, est) for c in cands)
                        seconds = k_inner * inner_s + refit_s
                        seed_inner = inner_seed(master_seed, config.protocol, fold, k_inner)
                        cfg = f"selected from {n_cand} candidates by mean inner ROC-AUC"
                    elif config.mode == "nested":  # single candidate: one fit, no selection
                        n_inner_fits, n_refit, n_grid = 0, 1, 0
                        seconds = refit_s
                        cfg = json.dumps(cands[0], sort_keys=True)
                    elif config.mode == "grid_evaluation":
                        n_inner_fits, n_refit, n_grid = 0, 0, 1
                        seconds = fit_seconds(family, cand, n_full, est)
                        cfg = json.dumps(cand, sort_keys=True)
                    else:  # seed_study
                        n_inner_fits, n_refit, n_grid = 0, 1, 0
                        seconds = refit_s
                        source = source_names[config.name]
                        depends = f"{source}:{unit_id(family, fold, 0, None)}"
                        cfg = f"selected in {source} (outer fold {fold}, repetition 0)"
                        if config.name in reuse_names:
                            reuse_source = reuse_names[config.name]
                            depends += (
                                f"; {reuse_source}:{family}__c<selected>__f{fold}__r{rep}__nall"
                                f"; {reuse_source}:{family}__c<selected>__f{fold}__r0__nall"
                            )
                    seconds += est.unit_overhead_s
                    fits = n_inner_fits + n_refit + n_grid
                    if reuse_source:
                        # Expected: verified reuse (no fit). Conservative/worst: reuse refused,
                        # the seed-study fit is executed.
                        expected, n_expected_fits = 0.0, 0
                    else:
                        expected, n_expected_fits = seconds, fits
                    rows.append(
                        {
                            "order": order,
                            "stage": stage,
                            "experiment": config.name,
                            "optional": entry.optional,
                            "kind": config.kind,
                            "mode": config.mode,
                            "family": family,
                            "protocol": config.protocol,
                            "outer_fold": fold,
                            "inner_folds": k_inner if n_inner_fits else 0,
                            "repetition": rep,
                            "candidate": cand_index,
                            "n_candidates": n_cand,
                            "config": cfg,
                            "search_file": Path(spec.search).as_posix(),
                            "search_hash": search_hash(search)[:16],
                            "unit_id": uid,
                            "model_seed": model_seed(master_seed, family, rep, fold),
                            "inner_seed": seed_inner,
                            "n_inner_fits": n_inner_fits,
                            "n_refits": n_refit if n_expected_fits else 0,
                            "n_grid_fits": n_grid,
                            "n_fits": n_expected_fits,
                            "n_fits_if_not_reused": fits,
                            "reuse_source": reuse_source,
                            "est_expected_s": round(expected, 1),
                            "est_conservative_s": round(seconds * est.conservative_factor, 1),
                            "est_worst_s": round(seconds * est.worst_factor, 1),
                            "n_jobs": spec.n_jobs,
                            "blas_threads": spec.blas_threads,
                            "est_peak_rss_mib": peak_rss_mib(family, est),
                            "depends_on": depends,
                            "output": f"artifacts/experiments/{config.name}-<id>/units/{uid}.json",
                        }
                    )
    return rows


def _check_stages(scenario: Scenario, names: list[str], deps: dict[str, list[str]]) -> dict:
    """Stage of every experiment; each listed once; dependencies in the same or earlier stage."""
    if not scenario.stages:
        return dict.fromkeys(names, "")
    stage_of: dict[str, str] = {}
    order = list(scenario.stages)
    for stage, members in scenario.stages.items():
        for name in members:
            if name in stage_of or name not in names:
                raise ConfigError(f"stage {stage}: unknown or repeated experiment {name!r}")
            stage_of[name] = stage
    if set(stage_of) != set(names):
        raise ConfigError(f"experiments without a stage: {sorted(set(names) - set(stage_of))}")
    for name, sources in deps.items():
        for source in sources:
            if order.index(stage_of[source]) > order.index(stage_of[name]):
                raise ConfigError(f"{name} runs in a stage before its dependency {source}")
    return stage_of


def build_matrix(
    scenario_path: str | Path, *, project_root: Path, master_seed: int
) -> dict[str, Any]:
    """Expand a scenario into unit rows plus a summary (configuration files only)."""
    scenario = load_scenario(scenario_path)
    est = load_estimates(project_root / scenario.estimates)
    configs = [load_experiment_config(project_root / e.path) for e in scenario.experiments]
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ConfigError("scenario lists an experiment twice")
    by_path = {
        Path(e.path).as_posix(): c for e, c in zip(scenario.experiments, configs, strict=True)
    }

    def earlier(config: ExperimentConfig, ref: str | None, what: str) -> ExperimentConfig:
        source = by_path.get(Path(ref or "").as_posix())
        if source is None or names.index(source.name) > names.index(config.name):
            raise ConfigError(
                f"{config.name}: {what} must be an earlier experiment of the scenario"
            )
        return source

    source_names: dict[str, str] = {}
    reuse_names: dict[str, str] = {}
    deps: dict[str, list[str]] = {}
    for config in configs:
        if config.mode != "seed_study":
            continue
        source_names[config.name] = earlier(
            config, config.selection_source, "selection_source"
        ).name
        deps[config.name] = [source_names[config.name]]
        if config.reuse_source is not None:
            sweep = earlier(config, config.reuse_source, "reuse_source")
            if sweep.mode != "grid_evaluation" or sweep.protocol != config.protocol:
                raise ConfigError(f"{config.name}: reuse_source must be a grid_evaluation "
                                  "experiment with the same protocol")  # fmt: skip
            reuse_names[config.name] = sweep.name
            deps[config.name].append(sweep.name)
    stage_of = _check_stages(scenario, names, deps)
    rows: list[dict[str, Any]] = []
    for order, (entry, config) in enumerate(zip(scenario.experiments, configs, strict=True), 1):
        rows.extend(
            _experiment_rows(
                order,
                entry,
                config,
                stage=stage_of[config.name],
                project_root=project_root,
                master_seed=master_seed,
                est=est,
                source_names=source_names,
                reuse_names=reuse_names,
            )
        )
    return {
        "schema_version": MATRIX_SCHEMA_VERSION,
        "scenario": scenario.name,
        "description": scenario.description,
        "master_seed": master_seed,
        "estimates_file": scenario.estimates,
        "stages": scenario.stages,
        "units": rows,
        "summary": summarise_matrix(rows, configs, est),
        "matrix_sha256": sha256_json(rows),
    }


def _gp_seeds(configs: list[ExperimentConfig]) -> dict[str, int]:
    """Planned GP training seeds of each protocol's *selected* configuration.

    Counted from nested repetitions (the selected configuration itself) and seed-study
    repetitions (refits of it, executed or verified reuse). Sweep repetitions are not counted:
    they become seed replicates only through a verified seed-study reuse. Whether five valid
    fits actually exist is checked on the stored results, not here.
    """
    reps: dict[str, set[int]] = {}
    for c in configs:
        if "gp" in c.families and c.mode in ("nested", "seed_study"):
            reps.setdefault(c.protocol, set()).update(c.repetitions)
    return {p: len(r) for p, r in sorted(reps.items())}


def _duplicates(configs: list[ExperimentConfig]) -> int:
    """Nested refits that a grid-evaluation unit of the same protocol/search/fold/rep repeats.

    The nested refit of repetition r on fold k uses exactly the same data, seed and parameters
    as the grid unit (k, r) of the selected candidate. Used as the determinism reference for
    reuse, never as independent evidence.
    """
    grid = {
        (c.protocol, f, s.search, k, r)
        for c in configs
        if c.mode == "grid_evaluation"
        for f, s in c.families.items()
        for k in c.outer_folds
        for r in c.repetitions
    }
    return sum(
        (c.protocol, f, s.search, k, r) in grid
        for c in configs
        if c.mode == "nested"
        for f, s in c.families.items()
        for k in c.outer_folds
        for r in c.repetitions
    )


def summarise_matrix(
    rows: list[dict[str, Any]], configs: list[ExperimentConfig], est: Estimates
) -> dict[str, Any]:
    def block(selected: list[dict[str, Any]]) -> dict[str, Any]:
        fits: dict[str, dict[str, int]] = {}
        hours: dict[str, float] = {}
        for r in selected:
            f = fits.setdefault(
                r["family"],
                {"inner": 0, "refit": 0, "grid": 0, "total": 0, "units": 0, "reuse_units": 0},
            )
            f["inner"] += r["n_inner_fits"]
            f["refit"] += r["n_refits"]
            f["grid"] += r["n_grid_fits"]
            f["total"] += r["n_fits"]
            f["units"] += 1
            f["reuse_units"] += bool(r["reuse_source"])
            hours[r["family"]] = hours.get(r["family"], 0.0) + r["est_expected_s"] / 3600
        return {
            "units": len(selected),
            "reuse_units": sum(bool(r["reuse_source"]) for r in selected),
            "fits_by_family": dict(sorted(fits.items())),
            "fits_total": sum(r["n_fits"] for r in selected),
            "fits_total_if_no_reuse": sum(r["n_fits_if_not_reused"] for r in selected),
            "expected_h_by_family": {k: round(v, 2) for k, v in sorted(hours.items())},
            "expected_h": round(sum(r["est_expected_s"] for r in selected) / 3600, 2),
            "conservative_h": round(sum(r["est_conservative_s"] for r in selected) / 3600, 2),
            "worst_h": round(sum(r["est_worst_s"] for r in selected) / 3600, 2),
            "peak_rss_mib": max((r["est_peak_rss_mib"] for r in selected), default=0),
            "disk_mib": round(len(selected) * est.unit_disk_kib / 1024, 1),
            "longest_unit_worst_h": round(
                max((r["est_worst_s"] for r in selected), default=0) / 3600, 2
            ),
        }

    by_experiment: dict[str, dict[str, Any]] = {}
    for r in rows:
        e = by_experiment.setdefault(
            r["experiment"], {"order": r["order"], "stage": r["stage"], "optional": r["optional"],
                              "mode": r["mode"], "protocol": r["protocol"], "units": 0, "fits": 0,
                              "fits_if_no_reuse": 0, "expected_h": 0.0, "worst_h": 0.0}
        )  # fmt: skip
        e["units"] += 1
        e["fits"] += r["n_fits"]
        e["fits_if_no_reuse"] += r["n_fits_if_not_reused"]
        e["expected_h"] += r["est_expected_s"] / 3600
        e["worst_h"] += r["est_worst_s"] / 3600
    for e in by_experiment.values():
        e["expected_h"] = round(e["expected_h"], 2)
        e["worst_h"] = round(e["worst_h"], 2)
    gp_seeds = _gp_seeds(configs)
    return {
        "required": block([r for r in rows if not r["optional"]]),
        "optional": block([r for r in rows if r["optional"]]),
        "all": block(rows),
        "by_experiment": by_experiment,
        "gp_seeds_by_protocol": gp_seeds,
        "gp_seed_requirement_met": bool(gp_seeds) and min(gp_seeds.values()) >= MIN_GP_SEEDS,
        "duplicate_determinism_fits": _duplicates(configs),
    }


def matrix_csv(matrix: dict[str, Any]) -> str:
    buffer = io.StringIO()
    rows = matrix["units"]
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "" if v is None else v for k, v in row.items()})
    return buffer.getvalue()
