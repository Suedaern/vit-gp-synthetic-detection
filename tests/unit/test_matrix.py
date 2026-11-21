"""Experiment matrix and budget model (PHASE 6A): configuration files only, no data."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
import yaml

from vitgp.errors import ConfigError
from vitgp.evaluation.matrix import (
    build_matrix,
    fit_seconds,
    load_estimates,
    load_scenario,
    matrix_csv,
)
from vitgp.evaluation.splits import inner_seed
from vitgp.evaluation.worker import model_seed

REPO = Path(__file__).resolve().parents[2]
MASTER = 20261121


@pytest.fixture(scope="module")
def scenario_c():
    return build_matrix(
        REPO / "configs/scenarios/scenario_c_v1.yaml", project_root=REPO, master_seed=MASTER
    )


def test_scenario_c_exact_fit_counts(scenario_c) -> None:
    fits = scenario_c["summary"]["all"]["fits_by_family"]

    def f(inner, refit, grid, total, units, reuse=0):
        return {
            "inner": inner,
            "refit": refit,
            "grid": grid,
            "total": total,
            "units": units,
            "reuse_units": reuse,
        }

    assert fits["linear_svm"] == f(150, 10, 0, 160, 10)
    assert fits["mlp"] == f(540, 30, 0, 570, 30)
    assert fits["rf"] == f(120, 30, 0, 150, 30)
    # GP: nested 2 x 5 x (4 x 3 + 1) = 130, sweep 4 x 5 x 5 = 100, seed study C 4 x 5 = 20;
    # seed study A: 20 units, 0 expected fits (verified reuse), up to 20 fits if refused
    assert fits["gp"] == f(120, 30, 100, 250, 150, reuse=20)
    assert fits["rbf_svm"]["total"] == 5
    summary = scenario_c["summary"]
    assert summary["required"]["units"] == 220
    assert summary["required"]["fits_total"] == 1130
    assert summary["required"]["fits_total_if_no_reuse"] == 1150
    assert summary["optional"]["fits_total"] == 5
    assert summary["gp_seeds_by_protocol"] == {"A": 5, "C": 5}
    assert summary["gp_seed_requirement_met"] is True
    assert summary["duplicate_determinism_fits"] == 5  # nested-A refits repeated by sweep rep 0


def test_scenario_rows_match_worker_seeds(scenario_c) -> None:
    for row in scenario_c["units"]:
        assert row["model_seed"] == model_seed(
            MASTER, row["family"], row["repetition"], row["outer_fold"]
        )
        if row["inner_seed"] is not None:
            assert row["inner_seed"] == inner_seed(MASTER, row["protocol"], row["outer_fold"], 3)
        assert row["est_expected_s"] < row["est_conservative_s"] < row["est_worst_s"] or (
            row["reuse_source"] and row["est_expected_s"] == 0 < row["est_conservative_s"]
        )
        assert row["stage"] in {"S1", "S2", "S3", "S4", "S5", "S6"}
    ids = [(r["experiment"], r["unit_id"]) for r in scenario_c["units"]]
    assert len(ids) == len(set(ids))


def test_seed_study_rows_depend_on_their_source(scenario_c) -> None:
    rows = [r for r in scenario_c["units"] if r["experiment"] == "seed_study_gp_scenarioC_C_v1"]
    assert len(rows) == 20
    for r in rows:
        assert r["depends_on"] == f"main_gp_scenarioC_C_v1:gp__f{r['outer_fold']}__r0__nall"
    orders = {r["experiment"]: r["order"] for r in scenario_c["units"]}
    assert orders["main_gp_scenarioC_C_v1"] < orders["seed_study_gp_scenarioC_C_v1"]


def test_seed_study_a_reuse_rows_are_conditional(scenario_c) -> None:
    rows = [r for r in scenario_c["units"] if r["experiment"] == "seed_study_gp_scenarioC_A_v1"]
    assert len(rows) == 20
    assert all(r["stage"] == "S3" for r in rows)
    for r in rows:
        k, rep_ = r["outer_fold"], r["repetition"]
        assert r["reuse_source"] == "sweep_gp_scenarioC_A_v1"
        assert (r["n_fits"], r["n_fits_if_not_reused"]) == (0, 1)
        assert r["depends_on"] == (
            f"main_gp_scenarioC_A_v1:gp__f{k}__r0__nall"
            f"; sweep_gp_scenarioC_A_v1:gp__c<selected>__f{k}__r{rep_}__nall"
            f"; sweep_gp_scenarioC_A_v1:gp__c<selected>__f{k}__r0__nall"
        )
    stages = {r["experiment"]: r["stage"] for r in scenario_c["units"]}
    assert stages["sweep_gp_scenarioC_A_v1"] == "S2"


def test_scenario_b_does_not_meet_the_seed_requirement() -> None:
    m = build_matrix(
        REPO / "configs/scenarios/scenario_b_v1.yaml", project_root=REPO, master_seed=MASTER
    )
    assert m["summary"]["gp_seeds_by_protocol"] == {"A": 3, "C": 1}
    assert m["summary"]["gp_seed_requirement_met"] is False


def test_matrix_is_deterministic_and_csv(scenario_c) -> None:
    again = build_matrix(
        REPO / "configs/scenarios/scenario_c_v1.yaml", project_root=REPO, master_seed=MASTER
    )
    assert again["matrix_sha256"] == scenario_c["matrix_sha256"]
    rows = list(csv.DictReader(io.StringIO(matrix_csv(scenario_c))))
    assert len(rows) == len(scenario_c["units"])
    assert rows[0]["inner_seed"] != "" or rows[0]["mode"] != "nested"
    assert {"family", "protocol", "outer_fold", "model_seed", "n_fits", "depends_on"} <= set(
        rows[0]
    )


def test_gp_cost_model() -> None:
    est = load_estimates(REPO / "configs/scenarios/estimates_v1.yaml")
    ref = {"population_size": 1000, "generations": 40, "parsimony_coefficient": 0.001}
    assert fit_seconds("gp", ref, 80000, est) == pytest.approx(851.0)
    half = {**ref, "population_size": 500, "audit_rows": 1000}
    assert fit_seconds("gp", half, 40000, est) == pytest.approx(851.0 / 4 * 1.02)
    with pytest.raises(ConfigError, match="multiplier"):
        fit_seconds("gp", {**ref, "parsimony_coefficient": 0.5}, 80000, est)
    with pytest.raises(ConfigError, match="family"):
        fit_seconds("unknown", {}, 80000, est)
    assert fit_seconds("rf", {}, 80000 * 2 / 3, est) == pytest.approx(400 * (2 / 3) ** 1.1)


# ----------------------------------------------------------- synthetic scenarios
def _write(path: Path, data: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path.as_posix()


def _project(tmp_path: Path, experiments: list[dict], entries: list[dict] | None = None) -> Path:
    (tmp_path / "configs/scenarios").mkdir(parents=True)
    (tmp_path / "configs/scenarios/estimates.yaml").write_text(
        (REPO / "configs/scenarios/estimates_v1.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _write(
        tmp_path / "configs/search/lsvm.yaml",
        {"family": "linear_svm", "strategy": "grid", "seed_name": "s", "space": {"C": [1.0]}},
    )
    for exp in experiments:
        _write(tmp_path / f"configs/experiments/{exp['name']}.yaml", exp)
    entries = entries or [{"path": f"configs/experiments/{e['name']}.yaml"} for e in experiments]
    scenario = {
        "name": "t",
        "description": "t",
        "estimates": "configs/scenarios/estimates.yaml",
        "ledger_entries_at_freeze": 0,
        "experiments": entries,
    }
    return Path(_write(tmp_path / "configs/scenarios/t.yaml", scenario))


def _exp(name: str, **kw) -> dict:
    return {
        "name": name,
        "kind": "main",
        "description": "t",
        "protocol": "A",
        "families": {"linear_svm": {"search": "configs/search/lsvm.yaml"}},
        "outer_folds": [0, 1],
        "inner_folds": 3,
        "repetitions": [0],
        **kw,
    }


def test_single_candidate_nested_is_one_fit(tmp_path) -> None:
    path = _project(tmp_path, [_exp("one")])
    m = build_matrix(path, project_root=tmp_path, master_seed=1)
    assert [r["n_fits"] for r in m["units"]] == [1, 1]
    assert all(r["inner_seed"] is None and r["inner_folds"] == 0 for r in m["units"])
    assert m["summary"]["gp_seed_requirement_met"] is False  # no GP at all
    assert m["summary"]["optional"]["units"] == 0


def test_seed_study_source_must_precede(tmp_path) -> None:
    study = _exp(
        "study",
        repetitions=[1],
        mode="seed_study",
        selection_source="configs/experiments/base.yaml",
    )
    path = _project(tmp_path, [study, _exp("base")])
    with pytest.raises(ConfigError, match="earlier experiment"):
        build_matrix(path, project_root=tmp_path, master_seed=1)


def test_duplicate_experiment_rejected(tmp_path) -> None:
    entry = {"path": "configs/experiments/one.yaml"}
    path = _project(tmp_path, [_exp("one")], entries=[entry, entry])
    with pytest.raises(ConfigError, match="twice"):
        build_matrix(path, project_root=tmp_path, master_seed=1)


def test_invalid_scenario_files(tmp_path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_scenario(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nunexpected: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid Scenario"):
        load_scenario(bad)


def test_reuse_source_must_be_an_earlier_grid_experiment(tmp_path) -> None:
    base = _exp("base")
    study = _exp(
        "study",
        repetitions=[1],
        mode="seed_study",
        selection_source="configs/experiments/base.yaml",
        reuse_source="configs/experiments/base.yaml",  # nested, not grid_evaluation
    )
    path = _project(tmp_path, [base, study])
    with pytest.raises(ConfigError, match="grid_evaluation"):
        build_matrix(path, project_root=tmp_path, master_seed=1)


def _staged(tmp_path, stages) -> Path:
    path = _project(
        tmp_path,
        [
            _exp("base"),
            _exp(
                "study",
                repetitions=[1],
                mode="seed_study",
                selection_source="configs/experiments/base.yaml",
            ),
        ],
    )
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["stages"] = stages
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_stages_are_validated(tmp_path) -> None:
    ok = build_matrix(
        _staged(tmp_path / "a", {"S1": ["base"], "S2": ["study"]}),
        project_root=tmp_path / "a",
        master_seed=1,
    )
    assert [r["stage"] for r in ok["units"]] == ["S1", "S1", "S2", "S2"]
    for name, stages, match in (
        ("b", {"S1": ["study"], "S2": ["base"]}, "before its dependency"),
        ("c", {"S1": ["base"]}, "without a stage"),
        ("d", {"S1": ["base", "base"], "S2": ["study"]}, "repeated"),
    ):
        with pytest.raises(ConfigError, match=match):
            build_matrix(
                _staged(tmp_path / name, stages), project_root=tmp_path / name, master_seed=1
            )
