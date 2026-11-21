"""PHASE 6A corrections: failure policy, verified sweep reuse, freeze manifest enforcement."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from vitgp.errors import IntegrityError, RunStateError
from vitgp.evaluation import freeze, policy
from vitgp.evaluation.reuse import payload_sha256, try_reuse
from vitgp.evaluation.worker import model_seed


# ------------------------------------------------------------------- policy
def _nf(where="raw_fitness", generation=3, count=1) -> dict:
    return {"error": {"category": "FAILED_NONFINITE", "where": where,
                      "generation": generation, "count": count}}  # fmt: skip


INFRA = {"error": {"category": "FAILED_INFRASTRUCTURE"}}


def test_policy_first_attempt_and_controlled_retry() -> None:
    assert policy.classify([])["status"] == "FIRST_ATTEMPT"
    d = policy.classify([_nf()])
    assert (d["action"], d["status"]) == ("run", "CONTROLLED_RETRY")


def test_policy_reproducible_nonfinite_is_terminal_not_blocking() -> None:
    d = policy.classify([_nf(), _nf()])
    assert (d["action"], d["status"], d["blocking"]) == (
        "terminal",
        "FAILED_NONFINITE_REPRODUCIBLE",
        False,
    )
    assert policy.is_terminal_nonfinite(d)


def test_policy_inconsistent_nonfinite_blocks() -> None:
    d = policy.classify([_nf(generation=3), _nf(generation=5)])
    assert (d["status"], d["blocking"]) == ("FAILED_NONFINITE_INCONSISTENT", True)


def test_policy_infrastructure_retries_then_terminal() -> None:
    assert policy.classify([INFRA])["status"] == "INFRASTRUCTURE_RETRY"
    assert policy.classify([INFRA, INFRA])["action"] == "run"
    d = policy.classify([INFRA] * policy.MAX_INFRASTRUCTURE_ATTEMPTS)
    assert (d["action"], d["status"], d["blocking"]) == (
        "terminal",
        "FAILED_INFRASTRUCTURE_REPEATED",
        True,
    )
    assert not policy.is_terminal_nonfinite(d)
    # an infrastructure failure never counts as a numerical attempt
    assert policy.classify([INFRA, _nf()])["status"] == "CONTROLLED_RETRY"
    assert policy.category({}) == policy.INFRASTRUCTURE


# -------------------------------------------------------------------- reuse
SELECTED = {"population_size": 500, "generations": 30, "parsimony_coefficient": 0.001}
OTHER = {**SELECTED, "parsimony_coefficient": 0.0}
MASTER = 7


def _resolved(name: str, mode: str, **extra) -> dict:
    fam = {"search_hash": "h", "n_jobs": 1, "blas_threads": 1, "candidates": [OTHER, SELECTED]}
    fam.update(extra.pop("family", {}))
    return {
        "experiment_id": f"{name}-x",
        "mode": mode,
        "dataset_id": "d",
        "cache_dir": "c",
        "cache_manifest_sha256": "cm",
        "fold_manifest_sha256": "fm",
        "protocol": "A",
        "master_seed": MASTER,
        "project_config_hash": "p",
        "train_subsample": [None],
        "kind": "main",
        "train_metrics": True,
        "families": {"gp": fam},
        **extra,
    }


def _payload(rep: int, expr: str = "add(X1, X2)", **extra) -> dict:
    return {
        "selected_params": dict(SELECTED),
        "model_seed": model_seed(MASTER, "gp", rep, 2),
        "outer_train_ids_sha256": "train",
        "outer_val_ids_sha256": "val",
        "n_outer_train": 80,
        "n_outer_val": 20,
        "outer": {"metrics": {"roc_auc": 0.9}, "diagnostics": {"expression": expr}},
        **extra,
    }


@pytest.fixture
def setup():
    study = _resolved("study", "seed_study", family={"selected_params_by_fold": {"2": SELECTED}})
    sweep = _resolved("sweep", "grid_evaluation")
    source = {"gp__f2__r0__nall": _payload(0)}
    grid = {"gp__c1__f2__r0__nall": _payload(0), "gp__c1__f2__r3__nall": _payload(3)}
    unit = {"unit_id": "gp__f2__r3__nall", "family": "gp", "candidate": None,
            "outer_fold": 2, "repetition": 3, "train_subsample": None}  # fmt: skip
    return study, sweep, source, grid, unit


def _try(study, sweep, source, grid, unit):
    return try_reuse(
        family="gp",
        unit=unit,
        study=study,
        sweep=sweep,
        load_source=source.get,
        load_sweep=grid.get,
    )


def test_reuse_when_every_field_matches(setup) -> None:
    study, _sweep, _source, grid, unit = setup
    payload, record = _try(*setup)
    assert record["reused"] is True
    assert record["sweep_unit_id"] == "gp__c1__f2__r3__nall"
    assert record["sweep_content_sha256"] == payload_sha256(grid["gp__c1__f2__r3__nall"])
    assert payload["unit_id"] == unit["unit_id"]
    assert payload["candidate"] is None
    assert payload["experiment_id"] == study["experiment_id"]
    assert payload["selected_candidate"] is None
    assert payload["reuse"] == record
    assert "outer_train_ids_sha256" in record["verified_fields"]


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda st, sw, so, g: sw.update(mode="nested"), "not a grid_evaluation"),
        (lambda st, sw, so, g: sw.update(cache_manifest_sha256="other"), "cache_manifest"),
        (lambda st, sw, so, g: sw.update(fold_manifest_sha256="other"), "fold_manifest"),
        (lambda st, sw, so, g: sw.update(train_metrics=False), "train_metrics"),
        (lambda st, sw, so, g: sw.update(families={}), "no family"),
        (lambda st, sw, so, g: sw["families"]["gp"].update(search_hash="z"), "search_hash"),
        (lambda st, sw, so, g: sw["families"]["gp"].update(n_jobs=4), "n_jobs"),
        (lambda st, sw, so, g: so.clear(), "nested source unit missing"),
        (lambda st, sw, so, g: so["gp__f2__r0__nall"].update(selected_params=OTHER), "selection"),
        (lambda st, sw, so, g: sw["families"]["gp"].update(candidates=[OTHER]), "not a sweep"),
        (lambda st, sw, so, g: g.pop("gp__c1__f2__r0__nall"), "determinism"),
        (
            lambda st, sw, so, g: g["gp__c1__f2__r0__nall"]["outer"]["diagnostics"].update(
                expression="mul(X1, X2)"
            ),
            "determinism",
        ),
        (lambda st, sw, so, g: g.pop("gp__c1__f2__r3__nall"), "not completed"),
        (
            lambda st, sw, so, g: g["gp__c1__f2__r3__nall"].update(
                selected_params={**SELECTED, "input_scale": 1.0}
            ),
            "parameters differ",
        ),
        (lambda st, sw, so, g: g["gp__c1__f2__r3__nall"].update(model_seed=1), "seed"),
        (
            lambda st, sw, so, g: g["gp__c1__f2__r3__nall"].update(outer_train_ids_sha256="x"),
            "outer_train_ids",
        ),
        (
            lambda st, sw, so, g: g["gp__c1__f2__r3__nall"].pop("outer_val_ids_sha256"),
            "outer_val_ids",
        ),
    ],
)
def test_reuse_refused_on_any_difference(setup, mutate, reason) -> None:
    study, sweep, source, grid, unit = copy.deepcopy(setup)
    mutate(study, sweep, source, grid)
    payload, record = _try(study, sweep, source, grid, unit)
    assert payload is None
    assert record["reused"] is False
    assert reason in record["reason"]


# ------------------------------------------------------------------- freeze
def _freeze_project(tmp_path: Path) -> tuple[Path, object]:
    from vitgp.evaluation.matrix import load_scenario

    files = {
        "configs/default.yaml": "a: 1\n",
        "docs/protocol.md": "# p\n",
        "docs/deviations.md": "# d\n",
        "requirements/constraints-py312.txt": "x==1\n",
        "pyproject.toml": "[project]\n",
        "configs/scenarios/est.yaml": "e: 1\n",
        "configs/search/s.yaml": yaml.safe_dump(
            {"family": "linear_svm", "strategy": "grid", "seed_name": "s", "space": {"C": [1.0]}}
        ),
        "configs/experiments/e.yaml": yaml.safe_dump(
            {
                "name": "e",
                "kind": "main",
                "description": "t",
                "protocol": "A",
                "families": {"linear_svm": {"search": "configs/search/s.yaml"}},
                "outer_folds": [0],
                "inner_folds": 3,
                "repetitions": [0],
            }
        ),
        "configs/scenarios/t.yaml": yaml.safe_dump(
            {
                "name": "t",
                "description": "t",
                "estimates": "configs/scenarios/est.yaml",
                "ledger_entries_at_freeze": 0,
                "experiments": [{"path": "configs/experiments/e.yaml"}],
            }
        ),
        "docs/protocol/matrix_t.csv": "x\n",
        "docs/protocol/matrix_t.json": "{}\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path, load_scenario(tmp_path / "configs/scenarios/t.yaml")


def test_freeze_manifest_lists_and_enforces_protocol_files(tmp_path) -> None:
    root, scenario = _freeze_project(tmp_path)
    checks = [
        {"check": "artifact_hashes", "detail": {"folds": "f"}},
        {"check": "test_access_ledger_unchanged", "detail": {"entries": 0}},
        {"check": "experiments_resolve_and_not_started", "detail": {"e": "e-1"}},
    ]
    manifest = freeze.build_freeze_manifest(
        project_root=root,
        scenario=scenario,
        scenario_rel="configs/scenarios/t.yaml",
        git_commit="abc",
        checks=checks,
        matrix_sha256="m",
    )
    expected = {
        "configs/experiments/e.yaml",
        "configs/search/s.yaml",
        "docs/protocol.md",
        "configs/scenarios/t.yaml",
        "docs/protocol/matrix_t.json",
    }
    assert expected <= set(manifest["files"])
    assert manifest["git_commit"] == "abc"
    assert "gplearn" in manifest["packages"]
    path = freeze.manifest_path(root, "t")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert freeze.require_frozen(root, Path("configs/experiments/e.yaml"))["scenario"] == "t"
    assert freeze.require_scenario_frozen(root, "t")["git_commit"] == "abc"
    with pytest.raises(RunStateError, match="not covered"):
        freeze.require_frozen(root, root / "configs/experiments/other.yaml")
    with pytest.raises(RunStateError, match="outside the project"):
        freeze.require_frozen(root, tmp_path.parent / "x.yaml")
    with pytest.raises(RunStateError, match="no freeze manifest"):
        freeze.require_scenario_frozen(root, "missing")
    (root / "configs/search/s.yaml").write_text("changed: 1\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="changed since the freeze"):
        freeze.require_frozen(root, Path("configs/experiments/e.yaml"))


def test_freeze_requires_all_protocol_files(tmp_path) -> None:
    root, scenario = _freeze_project(tmp_path)
    (root / "docs/deviations.md").unlink()
    with pytest.raises(IntegrityError, match="missing"):
        freeze.file_hashes(root, freeze.protocol_files(root, scenario, "configs/scenarios/t.yaml"))


# ------------------------------------------------------- controlled retry loop
@pytest.fixture
def attempt(tmp_path, monkeypatch):
    from vitgp.evaluation import commands
    from vitgp.evaluation.experiment import ResultStore

    store = ResultStore(tmp_path, {"experiment_id": "e-1"})
    (store.dir / "failures").mkdir(parents=True)
    calls: list[dict] = []
    outcomes: list = []

    def fake_run_unit(ctx, store_, unit, family_spec, extra=None, flags=None):
        calls.append({"extra": extra, "flags": flags})
        outcome = outcomes.pop(0)
        if outcome == "ok":
            return {"review_flags": list(flags or [])}
        record = {**unit, **(extra or {}), "error": outcome}
        store_.save_failure(unit["unit_id"], record)
        raise commands.UnitFailure("failed", record)

    monkeypatch.setattr(commands, "_run_unit", fake_run_unit)
    unit = {"unit_id": "gp__f0__r0__nall", "family": "gp"}

    def run(*sequence):
        outcomes[:] = list(sequence)
        calls.clear()
        return commands._attempt_unit(None, store, {"families": {"gp": {}}}, unit, "u", {})

    return run, calls, store, unit


def test_reproducible_nonfinite_gets_exactly_one_retry(attempt) -> None:
    run, calls, store, unit = attempt
    status, payload = run(_nf()["error"], _nf()["error"])
    assert (status, payload) == ("FAILED_NONFINITE_REPRODUCIBLE", None)
    assert len(calls) == 2  # original attempt + one controlled retry, never more
    assert calls[1]["extra"]["prior_attempts"][0]["category"] == "FAILED_NONFINITE"
    assert len(store.attempts(unit["unit_id"])) == 2  # both failure records kept
    assert run() == ("FAILED_NONFINITE_REPRODUCIBLE", None)  # terminal: no further attempt
    assert calls == []


def test_nonreproduced_nonfinite_is_kept_and_flagged(attempt) -> None:
    run, calls, _, _ = attempt
    status, payload = run(_nf()["error"], "ok")
    assert status == "COMPLETED_AFTER_NONFINITE"
    assert payload["review_flags"] == ["nonfinite_not_reproduced"]
    assert calls[1]["flags"] == ["nonfinite_not_reproduced"]


def test_infrastructure_failure_is_not_retried_in_the_same_run(attempt) -> None:
    run, calls, _, _ = attempt
    assert run({"category": "FAILED_INFRASTRUCTURE"}) == ("FAILED_INFRASTRUCTURE", None)
    assert len(calls) == 1
