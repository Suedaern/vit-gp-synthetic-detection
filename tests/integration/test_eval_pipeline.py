"""End-to-end ``vitgp eval`` on synthetic data with tiny embeddings (CPU, no downloads)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cifake_fixture import install_tiny_checkpoint, make_archive, make_project
from vitgp.cli import EXIT_OK, EXIT_REVIEW_REQUIRED, EXIT_VITGP, main
from vitgp.data.acquire import CREDENTIAL_ENV_VARS
from vitgp.data.restricted import read_ledger

pytest.importorskip("torch")
pytest.importorskip("transformers")

SEARCH = {
    "mlp": {
        "family": "mlp",
        "strategy": "grid",
        "seed_name": "t_mlp",
        "fixed": {
            "max_iter": 30,
            "early_stopping": True,
            "validation_fraction": 0.25,
            "n_iter_no_change": 3,
        },
        "space": {"hidden_layer_sizes": [[4], [8]]},
    },
    "rf": {
        "family": "rf",
        "strategy": "random",
        "n_candidates": 2,
        "seed_name": "t_rf",
        "fixed": {"n_estimators": 10},
        "space": {"min_samples_leaf": [1, 2, 3]},
    },
    "linear_svm": {
        "family": "linear_svm",
        "strategy": "grid",
        "seed_name": "t_svm",
        "fixed": {"max_iter": 2000},
        "space": {"C": [0.1, 1.0]},
    },
}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Synthetic project with acquired data, indexes, folds and tiny training embeddings."""
    tmp = tmp_path_factory.mktemp("eval")
    import os

    from vitgp.utils.resources import THREAD_ENV_VARS

    saved = {name: os.environ.pop(name, None) for name in CREDENTIAL_ENV_VARS}
    saved_threads = {name: os.environ.get(name) for name in THREAD_ENV_VARS}
    import vitgp.features.commands as fcommands

    original_dim = fcommands.EMBED_DIM
    fcommands.EMBED_DIM = 32
    try:
        root = make_project(
            tmp, features__device="cpu", features__batch_size=8, features__shard_size=16
        )
        assert (
            main(
                [
                    "--project-root",
                    str(root),
                    "data",
                    "acquire",
                    "--archive",
                    str(make_archive(tmp)),
                ]
            )
            == EXIT_OK
        )
        for step in ("validate", "index", "folds", "group-folds"):
            assert main(["--project-root", str(root), "data", step]) == EXIT_OK
        install_tiny_checkpoint(root)
        assert main(["--project-root", str(root), "features", "extract", "--split", "train"]) == 0
    finally:
        fcommands.EMBED_DIM = original_dim
        for name, value in saved.items():
            if value is not None:
                os.environ[name] = value
        for name, value in saved_threads.items():  # module-scoped: restore explicitly
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    for family, spec in SEARCH.items():
        path = root / "configs" / "search" / f"{family}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    acq = json.loads((root / "data" / "cifake_acquisition.json").read_text(encoding="utf-8"))
    cache_id = next((root / "artifacts" / "features" / acq["dataset_id"]).iterdir()).name
    return root, cache_id, acq["dataset_id"]


def experiment(root: Path, name: str, **overrides) -> Path:
    spec = {
        "name": name,
        "kind": "pilot",
        "description": "test",
        "protocol": "A",
        "families": {f: {"search": f"configs/search/{f}.yaml"} for f in SEARCH},
        "outer_folds": [0, 1],
        "inner_folds": 2,
        "repetitions": [0],
    }
    spec.update(overrides)
    path = root / "configs" / "experiments" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def ev(root: Path, cache_id: str, command: str, exp: Path, *extra: str) -> int:
    return main(
        [
            "--project-root",
            str(root),
            "eval",
            command,
            "--experiment",
            str(exp),
            "--cache-id",
            cache_id,
            *extra,
        ]
    )


def experiment_dir(root: Path, name: str) -> Path:
    return next(
        p for p in (root / "artifacts" / "experiments").iterdir() if p.name.startswith(name)
    )


@pytest.mark.parametrize("protocol", ["A", "C"])
def test_all_families_nested_cv(project, capsys, protocol) -> None:
    root, cache_id, _ = project
    exp = experiment(root, f"t_nested_{protocol}", protocol=protocol)
    assert ev(root, cache_id, "plan", exp) == EXIT_OK
    plan = json.loads(capsys.readouterr().out)
    assert plan["n_units"] == 6
    assert plan["fits"] == {"mlp": 10, "rf": 10, "linear_svm": 10}
    assert ev(root, cache_id, "run", exp) == EXIT_OK
    out = capsys.readouterr().out
    assert "completed 6, failed 0" in out
    assert "[pilot]" in out
    units = sorted((experiment_dir(root, f"t_nested_{protocol}") / "units").glob("*.json"))
    assert len(units) == 6
    payload = json.loads(units[0].read_text(encoding="utf-8"))["payload"]
    assert payload["kind"] == "pilot"
    assert payload["protocol"] == protocol
    assert payload["n_inner_folds"] == 2
    assert len(payload["inner_results"]) == payload["n_candidates"]
    assert payload["sampled_peak_tree_rss_bytes"] > 0
    assert payload["outer"]["model_size_bytes"] > 0
    assert set(payload["outer"]["metrics"]) >= {"roc_auc", "f1", "balanced_accuracy"}
    # resume: nothing recomputed
    assert ev(root, cache_id, "run", exp) == EXIT_OK
    resumed = capsys.readouterr().out
    assert "completed 0, failed 0," in resumed
    assert "already done 6" in resumed
    assert ev(root, cache_id, "status", exp) == EXIT_OK
    status = json.loads(capsys.readouterr().out)
    assert status["label"].startswith("PILOT")
    assert set(status["families"]) == {"mlp", "rf", "linear_svm"}


def test_main_experiment_requires_clean_git(project, capsys) -> None:
    root, cache_id, _ = project
    exp = experiment(root, "t_main", kind="main")
    assert ev(root, cache_id, "run", exp) == EXIT_VITGP  # project is not a clean git tree
    assert "clean Git working tree" in capsys.readouterr().err


def test_worker_failure_is_recorded_not_reported_as_success(project, capsys) -> None:
    root, cache_id, _ = project
    bad = root / "configs" / "search" / "bad_rf.yaml"
    bad.write_text(
        yaml.safe_dump({**SEARCH["rf"], "fixed": {"n_estimators": -5}}), encoding="utf-8"
    )
    exp = experiment(
        root, "t_fail", families={"rf": {"search": "configs/search/bad_rf.yaml"}}, outer_folds=[0]
    )
    assert ev(root, cache_id, "run", exp) == EXIT_VITGP
    assert "failed 1" in capsys.readouterr().out
    folder = experiment_dir(root, "t_fail")
    assert not list((folder / "units").glob("*.json"))
    failure = json.loads(next((folder / "failures").glob("*.json")).read_text(encoding="utf-8"))
    assert failure["returncode"] != 0
    assert "n_estimators" in failure["stderr_tail"]


def test_corrupted_unit_stops_run(project, capsys) -> None:
    root, cache_id, _ = project
    exp = experiment(
        root,
        "t_corrupt",
        families={"linear_svm": {"search": "configs/search/linear_svm.yaml"}},
        outer_folds=[0],
    )
    assert ev(root, cache_id, "run", exp) == EXIT_OK
    unit = next((experiment_dir(root, "t_corrupt") / "units").glob("*.json"))
    data = json.loads(unit.read_text(encoding="utf-8"))
    data["payload"]["outer"]["metrics"]["roc_auc"] = 1.0
    unit.write_text(json.dumps(data), encoding="utf-8")
    assert ev(root, cache_id, "run", exp) == EXIT_VITGP
    assert "content hash" in capsys.readouterr().err


def test_evaluation_never_accesses_test_data(project) -> None:
    root, _, _ = project
    ledger = read_ledger(root / "artifacts" / "ledger" / "test_access.jsonl")
    assert ledger == []  # no test index / embeddings access during the whole module


def test_unknown_cache_rejected(project, capsys) -> None:
    root, _, _ = project
    exp = experiment(root, "t_cache")
    assert ev(root, "0000000000000000", "plan", exp) != EXIT_OK
    assert EXIT_REVIEW_REQUIRED != EXIT_OK  # sanity: distinct exit codes


def test_worker_execute_in_process(project) -> None:
    """Same code path as the subprocess worker, run in-process (coverage of worker.execute)."""
    root, _, _ = project
    from vitgp.evaluation.experiment import plan_units
    from vitgp.evaluation.worker import execute

    exp_dir = experiment_dir(root, "t_nested_C")
    spec = json.loads((exp_dir / "experiment.json").read_text(encoding="utf-8"))
    unit = next(u for u in plan_units(spec) if u["family"] == "linear_svm")
    result = execute(root, spec, unit)
    stored = json.loads((exp_dir / "units" / f"{unit['unit_id']}.json").read_text(encoding="utf-8"))
    assert result["outer"]["metrics"] == stored["payload"]["outer"]["metrics"]  # reproducible
    assert result["selected_params"] == stored["payload"]["selected_params"]
    tampered = {**spec, "fold_manifest_sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="fold manifest"):
        execute(root, tampered, unit)


GP_SEARCH = {
    "family": "gp",
    "strategy": "grid",
    "seed_name": "t_gp",
    "fixed": {"population_size": 20, "generations": 3, "tournament_size": 5},
    "space": {"parsimony_coefficient": [0.0, 0.01]},
}


def _gp_search(root: Path) -> str:
    path = root / "configs" / "search" / "gp.yaml"
    path.write_text(yaml.safe_dump(GP_SEARCH), encoding="utf-8")
    return "configs/search/gp.yaml"


def test_gp_grid_evaluation_pilot(project, capsys) -> None:
    root, cache_id, _ = project
    exp = experiment(
        root,
        "t_gp_grid",
        families={"gp": {"search": _gp_search(root)}},
        outer_folds=[0],
        mode="grid_evaluation",
        train_metrics=True,
    )
    assert ev(root, cache_id, "run", exp) == EXIT_OK
    units = sorted((experiment_dir(root, "t_gp_grid") / "units").glob("*.json"))
    assert [u.stem for u in units] == ["gp__c0__f0__r0__nall", "gp__c1__f0__r0__nall"]
    payload = json.loads(units[1].read_text(encoding="utf-8"))["payload"]
    assert payload["selected_params"]["parsimony_coefficient"] == 0.01
    diag = payload["outer"]["diagnostics"]
    assert diag["generations_completed"] == 3
    assert len(diag["history"]) == 3
    assert diag["node_count"] >= 1
    assert "train_metrics" in payload["outer"]


def test_gp_nested_protocol_c(project, capsys) -> None:
    root, cache_id, _ = project
    exp = experiment(
        root,
        "t_gp_nested_C",
        protocol="C",
        families={"gp": {"search": _gp_search(root)}},
        outer_folds=[0],
    )
    assert ev(root, cache_id, "run", exp) == EXIT_OK
    unit = next((experiment_dir(root, "t_gp_nested_C") / "units").glob("*.json"))
    payload = json.loads(unit.read_text(encoding="utf-8"))["payload"]
    assert payload["n_candidates"] == 2
    assert payload["n_fits"] == 2 * 2 + 1


def test_seed_study_reuses_selected_configuration(project, capsys) -> None:
    root, cache_id, _ = project
    fams = {"rf": {"search": "configs/search/rf.yaml"}}
    base = experiment(root, "t_seed_base", families=fams, outer_folds=[0, 1])
    study = root / "configs" / "experiments" / "t_seed_study.yaml"
    spec = {
        "name": "t_seed_study",
        "kind": "pilot",
        "description": "seed study",
        "protocol": "A",
        "families": fams,
        "outer_folds": [0, 1],
        "inner_folds": 2,
        "repetitions": [1, 2],
        "mode": "seed_study",
        "selection_source": base.relative_to(root).as_posix(),
    }
    study.write_text(yaml.safe_dump(spec), encoding="utf-8")
    assert ev(root, cache_id, "plan", study) != EXIT_OK  # source not run yet
    assert "run it first" in capsys.readouterr().err
    assert ev(root, cache_id, "run", base) == EXIT_OK
    assert ev(root, cache_id, "run", study) == EXIT_OK
    base_units = {
        u.stem: json.loads(u.read_text(encoding="utf-8"))["payload"]
        for u in (experiment_dir(root, "t_seed_base") / "units").glob("*.json")
    }
    study_units = [
        json.loads(u.read_text(encoding="utf-8"))["payload"]
        for u in (experiment_dir(root, "t_seed_study") / "units").glob("*.json")
    ]
    assert len(study_units) == 4  # 2 folds x 2 repetitions
    for payload in study_units:
        source = base_units[f"rf__f{payload['outer_fold']}__r0__nall"]
        assert payload["selected_params"] == source["selected_params"]  # selection preserved
        assert payload["model_seed"] != source["model_seed"]  # independent training seed
        assert payload["n_outer_val"] == source["n_outer_val"]  # same outer partition


def test_worker_nonfinite_failure_is_categorised(project, monkeypatch) -> None:
    root, _, _ = project
    from gplearn import _program as gp_program

    from vitgp.evaluation.worker import EXIT_NONFINITE
    from vitgp.evaluation.worker import main as worker_main

    exp_dir = experiment_dir(root, "t_gp_grid")
    monkeypatch.setattr(gp_program._Program, "raw_fitness", lambda self, X, y, w: float("nan"))
    out = exp_dir / "manual_out" / "result.json"
    out.parent.mkdir(exist_ok=True)
    code = worker_main([str(root), str(exp_dir), "gp__c0__f0__r0__nall", str(out)])
    assert code == EXIT_NONFINITE
    assert not out.exists()  # never a completed result
    failure = json.loads((out.parent / "failure.json").read_text(encoding="utf-8"))
    assert failure["category"] == "FAILED_NONFINITE"
    assert failure["generation"] == 1


# ------------------------------------------------------------- PHASE 6A protocol tools
def _scenario(
    root: Path,
    name: str,
    experiments: list[Path],
    ledger_entries: int,
    stages: dict[str, list[str]] | None = None,
) -> Path:
    est = Path(__file__).resolve().parents[2] / "configs" / "scenarios" / "estimates_v1.yaml"
    (root / "configs" / "scenarios").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "scenarios" / "estimates_v1.yaml").write_text(
        est.read_text(encoding="utf-8"), encoding="utf-8"
    )
    path = root / "configs" / "scenarios" / f"{name}.yaml"
    spec = {
        "name": name,
        "description": "test",
        "estimates": "configs/scenarios/estimates_v1.yaml",
        "ledger_entries_at_freeze": ledger_entries,
        "experiments": [{"path": e.relative_to(root).as_posix()} for e in experiments],
        "stages": stages or {},
    }
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def _gp_scenario_search(root: Path) -> str:
    path = root / "configs" / "search" / "gp_freeze.yaml"
    spec = {
        **GP_SEARCH,
        "seed_name": "t_gp_freeze",
        "space": {"parsimony_coefficient": [0.0, 0.003]},
    }
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return "configs/search/gp_freeze.yaml"


def test_freeze_check_and_matrix(project, capsys) -> None:
    from vitgp.data.commands import _context
    from vitgp.evaluation.commands import freeze_checks

    root, cache_id, _ = project
    fams = {"gp": {"search": _gp_scenario_search(root)}}
    exps = [
        experiment(root, f"t_freeze_{r}", kind="main", families=fams, repetitions=[r])
        for r in range(5)
    ]
    ledger_n = len(read_ledger(root / "artifacts" / "ledger" / "test_access.jsonl"))
    scenario = _scenario(root, "t_freeze", exps, ledger_n)
    argv = ["--project-root", str(root), "eval"]
    args = type("A", (), {"config": None})()
    checks = {c["check"]: c for c in freeze_checks(_context(args, root), scenario, cache_id)}
    assert "matrix files missing" in checks["matrix_current_and_gp_seeds"]["detail"]
    assert main([*argv, "matrix", "--scenario", str(scenario)]) == 0  # -> docs/protocol
    checks = {c["check"]: c for c in freeze_checks(_context(args, root), scenario, cache_id)}
    assert checks["git_clean"]["ok"] is False  # synthetic project is not a clean git tree
    for name in (
        "artifact_hashes",
        "test_access_ledger_unchanged",
        "experiments_resolve_and_not_started",
        "matrix_current_and_gp_seeds",
    ):
        assert checks[name]["ok"], checks[name]
    assert set(checks["artifact_hashes"]["detail"]) == {
        "dataset_id", "archive_sha256", "embeddings_train", "folds", "group_folds", "index"
    }  # fmt: skip

    wrong = _scenario(root, "t_freeze_ledger", exps[:1], ledger_n + 1)
    checks = {c["check"]: c for c in freeze_checks(_context(args, root), wrong, cache_id)}
    assert not checks["test_access_ledger_unchanged"]["ok"]
    assert not checks["matrix_current_and_gp_seeds"]["ok"]  # matrix missing / one GP seed
    assert main([*argv, "freeze-check", "--scenario", str(wrong), "--cache-id", cache_id]) != 0
    assert "freeze check failed" in capsys.readouterr().err

    out = root / "matrix_out"
    assert main([*argv, "matrix", "--scenario", str(scenario), "--output-dir", str(out)]) == 0
    matrix = json.loads((out / "matrix_t_freeze.json").read_text(encoding="utf-8"))
    assert len(matrix["units"]) == 10  # 5 experiments x 2 outer folds
    assert (out / "matrix_t_freeze.csv").read_text(encoding="utf-8").startswith("order,")


def test_grid_unit_reproduces_the_nested_refit(project) -> None:
    """Design premise of Scenario C: sweep unit (fold k, rep r, candidate c) is the same fit as
    the nested refit of candidate c (same data, seed and parameters) -> bitwise identical."""
    root, cache_id, _ = project
    fams = {"gp": {"search": _gp_scenario_search(root)}}
    nested = experiment(root, "t_dup_nested", families=fams, outer_folds=[0])
    grid = experiment(root, "t_dup_grid", families=fams, outer_folds=[0], mode="grid_evaluation")
    assert ev(root, cache_id, "run", nested) == EXIT_OK
    assert ev(root, cache_id, "run", grid) == EXIT_OK
    n = json.loads(
        next((experiment_dir(root, "t_dup_nested") / "units").glob("*.json")).read_text("utf-8")
    )["payload"]
    c = n["selected_candidate"]
    g = json.loads(
        (experiment_dir(root, "t_dup_grid") / "units" / f"gp__c{c}__f0__r0__nall.json").read_text(
            "utf-8"
        )
    )["payload"]
    assert g["model_seed"] == n["model_seed"]
    assert g["outer"]["diagnostics"]["expression"] == n["outer"]["diagnostics"]["expression"]
    assert g["outer"]["metrics"] == n["outer"]["metrics"]


def _write_static_protocol_files(root: Path) -> None:
    from vitgp.evaluation.freeze import STATIC_FILES

    for rel in STATIC_FILES:
        path = root / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"synthetic {rel}\n", encoding="utf-8")


def test_frozen_stages_with_verified_reuse(project, capsys) -> None:
    """Freeze -> stage dry run -> S1 nested -> S2 sweep -> S3 seed study: rep 1 reuses the
    verified sweep unit, rep 2 (absent from the sweep) is executed; frozen files are enforced."""
    import argparse
    import dataclasses

    from vitgp.data.commands import _context
    from vitgp.errors import IntegrityError
    from vitgp.evaluation.commands import cmd_freeze, cmd_stage

    root, cache_id, _ = project
    _write_static_protocol_files(root)
    search = root / "configs" / "search" / "gp_stage.yaml"
    search.write_text(
        yaml.safe_dump({**GP_SEARCH, "seed_name": "t_gp_stage",
                        "fixed": {**GP_SEARCH["fixed"], "audit_rows": 30}}),
        encoding="utf-8",
    )  # fmt: skip
    fams = {"gp": {"search": "configs/search/gp_stage.yaml"}}
    nested = experiment(root, "t_st_nested", kind="main", families=fams, outer_folds=[0])
    grid = experiment(
        root, "t_st_grid", kind="main", families=fams, outer_folds=[0], repetitions=[0, 1],
        mode="grid_evaluation",
    )  # fmt: skip
    study = experiment(
        root, "t_st_study", kind="main", families=fams, outer_folds=[0], repetitions=[1, 2, 3, 4],
        mode="seed_study", selection_source=nested.relative_to(root).as_posix(),
        reuse_source=grid.relative_to(root).as_posix(),
    )  # fmt: skip
    ledger_n = len(read_ledger(root / "artifacts" / "ledger" / "test_access.jsonl"))
    stages = {"S1": ["t_st_nested"], "S2": ["t_st_grid"], "S3": ["t_st_study"]}
    scenario = _scenario(root, "t_st", [nested, grid, study], ledger_n, stages)
    assert main(["--project-root", str(root), "eval", "matrix", "--scenario", str(scenario)]) == 0
    clean = {"available": True, "dirty": False, "commit": "f" * 40, "branch": "main"}
    ctx = dataclasses.replace(_context(argparse.Namespace(config=None), root), git=clean)

    def ns(**kw):
        base = {"config": None, "scenario": scenario, "cache_id": cache_id, "max_units": None,
                "dry_run": False}  # fmt: skip
        return argparse.Namespace(**{**base, **kw})

    with pytest.raises(Exception, match="no freeze manifest"):
        cmd_stage(ctx, ns(stage="S1"))
    assert cmd_freeze(ctx, ns()) == EXIT_OK
    manifest = json.loads(
        (root / "docs" / "protocol" / "freeze_manifest_t_st.json").read_text(encoding="utf-8")
    )
    assert manifest["git_commit"] == "f" * 40
    assert "configs/search/gp_stage.yaml" in manifest["files"]
    with pytest.raises(IntegrityError, match="immutable"):
        cmd_freeze(ctx, ns())
    assert cmd_stage(ctx, ns(stage="S1", dry_run=True)) == EXIT_OK
    assert '"dry_run": true' in capsys.readouterr().out
    for stage in ("S1", "S2", "S3"):
        assert cmd_stage(ctx, ns(stage=stage)) == EXIT_OK
    out = capsys.readouterr().out
    assert "reused verified sweep unit gp__c" in out
    assert "reuse refused (sweep unit" in out
    units = experiment_dir(root, "t_st_study") / "units"
    r1 = json.loads((units / "gp__f0__r1__nall.json").read_text("utf-8"))["payload"]
    r2 = json.loads((units / "gp__f0__r2__nall.json").read_text("utf-8"))["payload"]
    assert r1["reuse"]["reused"] is True
    sweep_dir = experiment_dir(root, "t_st_grid") / "units"
    sweep_unit = sweep_dir / f"{r1['reuse']['sweep_unit_id']}.json"
    sweep_payload = json.loads(sweep_unit.read_text("utf-8"))["payload"]
    assert r1["outer"]["metrics"] == sweep_payload["outer"]["metrics"]
    assert r1["model_seed"] == sweep_payload["model_seed"]
    assert r2["reuse"]["reused"] is False
    assert "not completed" in r2["reuse"]["reason"]
    audit = r2["outer"]["diagnostics"]["audit"]
    assert audit["rows"] == min(30, r2["n_outer_train"])  # all rows if the partition is smaller
    assert audit["n_train"] == r2["n_outer_train"]  # training partition only
    assert r2["review_flags"] == audit["review_flags"]
    assert r2["outer_train_ids_sha256"] == r1["outer_train_ids_sha256"]
    # any change of a frozen protocol file blocks further main runs
    original = search.read_text(encoding="utf-8")
    search.write_text(original + "# edited\n", encoding="utf-8")
    try:
        with pytest.raises(IntegrityError, match="changed since the freeze"):
            cmd_stage(ctx, ns(stage="S1"))
    finally:
        search.write_text(original, encoding="utf-8")
