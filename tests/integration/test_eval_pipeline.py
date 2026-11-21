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
    assert "completed 0, failed 0, already done 6" in capsys.readouterr().out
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
