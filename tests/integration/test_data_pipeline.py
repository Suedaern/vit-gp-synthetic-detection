"""End-to-end ``vitgp data`` pipeline on a synthetic CIFAKE-like archive (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cifake_fixture import make_archive, make_project
from vitgp.cli import (
    EXIT_ACQUISITION,
    EXIT_OK,
    EXIT_REVIEW_REQUIRED,
    EXIT_VALIDATION,
    EXIT_VITGP,
    main,
)
from vitgp.data.acquire import CREDENTIAL_ENV_VARS
from vitgp.data.restricted import read_ledger
from vitgp.tracking import list_runs

SECRET = "fedcba9876543210fedcba9876543210"


@pytest.fixture(autouse=True)
def _isolate_credentials(monkeypatch, tmp_path: Path):
    for name in CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "no-kaggle"))


def run(root: Path, *args: str) -> int:
    return main(["--project-root", str(root), "data", *args])


def test_full_pipeline(tmp_path: Path, capsys, monkeypatch) -> None:
    root = make_project(tmp_path)
    archive = make_archive(tmp_path, cross_split_overlap=True)

    assert run(root, "status") == EXIT_OK
    assert run(root, "validate") == EXIT_ACQUISITION  # never acquires implicitly
    assert run(root, "acquire", "--kaggle") == EXIT_ACQUISITION  # no credentials -> instructions
    assert "kaggle.json" in capsys.readouterr().err

    assert run(root, "acquire", "--archive", str(archive)) == EXIT_OK
    assert run(root, "validate") == EXIT_OK
    assert run(root, "index") == EXIT_OK
    assert run(root, "audit") == EXIT_OK
    capsys.readouterr()
    assert run(root, "integrity") == EXIT_REVIEW_REQUIRED  # planted overlap, escalated
    out = capsys.readouterr().out
    assert "recorded before execution" in out
    assert '"n_test_with_exact_file_match": 1' in out
    assert run(root, "folds") == EXIT_OK
    assert run(root, "verify", "--deep") == EXIT_OK

    # idempotence: nothing regenerated, nothing re-acquired
    capsys.readouterr()
    assert run(root, "acquire", "--archive", str(archive)) == EXIT_OK
    for step in ("validate", "index", "audit", "folds"):
        assert run(root, step) == EXIT_OK
    assert run(root, "integrity") == EXIT_REVIEW_REQUIRED
    out = capsys.readouterr().out
    assert "already acquired" in out
    assert out.count("not regenerated") == 5

    acq = json.loads((root / "data" / "cifake_acquisition.json").read_text(encoding="utf-8"))
    dataset_dir = root / "artifacts" / "data" / "cifake" / acq["dataset_id"]
    folds = (dataset_dir / "folds" / "folds.csv").read_text(encoding="utf-8").splitlines()
    assert folds[0] == "image_id,label,fold"
    assert len(folds) - 1 == 30
    assert all(line.startswith("train/") for line in folds[1:])  # training split only
    manifest = json.loads((dataset_dir / "folds" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameters"]["seed_keys"] == ["cv", "cv_folds_v1"]
    assert (
        manifest["summary"]["duplicate_group_fold_spread"]["exact_pixel_sha256_groups"]["n_groups"]
        == 1
    )

    # test-index access happened exactly once, for the approved purpose
    ledger = read_ledger(root / "artifacts" / "ledger" / "test_access.jsonl")
    assert [e["purpose"] for e in ledger] == ["cross_split_integrity"]

    # runs are tracked with external artifact references and resource metrics
    runs = list_runs(root / "artifacts" / "runs")
    completed = [r for r in runs if r.status == "COMPLETED"]
    assert {r.name for r in completed} >= {
        "data-acquire",
        "data-validate",
        "data-index",
        "data-audit",
        "data-integrity",
        "data-folds",
    }
    audit_run = next(r for r in completed if r.name == "data-audit")
    assert audit_run.external_artifacts[0].relpath.endswith("audit/manifest.json")
    assert audit_run.metrics["resource.wall_time_s"] > 0

    # no absolute paths or credentials in persisted artifacts
    monkeypatch.setenv("KAGGLE_KEY", SECRET)
    for path in [*dataset_dir.rglob("*.json"), *dataset_dir.rglob("*.csv")]:
        text = path.read_text(encoding="utf-8")
        assert str(tmp_path) not in text, path
        assert SECRET not in text

    # tampering with the folds is detected
    fold_file = dataset_dir / "folds" / "folds.csv"
    fold_file.write_text(
        fold_file.read_text(encoding="utf-8").replace(",0\n", ",1\n", 1), encoding="utf-8"
    )
    assert run(root, "verify") == EXIT_VITGP
    assert run(root, "folds") == EXIT_VITGP  # refuses to silently regenerate


def test_validation_failure_blocks_indexing(tmp_path: Path, capsys) -> None:
    counts = {
        "train": {"REAL": 15, "FAKE": 16},
        "test": {"REAL": 5, "FAKE": 5},
    }  # expectation differs
    root = make_project(tmp_path, counts=counts)
    assert run(root, "acquire", "--archive", str(make_archive(tmp_path))) == EXIT_OK
    assert run(root, "validate") == EXIT_VALIDATION
    assert "COUNT_MISMATCH" in capsys.readouterr().out
    assert run(root, "validate") == EXIT_VALIDATION  # stored FAIL report is reused
    assert run(root, "index") == EXIT_VALIDATION
    assert [
        r.status for r in list_runs(root / "artifacts" / "runs") if r.name == "data-validate"
    ] == ["FAILED"]


def test_steps_require_predecessors(tmp_path: Path, capsys) -> None:
    root = make_project(tmp_path)
    assert run(root, "acquire", "--archive", str(make_archive(tmp_path))) == EXIT_OK
    assert run(root, "index") == EXIT_VITGP
    assert run(root, "audit") == EXIT_VITGP
    assert run(root, "folds") == EXIT_VITGP
    assert "run 'vitgp data validate' first" in capsys.readouterr().err


def test_changed_procedure_is_refused(tmp_path: Path, capsys) -> None:
    root = make_project(tmp_path)
    assert run(root, "acquire", "--archive", str(make_archive(tmp_path))) == EXIT_OK
    for step in ("validate", "index", "audit"):
        assert run(root, step) == EXIT_OK
    assert run(root, "integrity") in (EXIT_OK, EXIT_REVIEW_REQUIRED)
    config = root / "configs" / "default.yaml"
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "phash_hamming_threshold: 4", "phash_hamming_threshold: 6"
        ),
        encoding="utf-8",
    )
    assert run(root, "integrity") == EXIT_VITGP
    assert "frozen" in capsys.readouterr().err


def test_incompatible_existing_folds(tmp_path: Path, capsys) -> None:
    root = make_project(tmp_path)
    assert run(root, "acquire", "--archive", str(make_archive(tmp_path))) == EXIT_OK
    for step in ("validate", "index", "folds"):
        assert run(root, step) == EXIT_OK
    config = root / "configs" / "default.yaml"
    config.write_text(
        config.read_text(encoding="utf-8").replace("seed_name: cv_folds_v1", "seed_name: other"),
        encoding="utf-8",
    )
    assert run(root, "folds") == EXIT_VITGP
    assert "incompatible" in capsys.readouterr().err
