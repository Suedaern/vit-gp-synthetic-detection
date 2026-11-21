"""RunTracker lifecycle, immutability, integrity and recovery."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from vitgp.errors import IntegrityError, RunStateError
from vitgp.tracking import (
    MANIFEST_FILENAME,
    RunStatus,
    RunTracker,
    list_runs,
    load_manifest,
    reconcile_stale_runs,
    verify_run_artifacts,
)

HASH = "a" * 64
CONFIG = {"schema_version": 1, "seeds": {"master_seed": 1}}


def tracker(runs_dir: Path, **kwargs) -> RunTracker:
    params = {"name": "unit", "config": CONFIG, "config_hash": HASH, "seed": 42}
    params.update(kwargs)
    return RunTracker(runs_dir, **params)


def read(run_dir: Path) -> dict:
    return json.loads((run_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))


def test_successful_lifecycle(tmp_path: Path) -> None:
    with tracker(tmp_path, git={"commit": "abc", "dirty": False}, environment={"x": 1}) as run:
        running = read(run.run_dir)
        assert running["status"] == "RUNNING"
        assert running["finished_at"] is None
        run.log_metrics({"accuracy": 0.75, "n_samples": 10})
    manifest = read(run.run_dir)
    assert manifest["status"] == "COMPLETED"
    assert manifest["schema_version"] == 1
    assert manifest["run_id"] == run.run_id == run.run_dir.name
    assert manifest["config"] == CONFIG
    assert manifest["config_hash"] == HASH
    assert manifest["seed"] == 42
    assert manifest["seed_scheme"] == "vitgp-seedseq-v1"
    assert manifest["git"] == {"commit": "abc", "dirty": False}
    assert manifest["environment"] == {"x": 1}
    assert manifest["metrics"] == {"accuracy": 0.75, "n_samples": 10.0}
    assert manifest["started_at"] <= manifest["finished_at"]
    assert manifest["process"]["hostname"] == socket.gethostname()
    assert manifest["error"] is None


def test_seed_scheme_absent_without_seed(tmp_path: Path) -> None:
    with tracker(tmp_path, seed=None) as run:
        pass
    assert read(run.run_dir)["seed_scheme"] is None


def test_exception_marks_failed_and_reraises(tmp_path: Path) -> None:
    run = tracker(tmp_path)
    with pytest.raises(ZeroDivisionError), run:
        _ = 1 / 0
    manifest = read(run.run_dir)
    assert manifest["status"] == "FAILED"
    assert manifest["error"]["type"] == "ZeroDivisionError"
    assert "ZeroDivisionError" in manifest["error"]["traceback"]
    assert manifest["finished_at"] is not None


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupt_is_not_completed(tmp_path: Path, interrupt) -> None:
    run = tracker(tmp_path)
    with pytest.raises(interrupt), run:
        raise interrupt()
    assert read(run.run_dir)["status"] == "INTERRUPTED"


def test_terminal_runs_are_immutable(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        pass
    with pytest.raises(RunStateError, match="immutable"):
        run.log_metrics({"late": 1.0})
    with pytest.raises(RunStateError):
        run.complete()
    with pytest.raises(RunStateError):
        run.fail(RuntimeError("x"))
    with pytest.raises(RunStateError):
        run.artifact_path("x.txt")


def test_explicit_status_inside_context_is_respected(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        run.interrupt()
    assert read(run.run_dir)["status"] == "INTERRUPTED"


def test_not_started(tmp_path: Path) -> None:
    run = tracker(tmp_path)
    with pytest.raises(RunStateError, match="not been started"):
        _ = run.run_id
    with pytest.raises(RunStateError):
        run.log_metrics({"a": 1.0})


def test_cannot_start_twice(tmp_path: Path) -> None:
    run = tracker(tmp_path).start()
    with pytest.raises(RunStateError, match="already started"):
        run.start()
    run.complete()


def test_each_run_gets_a_new_directory(tmp_path: Path) -> None:
    ids = set()
    for _ in range(5):
        with tracker(tmp_path) as run:
            ids.add(run.run_id)
    assert len(ids) == 5
    assert len(list_runs(tmp_path)) == 5


@pytest.mark.parametrize(
    ("metrics", "error"),
    [
        ({"a": float("nan")}, ValueError),
        ({"a": float("inf")}, ValueError),
        ({"a": True}, TypeError),
        ({"a": "0.5"}, TypeError),
        ({"bad name": 1.0}, ValueError),
        ({"": 1.0}, ValueError),
    ],
)
def test_metric_validation(tmp_path: Path, metrics, error) -> None:
    with tracker(tmp_path) as run, pytest.raises(error):
        run.log_metrics(metrics)


def test_metrics_cannot_be_overwritten(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        run.log_metrics({"fold0/accuracy": 0.5})
        with pytest.raises(RunStateError, match="refusing to overwrite"):
            run.log_metrics({"fold0/accuracy": 0.9})
    assert read(run.run_dir)["metrics"] == {"fold0/accuracy": 0.5}


def test_artifacts_recorded_and_verified(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        path = run.artifact_path("outputs/predictions.csv")
        path.write_text("id,score\n1,0.5\n", encoding="utf-8")
        entry = run.log_artifact("predictions", path)
        assert entry.relpath == "outputs/predictions.csv"
        with pytest.raises(RunStateError, match="already recorded"):
            run.log_artifact("predictions", path)
    manifest = verify_run_artifacts(run.run_dir)
    assert manifest.artifacts[0].size_bytes == path.stat().st_size


def test_corrupted_artifact_detected(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        path = run.artifact_path("a.txt")
        path.write_text("original", encoding="utf-8")
        run.log_artifact("a", path)
    path.write_text("tampered", encoding="utf-8")
    with pytest.raises(IntegrityError, match="hash mismatch"):
        verify_run_artifacts(run.run_dir)


def test_missing_artifact_detected(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        path = run.artifact_path("a.txt")
        path.write_text("x", encoding="utf-8")
        run.log_artifact("a", path)
    path.unlink()
    with pytest.raises(IntegrityError, match="missing"):
        verify_run_artifacts(run.run_dir)


def test_artifact_path_must_stay_inside_run_dir(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    with tracker(tmp_path / "runs") as run:
        with pytest.raises(ValueError, match="outside the run directory"):
            run.artifact_path("../escape.txt")
        with pytest.raises(ValueError, match="outside the run directory"):
            run.log_artifact("o", outside)
        with pytest.raises(ValueError, match="manifest"):
            run.artifact_path(MANIFEST_FILENAME)
        with pytest.raises(FileNotFoundError):
            run.log_artifact("ghost", run.run_dir / "ghost.txt")


def test_corrupted_manifest_detected(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        pass
    (run.run_dir / MANIFEST_FILENAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(IntegrityError, match="corrupted"):
        load_manifest(run.run_dir)


def test_manifest_schema_violation_detected(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        pass
    data = read(run.run_dir)
    data["unexpected"] = 1
    (run.run_dir / MANIFEST_FILENAME).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(IntegrityError):
        load_manifest(run.run_dir)


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="missing"):
        load_manifest(tmp_path)


def test_list_runs_empty(tmp_path: Path) -> None:
    assert list_runs(tmp_path / "nonexistent") == []


@pytest.mark.parametrize("name", ["", "has space", "../x", "a" * 65])
def test_invalid_run_name(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="invalid run name"):
        tracker(tmp_path, name=name)


def test_invalid_config_hash(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="config_hash"):
        tracker(tmp_path, config_hash="xyz")


# --------------------------------------------------------------------- recovery
def _simulate_crash(tmp_path: Path) -> RunTracker:
    """Start a run and abandon it, as if the process had been killed."""
    run = tracker(tmp_path, capture_log=False).start()
    return run


def test_reconcile_marks_dead_runs_interrupted(tmp_path: Path) -> None:
    run = _simulate_crash(tmp_path)
    assert reconcile_stale_runs(tmp_path, is_alive=lambda info: False) == [run.run_id]
    manifest = load_manifest(run.run_dir)
    assert manifest.status is RunStatus.INTERRUPTED
    assert manifest.error is not None
    assert manifest.error.type == "ProcessVanished"
    assert reconcile_stale_runs(tmp_path, is_alive=lambda info: False) == []  # idempotent


def test_reconcile_leaves_live_runs(tmp_path: Path) -> None:
    run = _simulate_crash(tmp_path)
    assert reconcile_stale_runs(tmp_path) == []  # this process is alive
    assert load_manifest(run.run_dir).status is RunStatus.RUNNING
    run.complete()


def test_reconcile_detects_pid_reuse(tmp_path: Path) -> None:
    run = _simulate_crash(tmp_path)
    data = read(run.run_dir)
    data["process"]["create_time"] = 1.0  # same pid, different process start time
    (run.run_dir / MANIFEST_FILENAME).write_text(json.dumps(data), encoding="utf-8")
    assert reconcile_stale_runs(tmp_path) == [run.run_id]


def test_reconcile_detects_vanished_pid(tmp_path: Path) -> None:
    run = _simulate_crash(tmp_path)
    data = read(run.run_dir)
    data["process"]["pid"] = 2**22 + 12345  # practically never a live pid
    (run.run_dir / MANIFEST_FILENAME).write_text(json.dumps(data), encoding="utf-8")
    assert reconcile_stale_runs(tmp_path) == [run.run_id]


def test_reconcile_ignores_other_hosts(tmp_path: Path) -> None:
    run = _simulate_crash(tmp_path)
    data = read(run.run_dir)
    data["process"]["hostname"] = "some-other-machine"
    (run.run_dir / MANIFEST_FILENAME).write_text(json.dumps(data), encoding="utf-8")
    assert reconcile_stale_runs(tmp_path, is_alive=lambda info: False) == []


def test_reconcile_never_touches_completed_runs(tmp_path: Path) -> None:
    with tracker(tmp_path) as run:
        pass
    assert reconcile_stale_runs(tmp_path, is_alive=lambda info: False) == []
    assert load_manifest(run.run_dir).status is RunStatus.COMPLETED


def test_run_log_captured(tmp_path: Path) -> None:
    import logging

    from vitgp.utils.log import configure_logging

    configure_logging("WARNING")
    with tracker(tmp_path) as run:
        logging.getLogger("vitgp.experiment").info("inside run")
    lines = (run.run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    messages = [json.loads(line)["message"] for line in lines]
    assert "inside run" in messages
    assert "run finished" in messages
