"""Final training failure policy: one controlled retry, failed seeds recorded, never substituted."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from sklearn.datasets import make_classification

from vitgp.evaluation.splits import TrainingData
from vitgp.final import train
from vitgp.final.config import FinalConfig
from vitgp.gp.estimator import MonitoredSymbolicClassifier, NonFiniteFitnessError


@pytest.fixture
def setup(tmp_path):
    X, y = make_classification(n_samples=60, n_features=6, random_state=0)
    data = TrainingData(
        X=X.astype(np.float32), y=y, groups=np.arange(60).astype(str), folds=np.zeros(60, int),
        image_ids=[f"i{k}" for k in range(60)], cache_manifest_sha256="c",
        fold_manifest_sha256="f", protocol="A",
    )  # fmt: skip
    search = tmp_path / "gp.yaml"
    search.write_text(
        yaml.safe_dump(
            {
                "family": "gp",
                "strategy": "grid",
                "seed_name": "s",
                "fixed": {"population_size": 10, "generations": 1},
                "space": {"parsimony_coefficient": [0.001]},
            }
        ),
        encoding="utf-8",
    )
    cfg = FinalConfig.model_validate({
        "name": "t", "scenario_manifest_sha256": "0" * 64, "cache_id": "c",
        "selection": {"inner_folds": 3, "seed_name": "final_cv"}, "model_seed_name": "final_model",
        "families": {"gp": {"search": "gp.yaml", "repetitions": [0, 1]}},
        "bootstrap": {"n_resamples": 100, "confidence": 0.95, "seed_name": "b"},
        "expected_test_rows": 1, "expected_protocol_b_excluded": 0, "ledger_entries_before": 0,
    })  # fmt: skip
    return cfg, data, tmp_path


def _fail_for(monkeypatch, plan):
    """plan: seed -> list of outcomes per attempt ('fail' or 'ok')."""
    original = MonitoredSymbolicClassifier.fit
    calls: dict[int, int] = {}

    def fit(self, X, y):
        n = calls.get(self.random_state, 0)
        calls[self.random_state] = n + 1
        outcomes = plan.get(self.random_state, [])
        if n < len(outcomes) and outcomes[n] == "fail":
            raise NonFiniteFitnessError("boom", where="raw_fitness", generation=1, count=1)
        return original(self, X, y)

    monkeypatch.setattr(MonitoredSymbolicClassifier, "fit", fit)
    return calls


def test_reproducible_failure_recorded_and_retry_success_flagged(setup, monkeypatch) -> None:
    cfg, data, out = setup
    seed0, seed1 = cfg.model_seed(1, "gp", 0), cfg.model_seed(1, "gp", 1)
    # Selection (single candidate) does not fit; refits: r0 fails twice, r1 fails once then works.
    calls = _fail_for(monkeypatch, {seed0: ["fail", "fail"], seed1: ["fail", "ok"]})
    summary = train.run_training(cfg, data, project_root=out, out_dir=out / "o", master_seed=1)
    m = summary["gp"]["models"]
    assert m[0] == {"failed": True, "status": "FAILED_NONFINITE_REPRODUCIBLE"}
    assert calls[seed0] == 2  # exactly one controlled retry, same seed
    fail = train.read_verified(out / "o" / "failures" / "gp__r0.json")
    assert fail["seed"] == seed0
    assert len(fail["attempts"]) == 2
    assert m[1]["review_flags"] == ["nonfinite_not_reproduced"]
    assert m[1]["seed"] == seed1
    # resumed run reads the recorded outcomes; nothing is re-fitted or substituted
    again = train.run_training(cfg, data, project_root=out, out_dir=out / "o", master_seed=1)
    assert again["gp"]["models"][0]["failed"] is True
    assert calls[seed0] == 2


def test_inconsistent_failure_signature(setup, monkeypatch) -> None:
    cfg, data, out = setup
    seed0 = cfg.model_seed(1, "gp", 0)
    original = MonitoredSymbolicClassifier.fit
    state = {"n": 0}

    def fit(self, X, y):
        if self.random_state == seed0:
            state["n"] += 1
            raise NonFiniteFitnessError("x", where="raw_fitness", generation=state["n"], count=1)
        return original(self, X, y)

    monkeypatch.setattr(MonitoredSymbolicClassifier, "fit", fit)
    summary = train.run_training(cfg, data, project_root=out, out_dir=out / "o", master_seed=1)
    assert summary["gp"]["models"][0]["status"] == "FAILED_NONFINITE_INCONSISTENT"


def test_selection_tamper_detected(setup) -> None:
    cfg, data, out = setup
    train.run_training(cfg, data, project_root=out, out_dir=out / "o", master_seed=1)
    path = out / "o" / "selection" / "gp.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"n_train": 60', '"n_train": 61'),
                    encoding="utf-8")  # fmt: skip
    with pytest.raises(Exception, match="content hash"):
        train.run_training(cfg, data, project_root=out, out_dir=out / "o", master_seed=1)
