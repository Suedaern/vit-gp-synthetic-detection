"""End-to-end PHASE 7 on synthetic data (tiny embeddings): train -> freeze -> evaluate -> report.

Uses only a synthetic project; the official test split is never touched. Exercises every gate:
training closes after the freeze, tampering blocks evaluation, the evaluation runs exactly once
and every restricted access is ledgered with the ``final_evaluation`` purpose.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from cifake_fixture import install_tiny_checkpoint, make_archive, make_project
from vitgp.cli import EXIT_OK, EXIT_REVIEW_REQUIRED, main
from vitgp.data.acquire import CREDENTIAL_ENV_VARS
from vitgp.data.restricted import read_ledger
from vitgp.errors import IntegrityError, RunStateError

pytest.importorskip("torch")
pytest.importorskip("transformers")

SEARCH = {
    "linear_svm": {"family": "linear_svm", "strategy": "grid", "seed_name": "f_svm",
                   "fixed": {"max_iter": 2000}, "space": {"C": [0.1, 1.0]}},
    "mlp": {"family": "mlp", "strategy": "grid", "seed_name": "f_mlp",
            "fixed": {"max_iter": 30}, "space": {"hidden_layer_sizes": [[4]]}},
    "rf": {"family": "rf", "strategy": "grid", "seed_name": "f_rf",
           "fixed": {"n_estimators": 5}, "space": {"min_samples_leaf": [1, 2]}},
    "gp": {"family": "gp", "strategy": "grid", "seed_name": "f_gp",
           "fixed": {"population_size": 20, "generations": 2, "tournament_size": 3,
                     "input_scale": 0.1, "audit_rows": 10},
           "space": {"parsimony_coefficient": [0.0, 0.001]}},
}  # fmt: skip


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    import os

    import vitgp.features.commands as fcommands
    from vitgp.utils.resources import THREAD_ENV_VARS

    tmp = tmp_path_factory.mktemp("final")
    saved = {n: os.environ.pop(n, None) for n in CREDENTIAL_ENV_VARS}
    saved_threads = {n: os.environ.get(n) for n in THREAD_ENV_VARS}
    original = fcommands.EMBED_DIM
    fcommands.EMBED_DIM = 32
    try:
        root = make_project(
            tmp, features__device="cpu", features__batch_size=8, features__shard_size=16
        )
        archive = make_archive(tmp, cross_split_overlap=True)
        run = lambda *a: main(["--project-root", str(root), *a])  # noqa: E731
        assert run("data", "acquire", "--archive", str(archive)) == EXIT_OK
        for step in ("validate", "index", "audit"):
            assert run("data", step) == EXIT_OK
        assert run("data", "integrity") == EXIT_REVIEW_REQUIRED  # planted train/test overlap
        for step in ("folds", "group-folds", "protocol-b-mask"):
            assert run("data", step) == EXIT_OK
        install_tiny_checkpoint(root)
        assert run("features", "extract", "--split", "train") == EXIT_OK
        assert run("features", "extract", "--split", "test") == EXIT_OK
    finally:
        fcommands.EMBED_DIM = original
        for n, v in saved.items():
            if v is not None:
                os.environ[n] = v
        for n, v in saved_threads.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v
    # synthetic search grids, a stand-in Scenario freeze manifest and a final configuration
    for fam, spec in SEARCH.items():
        p = root / "configs" / "search" / f"{fam}.yaml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(spec), encoding="utf-8")
    scen = root / "docs" / "protocol" / "freeze_manifest_t.json"
    scen.parent.mkdir(parents=True, exist_ok=True)
    scen.write_text(json.dumps({"scenario": "t", "files": {}, "experiments": []}), encoding="utf-8")
    acq = json.loads((root / "data" / "cifake_acquisition.json").read_text(encoding="utf-8"))
    cache_id = next((root / "artifacts" / "features" / acq["dataset_id"]).iterdir()).name
    ledger = root / "artifacts" / "ledger" / "test_access.jsonl"
    cfg = {
        "name": "final_t",
        "scenario_manifest_sha256": hashlib.sha256(scen.read_bytes()).hexdigest(),
        "cache_id": cache_id,
        "selection": {"inner_folds": 3, "seed_name": "final_cv"},
        "model_seed_name": "final_model",
        "families": {f: {"search": f"configs/search/{f}.yaml",
                         "repetitions": [0, 1] if f == "gp" else [0]} for f in SEARCH},
        "bootstrap": {"n_resamples": 200, "confidence": 0.95, "seed_name": "final_bootstrap"},
        "expected_test_rows": 10,
        "expected_protocol_b_excluded": 1,
        "ledger_entries_before": len(read_ledger(ledger)),
    }  # fmt: skip
    cfg_path = root / "configs" / "final" / "final_t.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return root, cfg_path


def _ctx(root: Path, clean: bool = True):
    from vitgp.data.commands import _context

    ctx = _context(argparse.Namespace(config=None), root)
    git = {"available": True, "dirty": not clean, "commit": "f" * 40, "branch": "main"}
    return dataclasses.replace(ctx, git=git)


def _ns(cfg_path: Path, **kw) -> argparse.Namespace:
    return argparse.Namespace(config=None, final_config=cfg_path, family=None, **kw)


def test_final_pipeline_end_to_end(project, capsys) -> None:
    from vitgp.final import commands as fc

    root, cfg_path = project
    ledger_path = root / "artifacts" / "ledger" / "test_access.jsonl"
    before = len(read_ledger(ledger_path))
    out_dir = root / "artifacts" / "final" / "final_t"

    with pytest.raises(RunStateError, match="clean Git"):
        fc.cmd_train(_ctx(root, clean=False), _ns(cfg_path))
    with pytest.raises(RunStateError, match="missing"):  # nothing trained yet
        fc.cmd_freeze(_ctx(root), _ns(cfg_path))
    assert fc.cmd_train(_ctx(root), _ns(cfg_path)) == EXIT_OK
    assert len(read_ledger(ledger_path)) == before  # training never touches restricted data
    sel = json.loads((out_dir / "selection" / "gp.json").read_text(encoding="utf-8"))["payload"]
    assert sel["n_train"] == 30
    assert len(sel["selection_records"]) == 2
    meta = json.loads((out_dir / "models" / "gp__r1.json").read_text(encoding="utf-8"))["payload"]
    assert meta["preprocessing"]["steps"] == ["scale", "input_scale", "model"]
    assert len(meta["preprocessing"]["scaler_mean"]) == 32
    assert (
        meta["seed"]
        != json.loads((out_dir / "models" / "gp__r0.json").read_text("utf-8"))["payload"]["seed"]
    )
    assert fc.cmd_train(_ctx(root), _ns(cfg_path)) == EXIT_OK  # resumable: nothing recomputed

    with pytest.raises(RunStateError, match="final-evaluation manifest missing"):
        fc.cmd_evaluate(_ctx(root), _ns(cfg_path))
    assert fc.cmd_freeze(_ctx(root), _ns(cfg_path)) == EXIT_OK
    manifest_file = root / "docs" / "protocol" / "final_eval_manifest_final_t.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert set(manifest["models"]) == {"linear_svm__r0", "mlp__r0", "rf__r0", "gp__r0", "gp__r1"}
    assert manifest["authorised_purposes"]["protocol_b_mask"] == "final_evaluation"
    with pytest.raises(IntegrityError, match="immutable"):
        fc.cmd_freeze(_ctx(root), _ns(cfg_path))
    with pytest.raises(RunStateError, match="training is closed"):
        fc.cmd_train(_ctx(root), _ns(cfg_path))

    # tampering with a frozen model blocks the evaluation before any restricted access
    model = out_dir / "models" / "rf__r0.pkl"
    original = model.read_bytes()
    model.write_bytes(original + b"x")
    with pytest.raises(IntegrityError, match="changed since the freeze"):
        fc.cmd_evaluate(_ctx(root), _ns(cfg_path))
    model.write_bytes(original)
    assert len(read_ledger(ledger_path)) == before

    assert fc.cmd_evaluate(_ctx(root), _ns(cfg_path)) == EXIT_OK
    entries = read_ledger(ledger_path)[before:]
    assert [(e["resource"], e["purpose"]) for e in entries] == [
        ("test_index", "final_evaluation"),
        ("test_embeddings", "final_evaluation"),
        ("protocol_b_mask", "final_evaluation"),
    ]
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results["data"]["n_test"] == 10
    assert results["data"]["protocol_b_retained"] == 9
    assert results["protocols"]["B"]["n"] == 9
    gp = results["protocols"]["A"]["gp_aggregate"]
    assert len(gp["roc_auc"]["per_seed"]) == 2
    comps = results["protocols"]["A"]["gp_minus_baseline"]["roc_auc"]
    assert set(comps) == {"linear_svm__r0", "mlp__r0", "rf__r0"}
    assert all("p_holm" in v for v in comps.values())
    preds = sorted((out_dir / "predictions").glob("*.csv"))
    assert len(preds) == 5
    header = preds[0].read_text(encoding="utf-8").splitlines()[0]
    assert header == "image_id,label,score,pred,protocol_b_excluded"
    with pytest.raises(IntegrityError, match="never re-run"):
        fc.cmd_evaluate(_ctx(root), _ns(cfg_path))
    assert len(read_ledger(ledger_path)) == before + 3  # the refused re-run accessed nothing
