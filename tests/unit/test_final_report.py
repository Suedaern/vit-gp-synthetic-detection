"""Publication tables/figures from synthetic unit payloads (no real results, no data)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vitgp.final import report

pytest.importorskip("matplotlib")
M = report.METRICS
EXPRS = ["add(X1, sub(X2, X3))", "add(X1, mul(X2, X4))", "sub(X5, neg(X1))", "add(X2, X2)"]


def _unit(family, fold, rep, *, c=None, auc=0.8, expr="add(X1, X2)", reuse=None, inner=True):
    rng = np.random.default_rng(fold * 10 + rep + (0 if c is None else int(c * 1e4)))
    metrics = {m: float(auc + rng.normal(0, 0.01)) for m in M}
    metrics["confusion_matrix"] = {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    params = {"parsimony_coefficient": c} if c is not None else {"C": 1.0}
    diag = {
        "node_count": 5 + fold + rep,
        "depth": 3,
        "n_distinct_features": 2,
        "n_constants": 0,
        "expression": expr,
        "feature_indices": [1, 2 + rep],
        "history": [{"generation": g, "best_raw_fitness": 0.7 - g / 100, "mean_length": g}
                    for g in range(1, 4)],
    }  # fmt: skip
    return {
        "family": family, "outer_fold": fold, "repetition": rep, "selected_params": params,
        "inner_results": [{"mean_inner_roc_auc": 0.8, "candidate": 0}] if inner else [],
        "outer": {"metrics": metrics, "fit_s": 1.0, "infer_s": 0.1, "model_size_bytes": 1000,
                  "diagnostics": diag},
        "unit_wall_s": 2.0, "sampled_peak_tree_rss_bytes": 2**20 * 100, "reuse": reuse,
    }  # fmt: skip


@pytest.fixture
def R():
    cs = [0.0, 0.0001, 0.001, 0.003]
    out = {"A_base": {}, "C_base": {}, "A_gp": {}, "C_gp": {}, "sweep": {}, "seed_A_gp": {},
           "seed_C_gp": {}, "seed_A_base": {}}  # fmt: skip
    for k in range(5):
        for fam, auc in (("linear_svm", 0.99), ("mlp", 0.997), ("rf", 0.975)):
            out["A_base"][f"{fam}__f{k}__r0__nall"] = _unit(fam, k, 0, auc=auc)
            out["C_base"][f"{fam}__f{k}__r0__nall"] = _unit(fam, k, 0, auc=auc)
            if fam != "linear_svm":
                for r in range(1, 5):
                    out["seed_A_base"][f"{fam}__f{k}__r{r}__nall"] = _unit(fam, k, r, auc=auc)
        for proto in ("A", "C"):
            out[f"{proto}_gp"][f"gp__f{k}__r0__nall"] = _unit("gp", k, 0, c=0.0, expr=EXPRS[k % 4])
            for r in range(1, 5):
                out[f"seed_{proto}_gp"][f"gp__f{k}__r{r}__nall"] = _unit(
                    "gp", k, r, c=0.0, expr=EXPRS[r % 4],
                    reuse={"reused": True} if proto == "A" else None, inner=False,
                )  # fmt: skip
        for i, c in enumerate(cs):
            for r in range(5):
                out["sweep"][f"gp__c{i}__f{k}__r{r}__nall"] = _unit(
                    "gp", k, r, c=c, auc=0.82 - i * 0.02, expr=EXPRS[(i + r) % 4], inner=False
                )
    return out


def _final():
    def model(auc):
        ci = {m: {"point": auc, "low": auc - 0.01, "high": auc + 0.01, "sd": 0.005} for m in
              ("roc_auc", "accuracy", "f1", "balanced_accuracy")}  # fmt: skip
        return {**dict.fromkeys(M, auc), "confusion_matrix": {"tn": 1, "fp": 0, "fn": 0, "tp": 1},
                "bootstrap_ci": ci}  # fmt: skip

    proto = {
        "n": 10,
        "per_model": {"linear_svm__r0": model(0.99), "gp__r0": model(0.8), "gp__r1": model(0.82)},
        "gp_aggregate": {
            **{m: {"mean": 0.81, "sd_over_seeds": 0.01} for m in M},
            "bootstrap_ci_of_seed_mean": {"roc_auc": {"low": 0.8, "high": 0.82}},
        },
        "gp_minus_baseline": {"roc_auc": {"linear_svm__r0": {
            "point": -0.18, "low": -0.2, "high": -0.16, "p_two_sided": 0.0, "p_holm": 0.0}}},
    }  # fmt: skip
    return {"protocols": {"A": proto, "B": proto}}


def test_tables(R) -> None:
    folds, summary, matched = report.cv_tables(R)
    assert len(folds) == 2 * 4 * 5
    assert {r["aggregate"] for r in summary} == {"5-fold", "folds 1-4"}
    assert len(matched) == 6
    assert all(0 <= r["nb_p_holm"] <= 1 for r in matched)
    seeds = report.seed_table(R)
    assert [(r["family"], r["protocol"]) for r in seeds] == [
        ("gp", "A"), ("gp", "C"), ("mlp", "A"), ("rf", "A")]  # fmt: skip
    assert "node_count_within_fold_sd_mean" in seeds[0]
    units, sweep = report.sweep_table(R)
    assert len(units) == 100
    assert len(sweep) == 4
    assert any(r["pareto_non_dominated"] for r in sweep)
    programs, struct, coefs = report.structure_tables(R)
    assert len(programs) == 100 + 25  # de-duplicated: sweep + Protocol C selected
    a_sweep = [r for r in struct if r["group"] == "A-sweep"]
    assert len(a_sweep) == 4
    assert all(0 <= r["exactly_linear_share"] <= 1 for r in struct)
    assert coefs
    runtime = report.runtime_table(
        R,
        {
            "gp__r0": {
                "family": "gp",
                "fit_s": 3.0,
                "repetition": 0,
                "model_size_bytes": 2**20,
                "peak_rss_bytes": 2**20,
            }
        },
    )
    assert runtime[-1]["experiment"] == "final_training_100k"
    assert any(r["reused_units"] == 20 for r in runtime)
    perf, comp = report.final_tables(_final())
    assert any(r["model"] == "gp (mean of 5 seeds)" for r in perf)
    assert comp[0]["comparison"].startswith("GP(seed mean)")
    assert report._csv([{"a": 1}, {"b": None}]).splitlines() == ["a,b", "1,", ","]


def test_figures_and_build_report(R, tmp_path, monkeypatch) -> None:
    folds, _, _ = report.cv_tables(R)
    units, sweep = report.sweep_table(R)
    _, struct, _ = report.structure_tables(R)
    files = report.figures(tmp_path, R, units, sweep, report.seed_table(R), struct, folds,
                           report.runtime_table(R, {}), _final())  # fmt: skip
    assert len(files) == 16
    assert all((tmp_path / f).stat().st_size > 0 for f in files)

    monkeypatch.setattr(report, "_load", lambda root, prefix: R[
        {v: k for k, v in report.EXPERIMENTS.items()}[prefix]])  # fmt: skip
    out_dir = tmp_path / "final"
    (out_dir).mkdir()
    (out_dir / "results.json").write_text(json.dumps(_final()), encoding="utf-8")
    ctx = SimpleNamespace(paths=SimpleNamespace(artifacts_dir=tmp_path))
    summary = report.build_report(ctx, None, out_dir)
    assert summary["final_results_present"] is True
    assert "final_test_performance.csv" in summary["tables"]
    assert (out_dir / "publication" / "index.json").exists()


def test_load_requires_complete_unique_experiment(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="expected one"):
        report._load(tmp_path, "nothing")
