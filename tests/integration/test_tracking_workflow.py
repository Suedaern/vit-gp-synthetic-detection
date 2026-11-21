"""End-to-end infrastructure workflow on synthetic data (no scientific results).

config -> hash -> derived seed -> tracked run with environment + git provenance ->
artifact -> integrity verification -> recovery scan.
"""

from __future__ import annotations

import numpy as np

from vitgp.config import config_hash, load_config, resolve_paths
from vitgp.tracking import RunStatus, list_runs, reconcile_stale_runs, verify_run_artifacts
from vitgp.tracking.run import RunTracker
from vitgp.utils.environment import collect_environment
from vitgp.utils.fileio import atomic_write_json
from vitgp.utils.git import git_info
from vitgp.utils.seeding import derive_rng, derive_seed


def test_full_infrastructure_workflow(project_dir) -> None:
    config = load_config(project_dir / "configs" / "default.yaml")
    paths = resolve_paths(config, project_dir)
    seed = derive_seed(config.seeds.master_seed, "integration", "rep", 0)

    with RunTracker(
        paths.runs_dir,
        name="integration",
        config=config.model_dump(mode="json"),
        config_hash=config_hash(config),
        seed=seed,
        git=git_info(project_dir).to_dict(),
        environment=collect_environment(project_dir, include_all_packages=False),
    ) as run:
        synthetic = derive_rng(config.seeds.master_seed, "integration", "rep", 0).normal(size=10)
        summary_path = run.artifact_path("synthetic_summary.json")
        atomic_write_json(summary_path, {"n": 10, "values": synthetic.round(6).tolist()})
        run.log_artifact("synthetic_summary", summary_path)
        run.log_metrics({"synthetic_mean": float(np.mean(synthetic))})

    manifests = list_runs(paths.runs_dir)
    assert [m.status for m in manifests] == [RunStatus.COMPLETED]
    manifest = verify_run_artifacts(run.run_dir)
    assert manifest.seed == seed
    assert manifest.config_hash == config_hash(config)
    assert manifest.environment is not None
    assert "packages" in manifest.environment
    assert reconcile_stale_runs(paths.runs_dir) == []

    # Same config + same derived seed -> identical synthetic draw (determinism of the pipeline)
    again = derive_rng(config.seeds.master_seed, "integration", "rep", 0).normal(size=10)
    assert manifest.metrics["synthetic_mean"] == float(np.mean(again))
