# Implementation Roadmap

Status: PHASE 0 complete pending approval. Each phase requires explicit approval before it starts.

## Phase dependency graph

```mermaid
flowchart LR
    P0[P0 Planning] --> P1[P1 Repo, packaging, CI]
    P1 --> P2[P2 Dataset + folds]
    P2 --> P3[P3 ViT embeddings]
    P3 --> P4[P4 Baselines + CV + test guard]
    P3 --> P5[P5 GP + parsimony]
    P4 --> P5
    P4 --> P6[P6 Orchestration + profiling]
    P5 --> P6
    P6 --> P7[P7 Analysis + final test + reports]
```

P5 depends on P4 because it reuses the CV runner, metrics, tracking and test guard. Profiling utilities are introduced minimally in P4 and hardened in P6.

---

## PHASE 0 — Requirements and architecture

**Deliverables:** `docs/requirements.md`, `architecture.md`, `experiment_protocol.md`, `technical_decisions.md`, `risk_analysis.md`, `implementation_roadmap.md`, root `README.md`.

**Acceptance criteria:**
- [x] All six documents and README exist and cover the requested sections.
- [x] Hardware inspected and documented; assumptions and verification steps listed.
- [x] No dataset, weights, training or experiments; no code placeholders.
- [ ] Open decisions (below) answered or explicitly deferred by the research team.

---

## PHASE 1 — Repository, packaging, configuration, tooling, CI

**Deliverables:**
- `git init`, `.gitignore` (data/, artifacts/, .venv/, caches, `*.npy`, `*.pkl`), `.gitattributes` (line endings).
- `pyproject.toml` (Python `>=3.12,<3.13` initially), dependency groups: core, `extract` (torch, transformers), `dev`; `requirements-lock.txt`.
- `src/vitgp/` skeleton with **implemented** foundation modules only: `config` (pydantic schemas + YAML loader + config hash), `utils.seeding`, `utils.hashing`, `utils.io` (atomic writes), `utils.paths`, `utils.logging`, `profiling.environment` (environment snapshot), `tracking.run` (run directory, manifest, status lifecycle).
- `cli.py` with `vitgp env` (print environment report) and `vitgp config validate`.
- Compatibility smoke test: gplearn `SymbolicClassifier` fit/predict on toy data with the pinned scikit-learn; determinism test (same seed → same program).
- Ruff config, pytest config, GitHub Actions CI (Ubuntu + Windows, Python 3.12; lint + unit + smoke; no dataset, no GPU, CPU torch not installed in CI unless needed).
- `docs/setup.md` (venv creation, CPU vs CUDA torch installation on Windows/Linux).

**Acceptance criteria:**
- `pip install -e .[dev]` works on Windows from a clean venv; `ruff check` and `ruff format --check` pass; `pytest` passes locally and in CI.
- gplearn + scikit-learn + NumPy combination pinned and proven by the smoke test (or a documented fallback chosen).
- Invalid configs fail with clear errors; config hash stable across platforms.
- `RunTracker` creates a run directory with manifest (commit, dirty flag, config, seed, env) and marks `failed` on exceptions.

**Required tests:** config validation (valid/invalid), config hash stability, seed derivation determinism and independence, hashing of arrays/JSON, atomic write behaviour, RunTracker success/failure lifecycle, gplearn smoke + determinism.

---

## PHASE 2 — Dataset acquisition, validation, splits

**Deliverables:** `data.acquire` (Kaggle API optional + manual placement verification), `data.validate`, `data.index`, `data.duplicates`, `data.folds`; CLI `vitgp data verify|index|folds`; `docs/dataset.md` with the **observed** structure and statistics.

**Acceptance criteria:**
- Actual counts per split × class, image size/mode/format reported; mismatches with expectations abort.
- Label mapping explicit (FAKE = 1); index has unique `image_id`s; index hash recorded.
- Folds: 5 folds, stratified (class ratio per fold within ±1 image of exact), train rows only, deterministic for a given seed, persisted with hash.
- Duplicate report (within train, train↔test) and per-class file statistics produced.

**Required tests:** synthetic image tree fixture (generated in tests) for validation pass/fail cases, corrupt file detection, label mapping independence from folder order, fold stratification/disjointness/coverage/determinism, test rows never in folds, duplicate detection on planted duplicates.

**Bottleneck:** hashing and decoding 120k small images — minutes.

---

## PHASE 3 — Frozen ViT feature extraction

**Deliverables:** `features.vit`, `features.extract`, `features.cache`; CLI `vitgp extract --split train|test`; checkpoint revision pinned in config; `docs/embeddings.md` with verified preprocessing and output specification.

**Acceptance criteria:**
- Processor parameters and output shapes verified programmatically and recorded.
- No gradients; parameter checksum unchanged after extraction.
- Interrupted extraction resumes without recomputing completed shards (tested by simulated interruption).
- Train and test caches separate, row-aligned with the index; manifest complete; integrity verification passes.
- Throughput benchmark (images/s) on CPU and CUDA recorded; repeated-run determinism and CPU-vs-CUDA differences quantified.

**Required tests:** with a tiny randomly initialised ViT config (no download) in CI: shape, eval-mode/no-grad, shard resume, manifest and integrity failure cases (tampered file, misaligned IDs, NaN), split separation. Real-checkpoint test marked `@pytest.mark.requires_weights`, skipped in CI.

**Bottleneck:** one-time extraction of 120k images (GPU estimate tens of minutes to ~2 h; CPU several hours).

---

## PHASE 4 — Baselines, cross-validation, metrics, test guard

**Deliverables:** `evaluation.metrics`, `evaluation.cv`, `evaluation.search`, `evaluation.test_guard`, `models` (registry + MLP/RF/SVM pipelines), basic `profiling.timing`/`profiling.memory`; SVM feasibility pilot report; pre-registered search configs committed; CLI `vitgp cv --family mlp|rf|svm`.

**Acceptance criteria:**
- Metrics match scikit-learn reference values on fixed inputs; positive class = FAKE.
- Pipelines fit preprocessing on training partitions only (leakage test passes).
- All families use the same fold hash and cache id (verified in manifests).
- Test guard blocks access without unlock; ledger written; no other module references test paths.
- SVM option (full / subsample / linear / Nyström) chosen from pilot data and recorded in `docs/deviations.md`.
- CV runs for all baselines complete with per-fold metrics, timings, memory, OOF predictions.

**Required tests:** metric unit tests (including degenerate cases), leakage sentinel transformer, CV runner on synthetic data, search selection logic and tie-breaking, test-guard refusal paths, timing/memory monitor sanity tests.

**Bottleneck:** SVM (potentially hours–days without subsampling), RF memory.

---

## PHASE 5 — GP classifier, parsimony experiments, complexity analysis

**Deliverables:** `models.gp` pipeline, `gp.complexity`, `gp.expression`, `gp.history`; `docs/gp_implementation_notes.md` (verified fitness/parsimony behaviour of the installed gplearn); structural pilot report; pre-registered parsimony grid and seeds; CLI `vitgp gp-sweep`.

**Acceptance criteria:**
- Fitness and parsimony behaviour documented from the installed source and confirmed by tests (e.g., penalised vs. raw fitness, final selection rule, `'auto'` formula).
- Complexity metrics correct on hand-constructed programs.
- Same seed → identical program and metrics; `n_jobs` 1 vs N identical; warm-start equivalence verified or its absence documented.
- Pilot measures runtime and memory per run for each parsimony arm; full design (≥ 5 seeds × all parsimony values × 5 folds) is feasible within the agreed budget, or a documented reduction is approved.
- Per-generation history and final expressions saved for every run.

**Required tests:** complexity on known trees (node count, depth, distinct features), expression export round-trip, determinism, parsimony = 0 reference runs, history extraction, tiny end-to-end GP CV on synthetic data.

**Bottleneck:** the dominant cost of the project — 150+ GP runs (estimate: tens of hours to several days on 4 cores; to be measured).

---

## PHASE 6 — Orchestration, repeated seeds, profiling, result tracking

**Deliverables:** experiment orchestrator (expand experiment config → list of run specs → execute with skip-completed/retry-failed); subprocess isolation for measured fits; hardened memory monitor (children, OS peak counters, CUDA); results index and aggregation; resource guards.

**Acceptance criteria:**
- Killing the orchestrator mid-run and restarting completes the remaining runs without duplicating completed ones.
- Every run directory contains all RPR-1 provenance fields (validated by a schema test).
- Memory measurements distinguish baseline vs. peak, process vs. children; CUDA metrics when applicable.
- Aggregated tables rebuildable from run directories alone.

**Required tests:** orchestrator resume with simulated failures, run-spec expansion determinism, manifest schema validation, aggregation from fixture run directories.

---

## PHASE 7 — Statistical analysis, final test, reports

**Deliverables:** `analysis` module (aggregation, descriptive stats, corrected tests, McNemar/bootstrap, Friedman/Wilcoxon + Holm, Pareto, feature stability, plots); final-test execution under the guard; `docs/results.md` generated from data; `docs/reproduction.md`; `docs/deviations.md` finalised.

**Acceptance criteria:**
- Final test executed once per selected configuration from a clean committed state; ledger shows a single unlock (or documented, justified additional unlocks).
- All figures/tables regenerated by one command from stored results; every number traceable to run IDs.
- CV and test results reported separately; descriptive vs. inferential statements separated; limitations section covers risks R-B*, R-I*.
- RQ1–RQ3 each answered with explicit reference to the evidence, including null/negative findings.

**Required tests:** statistical functions against known reference values (scipy/R-verified examples), Pareto front on synthetic points, Jaccard/stability on constructed sets, plot generation smoke tests.

---

## Estimated computational bottlenecks (to be replaced by measured values)

| Stage | Estimate | Main driver | Mitigation |
|---|---|---|---|
| Dataset indexing | minutes | decoding/hashing 120k files | one-time |
| ViT extraction | ~0.5–2 h GPU; several h CPU | 17.6 GFLOPs/image | one-time, resumable |
| MLP CV search | ~1–5 h | 18 configs × 5 folds on CPU | early stopping |
| RF CV search | ~1–6 h | 16 configs × 5 folds, deep trees | depth/leaf limits |
| SVM CV search | hours to days | kernel SVM scaling | pilot + documented option |
| GP parsimony sweep | tens of hours to days | 150+ runs, bloat at low parsimony | pilot, parallelism, budgets, checkpointing |
| Final refits + test | similar to one CV fold per run × seeds | GP and SVM | — |

## Open decisions for the research team (before or during PHASE 1–3)

1. Primary ViT checkpoint: `google/vit-base-patch16-224` (recommended) vs. `-in21k`.
2. SVM strategy if exact RBF SVC is infeasible (full / subsample / linear / Nyström).
3. Primary selection metric (ROC-AUC recommended) and GP function set.
4. Number of GP seeds (5 minimum, 10 if feasible) and total compute budget (wall-clock days acceptable).
5. Dataset acquisition route (Kaggle API credentials vs. manual download).
6. Package name (`vitgp` proposed) and whether CI uses GitHub Actions.
