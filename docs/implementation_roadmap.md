# Implementation Roadmap

Status: PHASES 0-7 complete (2026-11-24): 220/220 main units, single frozen final evaluation.
PHASE 8 (paper) requires explicit approval.

Experiment categories used throughout: **smoke tests → computational feasibility pilots → main
research experiments** (main matrix frozen after pilots; see `experiment_protocol.md` §0).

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
- [x] Open decisions answered by the project owner (2026-11-21): checkpoint, SVM strategy, GP fitness/function set, selection metric, budget categories, dataset acquisition.

---

## PHASE 1 — Repository, packaging, configuration, tooling, CI  *(implemented, awaiting review)*

**Delivered:**
- Git repository (local only), `.gitignore`, `.gitattributes` (LF normalisation).
- `pyproject.toml` (Python `>=3.12,<3.13`; core + `dev` extras; torch/transformers deferred to PHASE 3); `requirements/constraints-py312.txt` (tested exact versions).
- `src/vitgp/`: `config` (Pydantic schema, safe YAML loader with duplicate-key rejection, deterministic hash, path resolution), `utils.seeding`, `utils.hashing`, `utils.fileio` (atomic writes), `utils.log`, `utils.git`, `utils.environment`, `utils.resources`, `tracking` (manifest schema, `RunTracker`, integrity verification, stale-run reconciliation), `gp.inspect` (pulled forward from PHASE 5 because the compatibility gate needs program complexity extraction), `errors`, `cli`.
- CLI: `vitgp --help`, `vitgp env`, `vitgp config validate`.
- gplearn compatibility gate (`tests/smoke/test_gplearn_compat.py`) and `docs/compatibility_report.md`.
- Ruff + pytest + coverage configuration; GitHub Actions workflow (Ubuntu + Windows, Python 3.12).
- `docs/setup.md`, `AGENTS.md` (+ `CLAUDE.md` pointer).

**Acceptance criteria:**
- `pip install -e .[dev]` works on Windows from a clean venv; `ruff check` and `ruff format --check` pass; `pytest` passes locally and in CI.
- gplearn + scikit-learn + NumPy combination pinned and proven by the smoke test (or a documented fallback chosen).
- Invalid configs fail with clear errors; config hash stable across platforms.
- `RunTracker` creates a run directory with manifest (commit, dirty flag, config, seed, env) and marks `failed` on exceptions.

**Required tests:** config validation (valid/invalid), config hash stability, seed derivation determinism and independence, hashing of arrays/JSON, atomic write behaviour, RunTracker success/failure lifecycle, gplearn smoke + determinism.

---

## PHASE 2 — Dataset acquisition, validation, splits  *(executed on real data; review pending)*

**Delivered:** `src/vitgp/data/` (layout, archive, acquire, discovery, images, validation, index,
restricted, neardup, audit, integrity, folds, manifest, commands); `vitgp data acquire|status|validate|
index|audit|integrity|folds|verify`; config schema v2; synthetic-fixture tests; `docs/dataset.md`.
**Done:** official dataset acquired and processed (`docs/dataset.md` §12).
**Open:** owner review of 378 exact train/test duplicates (escalated).

**Deliverables:** `data.acquire` (official Kaggle dataset `birdy654/cifake-real-and-ai-generated-synthetic-images` via Kaggle API, manual download fallback, dataset version + archive SHA-256 recorded, credentials never stored), `data.validate` (mechanical split-integrity checks), `data.index`, `data.audit` (training-only exploratory audit: exact/near-duplicates, dimensions, formats, compression characteristics, colour/intensity statistics, corrupt files), `data.integrity` (predefined count-only train↔test duplicate check), `data.folds`; CLI `vitgp data acquire|verify|index|audit|folds`; `docs/dataset.md` with the **observed** structure and statistics.

**Acceptance criteria:**
- Actual counts per split × class, image size/mode/format reported; mismatches with expectations abort.
- Label mapping explicit (FAKE = 1); index has unique `image_id`s; index hash recorded.
- Folds: 5 folds, stratified (class ratio per fold within ±1 image of exact), train rows only, deterministic for a given seed, persisted with hash.
- Training-only audit report and count-only cross-split integrity report produced; no duplicate removed from the benchmark; no test statistics computed beyond the integrity counts.
- No credentials appear in any file, manifest or log (tested).

**Required tests:** synthetic image tree fixture (generated in tests) for validation pass/fail cases, corrupt file detection, label mapping independence from folder order, fold stratification/disjointness/coverage/determinism, test rows never in folds, duplicate detection on planted duplicates, archive checksum verification, credential redaction, acquisition without network (mocked API / manual path).

**Bottleneck:** hashing and decoding 120k small images — minutes.

---

## PHASE 3 — Frozen ViT feature extraction  *(completed, awaiting review)*

**Delivered:** `src/vitgp/features/` (checkpoint, model, cache, commands), PyTorch 2.14.1+cu126 and
Transformers 5.24.0, pinned checkpoint `3f49326e`, verified CLS-after-LayerNorm representation,
batch size 32 from benchmark, train (100,000 × 768) and restricted test (20,000 × 768) caches,
Protocol C group folds, restricted Protocol B mask (`docs/features.md`).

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

## PHASE 4 — Baselines, cross-validation, metrics, test guard  *(framework + pilots done)*

**Delivered:** `src/vitgp/evaluation/` (metrics, models, search, splits, nested, experiment, worker,
commands), `src/vitgp/profiling/`, pilot and proposed main configurations, `docs/evaluation.md`.
The test guard for final evaluation is deferred to PHASE 7 (no test access in PHASE 4).

**Deliverables:** `evaluation.metrics`, `evaluation.cv`, `evaluation.search`, `evaluation.test_guard`, `models` (registry + MLP/RF/linear-SVM pipelines), basic `profiling.timing`/`profiling.memory`; RBF SVM controlled feasibility assessment (and optional Nyström baseline) report; pre-registered search configs committed; CLI `vitgp cv --family mlp|rf|svm`.

**Acceptance criteria:**
- Metrics match scikit-learn reference values on fixed inputs; positive class = FAKE.
- Pipelines fit preprocessing on training partitions only (leakage test passes).
- All families use the same fold hash and cache id (verified in manifests).
- Test guard blocks access without unlock; ledger written; no other module references test paths.
- Linear SVM (full data) implemented as the primary SVM baseline with ROC-AUC from the decision function; RBF feasibility measured; any optional nonlinear SVM variant labelled with its training-set size.
- CV runs for all baselines complete with per-fold metrics, timings, memory, OOF predictions.

**Required tests:** metric unit tests (including degenerate cases), leakage sentinel transformer, CV runner on synthetic data, search selection logic and tie-breaking, test-guard refusal paths, timing/memory monitor sanity tests.

**Bottleneck:** SVM (potentially hours–days without subsampling), RF memory.

---

## PHASE 5 — GP classifier, parsimony experiments, complexity analysis  *(implemented + pilots)*

**Delivered:** `vitgp.gp.estimator` (fail-closed GP), `gp` family, `grid_evaluation` and
`seed_study` modes, GP pilots S1-S6, proposals for Scenario A/B, seed study and untuned RBF
(`docs/gp.md`).

**Deliverables:** `models.gp` pipeline, `gp.expression`, `gp.history` (complexity extraction already exists in `gp.inspect`); smoke tests on small real data; computational feasibility pilots (runtime, memory, bloat, scaling per parsimony arm); frozen main experiment matrix, budget and stopping criteria; CLI `vitgp gp-sweep`.

**Acceptance criteria:**
- Fitness/parsimony semantics already verified in PHASE 1 (`docs/compatibility_report.md`) remain valid (smoke suite green).
- Non-finite raw fitness is detected and recorded per generation and for the final program.
- Raw fitness, parsimony-adjusted fitness, final selection criterion and external CV ROC-AUC are stored separately.
- Pilots measure runtime, peak memory, program bloat and scaling; the main matrix (target ≥ 5 seeds × parsimony arms × 5 folds) is frozen in Git before main runs, or a justified reduction is approved.
- Per-generation history and final expressions saved for every run; generation-level checkpointing via `warm_start`.

**Required tests:** complexity on known trees (node count, depth, distinct features), expression export round-trip, determinism, parsimony = 0 reference runs, history extraction, tiny end-to-end GP CV on synthetic data.

**Bottleneck:** the dominant cost of the project — 150+ GP runs (estimate: tens of hours to several days on 4 cores; to be measured).

---

## PHASE 6 — Orchestration, repeated seeds, profiling, result tracking

**PHASE 6A delivered (protocol finalization, nothing executed):** Scenario C configs, scenario and
estimate files, `vitgp eval matrix` / `vitgp eval freeze-check`, GP population audit (opt-in),
pre-registration `docs/protocol.md`, `docs/deviations.md`.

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
| Linear SVM CV search | minutes to ~1 h (estimate) | liblinear on 80k × 768 | small C grid |
| RBF SVM feasibility assessment | bounded by design (subsamples) | kernel SVM scaling | controlled pilot only |
| GP parsimony sweep | tens of hours to days (unmeasured) | matrix size (not yet fixed), bloat at low parsimony | pilots first, parallelism, budgets, checkpointing |
| Final refits + test | similar to one CV fold per run × seeds | GP and SVM | — |

## Decisions taken (2026-11-21)

1. ViT checkpoint: `google/vit-base-patch16-224`.
2. SVM: linear SVM primary (full data); RBF feasibility assessment; optional Nyström.
3. Selection metric: CV ROC-AUC; GP fitness: log loss; function set `add, sub, mul, div, abs, neg`.
4. Budget: 5-fold CV, ≥ 5 GP seeds target; smoke → pilots → frozen main matrix; reductions need approval.
5. Dataset: official Kaggle CIFAKE via Kaggle API with manual fallback.
6. Package name `vitgp`; CI via GitHub Actions (workflow present; not executed remotely).

## Open questions

0. (PHASE 2) Dataset access: Kaggle credentials or a manually downloaded archive are needed.

1. DECIDED (excluded). Former question: whether `parsimony_coefficient='auto'` should be included as an extra arm despite the observed behaviour for minimised metrics (`compatibility_report.md` §4.4). Default: excluded.
2. DECIDED (fail-closed detection before GP experiments; no wrapper without design review). Former question: mitigation of the NaN-selection hazard (`compatibility_report.md` §4.10): monitoring only (default) or a custom fitness wrapper (method change).
3. DECIDED (no remote repository). Former question: whether to create a remote repository so that CI can actually run.

## Revision history

- 2026-11-24 (PHASE 7): final selection/refit, frozen single test evaluation, Protocol B, publication artifacts.

- 2026-11-21 (PHASE 6A review): corrections (verified seed-study reuse, audit, failure policy), freeze, stages.
- 2026-11-21 (PHASE 6A): protocol finalization; Scenario C proposed.

- 2026-11-21 (PHASE 5): GP implemented; collapse finding; Scenario A/B proposal.

- 2026-11-21 (PHASE 4): evaluation framework, pilots and Stage C proposal.

- 2026-11-21 (PHASE 3): PHASE 3 completed; protocols A/B/C added.

- 2026-11-21 (PHASE 2): PHASE 1 decisions recorded; PHASE 2 implemented, real-data execution pending.

- 2026-11-21: Decisions recorded; PHASE 1 marked implemented; PHASES 2, 4, 5 updated to the approved methodology (Kaggle acquisition, audit split, linear SVM, experiment categories, NaN monitoring).
