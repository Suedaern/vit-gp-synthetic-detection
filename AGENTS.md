# AGENTS.md — Project Rules

Binding rules for anyone (human or AI agent) working in this repository.

Project: *Evolutionary Symbolic Classification of Vision Transformer Embeddings for Synthetic
Image Detection: Accuracy–Complexity Trade-offs*. Python package: `vitgp` (`src/vitgp`).

## 1. Phase boundaries (most important rule)

- Work is organised into PHASES 0–7 (`docs/implementation_roadmap.md`).
- **Never start the next phase without explicit approval from the project owner.** Finishing a
  phase means stopping and reporting, not continuing.
- Current status: PHASES 0-7 complete. Final evaluation done once (ledger 9 entries; final manifest
  `docs/protocol/final_eval_manifest_final_eval_v1.json`). No further experiments. PHASE 8 (paper)
  not approved.
- Each phase ends with a report in **Turkish** covering: files changed, decisions, test, coverage
  and lint results, Git commits, risks, an acceptance checklist, and a PASSED / PARTIAL / BLOCKED status.
- Do not create modules, stubs or placeholders for future phases. Unimplemented functionality
  must not appear complete.

## 2. Research integrity

- **Official CIFAKE test split:** isolated until final evaluation. Never use it for tuning, feature
  selection, model selection, exploratory analysis, or defining budgets or stopping criteria.
- Stratified 5-fold CV only within the official training split; identical fold assignments for
  all model families; learned preprocessing fit only on training partitions.
- Never fabricate, hand-edit or "estimate" results, tables or plots. Every reported number must
  trace back to a stored run.
- Do not assume GP outperforms baselines. Report null and negative findings.
- Experiment categories: **smoke tests → feasibility pilots → main experiments**. The main experiment
  matrix, budgets, search spaces and stopping criteria are frozen (committed) before main
  experiments start. Any scope reduction must be justified and approved.
- Methodological deviations go in `docs/deviations.md` (create it when first needed).
- Do not silently change the methodology, swap the SVM implementation, subsample training data,
  remove duplicates from the benchmark, or add ViT checkpoints or GP operators.
- Keep distinct: raw evolutionary fitness, parsimony-adjusted fitness, the final-individual selection
  rule, and external CV ROC-AUC (`docs/compatibility_report.md` §4.7).
- Symbolic *inspectability* is not semantic or causal *interpretability*. Never equate GP node count
  with MLP parameters, SVM support vectors or RF node counts.

## 3. Approved technical decisions (see docs/technical_decisions.md)

- Python 3.12, project-local `.venv`, never global installs.
- ViT: `google/vit-base-patch16-224`, revision pinned before extraction; final normalised CLS token
  (768-d); no pooler, no classification head; frozen; eval mode; no gradients.
- GP: `gplearn==0.4.3` `SymbolicClassifier`; fitness = log loss; function set
  `("add","sub","mul","div","abs","neg")`; `n_jobs=1` is the reproducibility reference.
- Primary model-selection metric: CV ROC-AUC. Also report F1, accuracy, precision, recall and the
  confusion matrix.
- SVM: linear SVM (full data) is primary; RBF feasibility and Nyström are optional PHASE 4 studies.
- Dataset: official Kaggle CIFAKE (`birdy654/cifake-real-and-ai-generated-synthetic-images`).
- `parsimony_coefficient="auto"` is excluded from the main design (observed covariance
  amplification for log loss).
- Non-finite GP fitness (NaN/Inf) is a critical research-integrity risk: detection with
  fail-closed behaviour must exist before any GP experiment. No custom fitness wrapper without a
  separate design review and approval.
- No remote repository, push or pull request.

### GP rules (PHASE 5)

- Use only `vitgp.gp.estimator.MonitoredSymbolicClassifier` (fail-closed per-generation
  monitoring); never plain `SymbolicClassifier` for experiments. No `"auto"` parsimony, no
  custom fitness, no gplearn modification. `FAILED_NONFINITE` units are failures, never results.
- `input_scale` is a diagnostic option (default 1.0); its use in main experiments needs approval.
- `grid_evaluation` outer scores are descriptive only and must never be used for selection.
- `audit_rows` (population audit) is diagnostic only (enabled in Scenario C); a clean audit is not
  proof of finite outputs, and review flags never delete or alter a result.

### Final evaluation rules (PHASE 7)

- Only `vitgp final train | freeze | evaluate | report`. The test split is opened only by
  `vitgp.final.evaluate` with purpose `final_evaluation`, after the final-evaluation manifest is
  frozen and committed; every access is ledgered.
- Files listed in the Scenario C freeze manifest (incl. `docs/deviations.md`, `docs/protocol.md`) are
  never edited; PHASE 7 clarifications live in `docs/final_evaluation.md`.
- The final evaluation runs once; existing predictions block any re-run. Never change models,
  thresholds or configurations after seeing test results; never select a GP seed on test results.

### Protocol rules (PHASE 6A)

- The frozen main matrix is `configs/scenarios/scenario_c_v1.yaml` + `docs/protocol.md`; every file in
  the freeze manifest is hash-checked before main runs. Changing one requires a deviation, approval
  and a new scenario version with its own freeze. Never edit or overwrite a freeze manifest.
- Main experiments run only via `vitgp eval stage` / `vitgp eval run` from a clean tree.
- No setting may be changed on the basis of outer-fold scores (including sweep scores) after the freeze.
- Failure policy (`vitgp.evaluation.policy`): never substitute a seed; one controlled retry for
  `FAILED_NONFINITE`; blocking vs non-blocking events as in `docs/protocol.md` §8.
- Sweep results count as seed replicates only through a verified seed-study reuse.

### Evaluation rules (PHASE 4)

- Classifier development uses training embeddings only (`vitgp.evaluation`); the evaluation and
  profiling packages must never reference restricted resources (source-scan test).
- Nested CV: tune on inner folds drawn from the outer training partition; report only outer
  scores as estimates. Pilot (`kind: pilot`) results are never research evidence.
- Main experiments run only from a clean Git tree and only after explicit approval.
- GP non-finite fitness: fail-closed, implemented and tested (`docs/gp.md` §3).

### Evaluation protocols (approved after PHASE 2)

- Protocol A (official split, original folds) is primary. Protocol B (378 exact overlaps excluded
  from the test set) is final-evaluation-only sensitivity; never used for selection. Protocol C
  (group-aware folds) is a CV sensitivity analysis; it never replaces the original folds.
- The 378 overlaps are a documented limitation, not a known amount of performance inflation.

### Feature rules (PHASE 3)

- Embeddings come only from the pinned checkpoint `google/vit-base-patch16-224@3f49326e`, CLS after
  the final LayerNorm, FP32, frozen. No mixed precision, fine-tuning, pooler or head.
- Test embeddings live under `restricted/` and are opened only via the guard; never use them for
  training, tuning, scaling, PCA, feature selection or metrics before final evaluation.
- Never fall back silently between CUDA and CPU; never change the extraction configuration of an
  existing cache (a different configuration yields a different cache id).

### Data rules (PHASE 2)

- Acquisition only via the explicit `vitgp data acquire`; never overwrite or re-download verified data.
- The official test index is read only through `vitgp.data.restricted.load_test_index` with an
  approved purpose (per resource: test_index, test_embeddings, protocol_b_mask); every access is ledgered (`artifacts/ledger/test_access.jsonl`). Adding a
  purpose requires phase approval.
- Audits use the training split only; cross-split checks report aggregate counts only.
- Dataset artifacts are immutable (manifest-verified); delete deliberately to recompute.
- Never remove duplicates or change the official split; propose sensitivity analyses separately.

## 4. What must not happen without approval

- Downloading CIFAKE (PHASE 2 only) or pretrained weights (PHASE 3 only).
- Training models or running expensive experiments outside the approved phase.
- Modifying third-party library source, or migrating from gplearn (e.g. to DEAP).
- Creating a Git remote, pushing, opening pull requests, or merging.
- Adding cloud services, web interfaces, databases or heavyweight infrastructure.

## 5. Engineering rules

- `src/` layout, type hints on public functions, explicit domain exceptions (`vitgp.errors`),
  no bare `except`, no silently swallowed errors.
- Configuration: `configs/*.yaml` validated by Pydantic (`extra="forbid"`, strict). Paths are
  project-relative POSIX strings; no machine-specific absolute paths in committed files.
- **No credentials** in Git, configs, examples, manifests or logs (Kaggle keys, tokens). Environment
  reports use an allow-list of variables.
- Randomness: derive every seed with `vitgp.utils.seeding.derive_seed(master_seed, *names)`
  (scheme `vitgp-seedseq-v1`). Never use unseeded randomness.
- Write files with `vitgp.utils.fileio.atomic_write_*`. Track runs with `vitgp.tracking.RunTracker`;
  never overwrite completed run artifacts.
- Resources: conservative defaults (`n_jobs=1`, `blas_threads=1`). Never use all cores automatically.
  Raise limits only from measured usage. Avoid nested parallelism.
- Large artifacts (data, weights, embeddings, models, results) are never committed (`.gitignore`).

## 6. Tests and quality gates (all must pass before committing)

```bash
python -m pip check
ruff check .
ruff format --check .
python -m pytest --cov --cov-report=term-missing     # coverage must stay >= 90 %
```

- Tests use temporary directories and synthetic data only. No dataset, weights, GPU or network.
- New functionality needs unit tests, including failure paths. Bugs need regression tests.
- Any change to numpy / scikit-learn / joblib / gplearn requires `pytest -m smoke` and an updated
  `docs/compatibility_report.md`.
- Never claim CI passed unless the workflow actually ran remotely.

## 7. Git

- Local commits only, with clear messages (`type: summary`, e.g. `feat:`, `fix:`, `docs:`,
  `test:`, `build:`, `ci:`).
- Do not rewrite published history. Do not commit `.venv/`, data or artifacts.

## 8. Key documents

`docs/requirements.md`, `docs/architecture.md`, `docs/experiment_protocol.md`,
`docs/technical_decisions.md`, `docs/risk_analysis.md`, `docs/implementation_roadmap.md`,
`docs/compatibility_report.md`, `docs/setup.md`, `docs/protocol.md`, `docs/deviations.md`. Keep them consistent with the code.
