# Requirements

Project: **Evolutionary Symbolic Classification of Vision Transformer Embeddings for Synthetic Image Detection: Accuracy–Complexity Trade-offs**

Status: PHASE 0 approved with decisions (2026-11-21). PHASE 1 infrastructure implemented
(configuration, seeding, hashing, atomic I/O, logging, environment report, run tracking, CLI).
Requirements of later phases are not implemented yet.

Requirement IDs are stable and are referenced by `implementation_roadmap.md` acceptance criteria.
Priority: **M** = mandatory, **S** = should, **C** = could.

---

## 1. Research requirements

| ID | Requirement | Priority |
|---|---|---|
| RR-1 | The system must produce evidence to answer **RQ1**: how GP compares with MLP, Random Forest and SVM when all models use identical frozen ViT embeddings. | M |
| RR-2 | The system must produce evidence to answer **RQ2**: how parsimony pressure affects predictive performance and expression complexity. A zero-penalty reference (`parsimony_coefficient = 0`) is mandatory. | M |
| RR-3 | The system must produce evidence to answer **RQ3**: run-to-run stability of GP performance, expression complexity and selected embedding dimensions across independent seeds (≥ 5 seeds where feasible). | M |
| RR-4 | The methodology must not presuppose that GP outperforms the baselines. Analyses and reports must support null or negative findings. | M |
| RR-5 | The search spaces, search budgets, seeds and parsimony grid must be fixed in configuration files **before** the corresponding experiments run (pre-registration in Git). | M |
| RR-6 | Cross-validation results and final test results must be produced, stored and reported separately and labelled as such. | M |
| RR-7 | Descriptive statistics and inferential claims must be clearly separated. Inferential tests must match the dependence structure of the observations (see `experiment_protocol.md` §9). | M |
| RR-8 | No experimental result, table, plot or numerical conclusion may be fabricated or hand-edited. Every reported number must trace back to a stored run artifact. | M |
| RR-9 | Computational cost (training time, inference time, memory) must be reported per model family together with the hardware/software conditions under which it was measured. | M |
| RR-10 | Any deviation from this protocol (e.g. subsampling for SVM feasibility) must be documented in a deviations log (`docs/deviations.md`, created when first needed) with justification. | M |
| RR-11 | Experiments are organised into three categories: **smoke tests** (correctness, tiny), **computational feasibility pilots** (measure runtime, memory, bloat, scaling), and **main research experiments**. The main experiment matrix, resource budget, search spaces and stopping criteria are frozen in Git before main experiments begin; they are never defined using official test results. | M |
| RR-12 | Any reduction of the originally planned scope (folds, seeds, parsimony arms, data size) must be justified with pilot measurements and explicitly approved. No fixed total number of GP runs is committed before pilots. | M |
| RR-13 | Raw evolutionary fitness, parsimony-adjusted fitness, the final-individual selection rule, and external CV ROC-AUC are distinct quantities and must be reported and named separately. | M |
| RR-14 | Symbolic inspectability (expression size, depth, feature count) must not be presented as semantic or causal interpretability. | M |

## 2. Functional requirements

### 2.1 Dataset (PHASE 2)

| ID | Requirement | Priority |
|---|---|---|
| FR-D1 | Acquire the official CIFAKE Kaggle dataset (`birdy654/cifake-real-and-ai-generated-synthetic-images`) via the Kaggle API, with manual download as a fallback, into a configurable project-relative directory. Record the dataset version and the archive SHA-256. Kaggle credentials are never stored in Git, configuration (including examples), manifests or logs. No silent substitution with another dataset. | M |
| FR-D2 | Verify the actual on-disk structure: split folders, class folders, file counts per split × class, image dimensions, colour mode and file format. Fail loudly on mismatch with configured expectations (expected: 50,000/50,000 train, 10,000/10,000 test, 32×32 RGB). | M |
| FR-D3 | Define the label mapping explicitly in configuration (`FAKE = 1` as the positive/detection class, `REAL = 0`), independent of filesystem sort order. | M |
| FR-D4 | Build a dataset index (one row per image): stable `image_id`, relative path, split, label, file SHA-256, decoded-pixel hash, width, height, mode. | M |
| FR-D5 | **Training-only dataset audit**: exact and near-duplicates, image dimensions, file formats, compression-related characteristics, basic colour/intensity statistics, corrupted files. Mechanical integrity checks are kept separate from exploratory analysis. Duplicates are reported, never silently removed from the primary benchmark; any sensitivity analysis is proposed separately. | M |
| FR-D5b | **Cross-split integrity check** (train ↔ test duplicates) follows a predefined, integrity-only procedure that reports counts only and exposes no test-derived patterns usable for optimisation. | M |
| FR-D6 | Generate stratified 5-fold assignments **once** over the official training split, persist them (`image_id → fold`), and record their hash. All model families must load this same file. | M |
| FR-D7 | Detect corrupted / unreadable images and report them; the policy (exclude + log vs. abort) is configurable, default abort. | M |

### 2.2 Feature extraction (PHASE 3)

| ID | Requirement | Priority |
|---|---|---|
| FR-F1 | Extract embeddings with the frozen, pretrained checkpoint `google/vit-base-patch16-224`, pinned by an immutable revision (commit hash) before extraction. Neither the classification head nor the pooler output is used. No additional checkpoints in the primary experiment. | M |
| FR-F2 | Use the checkpoint's own preprocessing (resize, rescale, normalisation), verified programmatically against the checkpoint's processor config. | M |
| FR-F3 | Produce exactly one 768-dimensional vector per image; the representation (e.g. final-layer-normalised CLS token) is configured and documented. Shape is asserted. | M |
| FR-F4 | Inference in `eval()` mode under `torch.inference_mode()`; no parameter receives gradients; parameter checksum before and after extraction must match. | M |
| FR-F5 | Support CPU and CUDA, configurable batch size and number of DataLoader workers. | M |
| FR-F6 | Write embeddings in shards with completion markers so that an interrupted extraction resumes without recomputing completed shards. | M |
| FR-F7 | Store training and test embeddings in separate files, each aligned row-by-row with an index of `image_id`, label and split. | M |
| FR-F8 | Write a cache manifest (checkpoint id/revision, preprocessing, representation, dtype, device, batch size, library versions, dataset index hash, per-file SHA-256). | M |
| FR-F9 | Verify cache integrity (hashes, shapes, finite values, alignment with the dataset index) before any downstream use. | M |

### 2.3 Models (PHASES 4–5)

| ID | Requirement | Priority |
|---|---|---|
| FR-M1 | Implement four model families behind a common interface: GP (`gplearn.genetic.SymbolicClassifier`, subject to compatibility verification), MLP, Random Forest, SVM. | M |
| FR-M2 | Each model is an sklearn-compatible `Pipeline` (preprocessing + estimator) so that all learned preprocessing is fit inside the training partition only. | M |
| FR-M3 | GP must expose configuration for population size, generations, tournament size, function set, crossover/mutation probabilities, seed and parsimony coefficient. Evolutionary fitness: binary log loss (the only metric gplearn's classifier supports, verified). Initial function set: `("add","sub","mul","div","abs","neg")`; additional operators require documented justification. | M |
| FR-M4 | GP must record per-generation progress (average/best length, average/best raw fitness, OOB fitness when applicable, generation time). | M |
| FR-M5 | GP must export the final expression (string form, serialised tree, and an optional SymPy-simplified display form). | M |
| FR-M6 | GP complexity metrics: node count, depth, number of distinct embedding dimensions used, list of those dimensions. GP configurations are compared by GP-specific Pareto analysis. | M |
| FR-M6b | Cross-family comparison uses only commensurable quantities: predictive performance, training time, inference latency, inference throughput, peak memory, serialised model size. GP node count is never equated with MLP parameters, SVM support vectors or RF node counts. | M |
| FR-M7 | Primary SVM baseline: a **linear SVM** (`LinearSVC` or another justified linear implementation) with feature scaling, configurable regularisation, trained on full training partitions; ROC-AUC from the decision function without probability calibration. RBF SVM is a controlled feasibility assessment in PHASE 4; Nyström approximation + linear classifier is an optional nonlinear baseline. Models trained on different amounts of data are clearly distinguished in all reports. | M |
| FR-M8 | MLP must use an internal validation split (carved from the training partition) for early stopping. | M |
| FR-M9 | Every model must provide a continuous score for ROC-AUC (probability or decision function) and hard predictions at a fixed, documented threshold. | M |

### 2.4 Evaluation and experiments (PHASES 4–6)

| ID | Requirement | Priority |
|---|---|---|
| FR-E1 | Metrics: ROC-AUC (primary CV model-selection metric), F1, accuracy, precision, recall (positive class = FAKE), and confusion matrix. Single implementation shared by all models. | M |
| FR-E2 | Stratified 5-fold CV using the persisted fold file. | M |
| FR-E3 | Configurable hyperparameter search (grid or seeded random search) with a declared budget per model family. | M |
| FR-E4 | Separate timing of: feature extraction, classifier training, classifier inference. | M |
| FR-E5 | Memory measurement: peak process RSS / peak working set of the run process **including child processes**, and, when CUDA is used, PyTorch peak allocated / reserved memory. | M |
| FR-E6 | A test-set guard: test embeddings can only be loaded through an explicit final-evaluation entry point that requires a locked, committed configuration and records every access in a ledger. | M |
| FR-E7 | Each run persists its results atomically and has a status (`running`, `completed`, `failed`); an orchestrator can skip completed runs and retry failed ones. | M |
| FR-E8 | Command-line entry points for every pipeline stage (no notebooks required for any result). | M |

### 2.5 Analysis (PHASE 7)

| ID | Requirement | Priority |
|---|---|---|
| FR-A1 | Aggregation of run results into tidy tables (one row per run × fold). | M |
| FR-A2 | Mean ± SD (and median/IQR for complexity) over repeated observations, with the unit of repetition stated. | M |
| FR-A3 | Performance-vs-complexity plots, parsimony sensitivity plots, runtime and memory comparisons. | M |
| FR-A4 | Pareto front of predictive performance vs. expression complexity over GP runs. | M |
| FR-A5 | Feature-selection stability analysis (frequency of each dimension, pairwise Jaccard similarity across seeds). | M |
| FR-A6 | Statistical tests as defined in `experiment_protocol.md` §9, with multiple-comparison correction. | M |
| FR-A7 | Figures and tables are regenerated from stored results by a single command. | M |

## 3. Non-functional requirements

| ID | Requirement | Priority |
|---|---|---|
| NFR-1 | Python package with `src/` layout, `pyproject.toml`, type hints on public functions. | M |
| NFR-2 | Supported Python version pinned (recommended 3.12, see `technical_decisions.md`). | M |
| NFR-3 | Runs on Windows 10/11 and Linux. No hardcoded absolute paths; all paths come from configuration or are relative to a configurable project root. | M |
| NFR-4 | Structured logging (stdlib `logging`, JSON-lines file handler per run + human-readable console). | M |
| NFR-5 | Centralised, validated configuration (YAML + typed schema); invalid configurations fail before any computation. | M |
| NFR-6 | Explicit exception handling: domain-specific exception types, no bare `except`, no silently swallowed errors. | M |
| NFR-7 | Ruff for linting and formatting; Pytest for tests; CI runs lint + unit + small integration tests without the dataset or a GPU. | M |
| NFR-8 | Datasets, model weights, embedding caches and generated results are never committed to Git by default (`.gitignore`). | M |
| NFR-9 | Minimal dependencies: no web UI, no cloud services, no database server, no heavyweight orchestration framework. | M |
| NFR-10 | Resource limits (threads, workers, batch size, device, memory guard) are configurable to fit the available hardware. | M |
| NFR-11 | No placeholder implementations that appear complete. Unimplemented functionality raises `NotImplementedError` with a reference to the phase that will implement it. | M |
| NFR-12 | Tests are deterministic and fast (unit + smoke suite < 2 minutes on a laptop CPU). | S |

## 4. Reproducibility requirements

| ID | Requirement | Priority |
|---|---|---|
| RPR-1 | Every run records: unique run ID, Git commit hash and dirty flag, full resolved configuration, seeds, dataset index hash, fold file hash, ViT checkpoint id and revision, embedding cache manifest hash, model family and hyperparameters, dependency versions, hardware information, start/end timestamps, metrics, runtime and memory measurements, artifact paths, status. | M |
| RPR-2 | All randomness derives from a configured master seed through a documented derivation scheme (`numpy.random.SeedSequence` keyed by experiment, model, fold and repetition). | M |
| RPR-3 | Fold assignments, embedding caches and dataset indices are content-addressed (SHA-256) and the hashes are checked on load. | M |
| RPR-4 | Dependencies are pinned in a lock file committed to Git; the installed environment is snapshotted per run. | M |
| RPR-5 | Re-running a completed run with the same configuration, code and environment reproduces identical metrics on CPU (bit-identical where the libraries permit; otherwise within a documented tolerance). | M |
| RPR-6 | Final test evaluation is executed only from a clean Git working tree whose configuration has been committed before the test unlock. | M |
| RPR-7 | A reproduction guide (`docs/reproduction.md`, PHASE 7) lists the exact commands from raw data to final figures. | M |
| RPR-8 | Bitwise reproducibility is claimed only where demonstrated (same machine, same environment). Cross-platform or cross-version equality is not promised. | M |

## 5. Implementation status (PHASE 1)

| Requirement | Status |
|---|---|
| NFR-1..NFR-8, NFR-10, NFR-11 | Implemented and tested (package, config, logging, exceptions, Ruff/Pytest/CI config, `.gitignore`, resource limits). |
| RPR-2 (seed scheme), RPR-3 (hash utilities), RPR-4 (constraints file + environment snapshot) | Implemented and tested. |
| RPR-1 (run provenance) | `RunTracker` records the PHASE 1 fields; dataset, fold, checkpoint and cache identities are added in PHASES 2–3. |
| FR-D1..FR-D7, FR-D5b | Implemented and tested on synthetic fixtures (PHASE 2); **not yet executed on the official dataset** (no access). |
| RPR-1 dataset/fold identity | Implemented: archive SHA-256 dataset id, index/fold manifests, external artifact references in runs. |
| FR-F1..FR-F9 | Implemented and executed on the official dataset (PHASE 3, `docs/features.md`). |
| FR-M1, FR-M2, FR-M7–M9, FR-E1–E5, FR-E7, FR-E8 | Implemented for baselines (PHASE 4, `docs/evaluation.md`); main matrix not yet run. |
| FR-M3–M6 (GP) | Implemented and piloted (PHASE 5, `docs/gp.md`); main experiments not run. |
| FR-E6 (final test guard), FR-A | Not implemented (PHASES 6–7). |

## Revision history

- 2026-11-21 (PHASE 2): implementation status updated for data requirements.

- 2026-11-21: PHASE 0 approval decisions incorporated (checkpoint, linear SVM primary, log-loss fitness, function set, ROC-AUC selection, experiment categories, Kaggle acquisition, training-only audit, complexity interpretation). Added RR-11..14, FR-D5b, FR-M6b, RPR-8.
