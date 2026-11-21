# Risk Analysis

Status: PHASE 0 (planning). Likelihood (L) and Impact (I): High / Medium / Low. Estimates of runtimes are **unverified orders of magnitude** and will be replaced by pilot measurements.

## 1. Data leakage risks

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-L1 | Official test set used for tuning, selection or exploration. | M | H | Separate test embedding files; single guarded loader requiring a clean Git tree, committed final config and unlock token; append-only access ledger; source-scan unit test that no other module touches test paths. |
| R-L2 | Preprocessing (scaler) fit on data including the validation fold or test set. | M | H | All learned preprocessing inside sklearn `Pipeline`; unit test with a leakage-detecting transformer that fails if it sees validation rows during `fit`. |
| R-L3 | Different fold assignments across model families or seeds. | M | H | Folds generated once, persisted, hashed; every run records the fold hash; aggregation refuses mixed hashes. |
| R-L4 | MLP early stopping or GP OOB using validation-fold data. | L | H | Internal validation carved from the training partition only; test that asserts index disjointness. |
| R-L5 | Stale or mismatched embedding cache (rows misaligned with labels). | L | H | Cache manifest with index hash; row-order and label checks on every load. |
| R-L6 | Train↔test near-duplicates in CIFAKE (inherited from CIFAR-10) inflating test scores. | M | M | Exact duplicate detection in PHASE 2; report counts; sensitivity analysis on the de-duplicated test subset. Near-duplicate (perceptual hash) check optional. |
| R-L7 | Within-train near-duplicates spread across folds, inflating CV scores. | M | L | Report counts; optional group-aware folds as a sensitivity analysis if duplicates are frequent. |
| R-L8 | Checkpoint or GP structural choices informed by test results. | L | H | Checkpoint chosen in PHASE 0/3 before any results; structural GP pilot on training folds only; decisions committed before unlock. |
| R-L9 | Interim result inspection leading to iterative re-design ("garden of forking paths"). | M | M | Pre-registered configs in Git; all runs (including failed and discarded configurations) logged; deviations log. |

## 2. Computational feasibility

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-C1 | Embedding extraction too slow on CPU. ViT-B/16 ≈ 17.6 GFLOPs per 224×224 image → 120k images ≈ 2.1 PFLOPs. Rough estimate: GTX 1650 tens of minutes to ~1–2 h; CPU-only several hours. | L (GPU available) | M | GPU extraction; sharded, resumable; one-time cost; PHASE 3 throughput benchmark on 512 images before the full run. |
| R-C2 | GP runtime: each generation evaluates `population × mean_length` vectorised operations over ~80k rows. Rough estimate per run: minutes (small trees) to hours (bloated trees, zero parsimony). 150+ CV runs → potentially days. | H | H | Pilot on 1 fold to measure; configurable population/generations; `n_jobs` parallelism; warm-start checkpoints per generation for resumption; per-run wall-clock budget; if infeasible, documented row-subsampling (`max_samples` or a fixed stratified subsample), applied consistently and recorded as a deviation. |
| R-C3 | Exact RBF SVC on 80k × 768 is super-quadratic in samples; a grid × 5 folds may take days. | H | M | Feasibility pilot (5k–40k subsamples) → choose among full / subsample / linear / Nyström options (`experiment_protocol.md` §4.4); open decision for the team. |
| R-C4 | RF with fully grown trees on 80k × 768 is memory- and time-heavy. | M | M | `min_samples_leaf`/`max_depth` in grid; models not persisted; `n_jobs` limited by RAM. |
| R-C5 | Laptop thermal throttling, background load and power settings distort timing. | H | M | Log power state and CPU frequency where possible; repeat timing measurements; report medians; state the limitation; compare only within the same device. |
| R-C6 | Long experiments interrupted (sleep, updates, crashes). | H | M | Run-level status files, skip-completed / retry-failed orchestration, GP per-generation checkpoints, extraction shards. |

## 3. GP scalability

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-G1 | gplearn has no hard depth/size limit after initialisation → bloat, with zero parsimony, may grow trees to thousands of nodes, increasing time and memory. | H | H | Monitor `average_length` per generation; per-run time budget; hoist mutation; document bloat as a finding of the zero-penalty arm rather than a failure; if necessary a documented length cap via a thin wrapper (would deviate from vanilla gplearn and is recorded). |
| R-G2 | 768 terminals + constants: the search space is large; GP may find only weak expressions in the given budget. | M | M | This is a legitimate outcome (RR-4). Report fitness curves to show convergence status. Feature pre-selection is **not** used in the primary study (it would change the research question); could be an ablation done strictly inside training folds. |
| R-G3 | gplearn unmaintained; incompatible with current scikit-learn. | H | H | Version pinning and smoke test in PHASE 1; shim or DEAP fallback (`technical_decisions.md` §3). |
| R-G4 | Parallel GP (`n_jobs > 1`) not deterministic or memory-heavy (data copies per worker). | M | M | Determinism test; joblib memmapping of large arrays; limit workers; measure memory including children. |
| R-G5 | Final program chosen from the last generation by raw fitness on training data → may overfit; best-ever individual may be lost. | M | M | Documented as library behaviour; report train vs. validation gaps; optional OOB estimates; no silent modification. |

## 4. Memory limitations

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-M1 | 16 GB RAM, ~8 GB free in practice. Train embeddings: 307 MB (float32), 614 MB if converted to float64 by sklearn/gplearn validation. Multiple worker copies can exhaust RAM. | M | H | Keep float32 where libraries allow; joblib memmapping; configurable workers; `memory_guard_gb` pre-check; measure peaks in pilot. |
| R-M2 | 4 GB VRAM limits extraction batch size. | M | L | Automatic batch-size probe with OOM fallback; inference mode; fp32. |
| R-M3 | Memory measurement is misleading (parent RSS only, sampling misses spikes, process-lifetime peaks). | H | M | Fresh subprocess per measured fit; include children; combine sampled monitor with OS peak counters; report baseline and increment; define metrics precisely (`experiment_protocol.md` §8). |

## 5. Reproducibility risks

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-R1 | Floating-point non-determinism (GPU kernels, BLAS threading, batch-size dependence). | M | L | Single shared embedding cache; deterministic flags; record batch size and device; tolerance-based tests. |
| R-R2 | Dependency drift (new library versions change behaviour). | H | M | Lock file; per-run `pip freeze`; Python pinned. |
| R-R3 | Checkpoint revision changes upstream. | L | H | Pin commit hash; record weight file hash; offline mode after download. |
| R-R4 | Dataset version changes on Kaggle (re-uploads). | L | H | Record dataset version/identifier and full file hash list; index hash in every manifest. |
| R-R5 | Uncommitted code used for runs. | M | M | Dirty flag recorded; final test blocked on dirty tree; CV runs warn. |
| R-R6 | Platform differences Windows vs Linux (paths, multiprocessing, JPEG decoding). | M | L | `pathlib`, POSIX IDs, spawn-safe entry points; Pillow version recorded; pixel hashes in index detect decoding differences. |

## 6. Dataset bias and validity

| ID | Risk | L | I | Mitigation / disclosure |
|---|---|---|---|---|
| R-B1 | Shortcut learning: REAL and FAKE may differ in JPEG compression, colour statistics, or generation artefacts unrelated to "synthetic-ness" in general. | M | H | Descriptive per-class file statistics in PHASE 2; explicit limitation; no generalisation claims beyond CIFAKE. |
| R-B2 | Single generator (Stable Diffusion v1.4) and single resolution (32×32) → limited external validity. | H | M | Stated as scope limitation; cross-generator evaluation out of scope. |
| R-B3 | Upsampling 32→224 for ViT creates a strong domain shift; features may reflect interpolation behaviour. | H | M | Documented; applied identically to both classes and all models. |
| R-B4 | CIFAR-10 class distribution in REAL vs. SD prompts in FAKE may not match. | M | M | Report per-class label distribution only where metadata permits; limitation. |

## 7. Interpretation limitations

| ID | Risk | Mitigation |
|---|---|---|
| R-I1 | GP expressions over ViT embedding dimensions are *compact* but not semantically *interpretable* — embedding dimensions have no direct human meaning. | Use the term "compact symbolic expression"; any interpretability claims limited to size, feature sparsity and stability. |
| R-I2 | Node count is not equivalent to cognitive simplicity (introns, redundant subtrees). | Report raw and (labelled) simplified node counts; depth and feature count as additional measures. |
| R-I3 | Complexity of GP vs. baselines is not commensurable. | No common complexity axis; baseline size measures reported separately. |
| R-I4 | Five CV folds and a handful of seeds give limited statistical power; folds are dependent. | Descriptive emphasis; corrected tests; effect sizes; cautious wording. |
| R-I5 | Results depend on one checkpoint and one representation. | Stated limitation; possible future ablation. |

## 8. Top risks and immediate mitigations

1. **gplearn compatibility (R-G3)** → resolved first in PHASE 1 with a pinned, tested stack.
2. **GP and SVM compute budgets (R-C2, R-C3, R-G1)** → pilots in PHASES 4–5 before committing full grids.
3. **Test-set leakage (R-L1)** → guard + ledger implemented in PHASE 4, before any classifier is trained.
4. **Shortcut / dataset validity (R-B1, R-L6)** → descriptive checks in PHASE 2, disclosed in reports.
