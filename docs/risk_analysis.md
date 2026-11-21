# Risk Analysis

Status: PHASE 0 approved with decisions; updated after PHASE 1 (2026-11-21). Likelihood (L) and Impact (I): High / Medium / Low. Estimates of runtimes are **unverified orders of magnitude** and will be replaced by pilot measurements.

## 1. Data leakage risks

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-L1 | Official test set used for tuning, selection or exploration. | M | H | Separate test embedding files; single guarded loader requiring a clean Git tree, committed final config and unlock token; append-only access ledger; source-scan unit test that no other module touches test paths. |
| R-L2 | Preprocessing (scaler) fit on data including the validation fold or test set. | M | H | All learned preprocessing inside sklearn `Pipeline`; unit test with a leakage-detecting transformer that fails if it sees validation rows during `fit`. |
| R-L3 | Different fold assignments across model families or seeds. | M | H | Folds generated once, persisted, hashed; every run records the fold hash; aggregation refuses mixed hashes. |
| R-L4 | MLP early stopping or GP OOB using validation-fold data. | L | H | Internal validation carved from the training partition only; test that asserts index disjointness. |
| R-L5 | Stale or mismatched embedding cache (rows misaligned with labels). | L | H | Cache manifest with index hash; row-order and label checks on every load. |
| R-L6 | Train↔test near-duplicates in CIFAKE (inherited from CIFAR-10) inflating test scores. | M | M | Predefined integrity-only cross-split check in PHASE 2 that reports counts only. Duplicates are never silently removed; a de-duplicated sensitivity analysis is proposed separately and only with approval. |
| R-L6b | The dataset audit itself leaks test information (e.g. inspecting test statistics). | L | H | Exploratory audit on the training split only; the cross-split check is mechanical and count-only, with its procedure fixed before it runs. |
| R-L7 | Within-train near-duplicates spread across folds, inflating CV scores. | M | L | Report counts; optional group-aware folds as a sensitivity analysis if duplicates are frequent. |
| R-L8 | Checkpoint or GP structural choices informed by test results. | L | H | Checkpoint chosen in PHASE 0/3 before any results; structural GP pilot on training folds only; decisions committed before unlock. |
| R-L9 | Interim result inspection leading to iterative re-design ("garden of forking paths"). | M | M | Pre-registered configs in Git; all runs (including failed and discarded configurations) logged; deviations log. |

## 2. Computational feasibility

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-C1 | Embedding extraction too slow on CPU. ViT-B/16 ≈ 17.6 GFLOPs per 224×224 image → 120k images ≈ 2.1 PFLOPs. Rough estimate: GTX 1650 tens of minutes to ~1–2 h; CPU-only several hours. | L (GPU available) | M | GPU extraction; sharded, resumable; one-time cost; PHASE 3 throughput benchmark on 512 images before the full run. |
| R-C2 | GP runtime: each generation evaluates `population × mean_length` vectorised operations over ~80k rows. Rough estimate per run: minutes (small trees) to hours (bloated trees, zero parsimony). A full parsimony × seed × fold matrix may take days. | H | H | No total run count is committed. Feasibility pilots measure time per generation, memory, bloat and scaling first; the main matrix is frozen afterwards and any reduction needs approval. Configurable population/generations; `n_jobs` parallelism (determinism verified for 1 vs 2); `warm_start` per-generation checkpoints (verified equivalent); per-run wall-clock budget; any row-subsampling is a documented, approved deviation. |
| R-C3 | Exact RBF SVC on 80k × 768 is super-quadratic in samples; a grid × 5 folds may take days. | H | M | **Decided:** the linear SVM on full data is the primary SVM baseline. RBF is only a controlled feasibility assessment; Nyström is optional. Data size is labelled on every result. |
| R-C4 | RF with fully grown trees on 80k × 768 is memory- and time-heavy. | M | M | `min_samples_leaf`/`max_depth` in grid; models not persisted; `n_jobs` limited by RAM. |
| R-C5 | Laptop thermal throttling, background load and power settings distort timing. | H | M | Log power state and CPU frequency where possible; repeat timing measurements; report medians; state the limitation; compare only within the same device. |
| R-C6 | Long experiments interrupted (sleep, updates, crashes). | H | M | Run-level status files, skip-completed / retry-failed orchestration, GP per-generation checkpoints, extraction shards. |

## 3. GP scalability

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-G1 | gplearn has no hard depth/size limit after initialisation (**confirmed** in PHASE 1: no such parameter exists). With zero parsimony, bloat may grow trees to thousands of nodes, increasing time and memory. | H | H | Monitor `average_length` per generation; per-run time budget; hoist mutation; document bloat as a finding of the zero-penalty arm rather than a failure; any length cap via a wrapper deviates from vanilla gplearn and needs approval. |
| R-G2 | 768 terminals + constants: the search space is large; GP may find only weak expressions in the given budget. | M | M | This is a legitimate outcome (RR-4). Report fitness curves to show convergence status. Feature pre-selection is **not** used in the primary study (it would change the research question); could be an ablation done strictly inside training folds. |
| R-G3 | gplearn incompatible with current scikit-learn. | L (was H) | H | **Mitigated in PHASE 1:** gplearn 0.4.3 works with scikit-learn 1.9.1 / NumPy 2.5.5 (33 smoke tests). Residual: gplearn imports a private scikit-learn helper and has a single maintainer. Exact pins; smoke suite required before any upgrade. |
| R-G3b | vitgp depends on gplearn **private** API (`_program`, `_programs`, `raw_fitness_`, `fitness_`, `_Function`, `_fitness_map`) to extract programs and per-individual fitness. | M | M | Isolated in `vitgp/gp/inspect.py`; `gplearn==0.4.3` pinned exactly; covered by tests that fail on API change. |
| R-G4 | Parallel GP (`n_jobs > 1`) not deterministic or memory-heavy (data copies per worker). | L / M | M | Determinism **verified** for n_jobs 1 vs 2 on Windows (source: seeds drawn before dispatch). Memory still to be measured in pilots (joblib memmapping, workers' RSS). `n_jobs=1` stays the reproducibility reference. |
| R-G5 | Final program chosen from the last generation by raw training fitness (**confirmed**) → may overfit; a better earlier individual may be lost; parsimony does not influence the final choice directly. | M | M | Documented library behaviour; report train vs. validation gaps; no silent modification. |
| R-G6 | **NaN selection hazard (observed):** overflow in unprotected `mul/add/sub` can yield inf / NaN; NaN log loss would be selected by gplearn's `np.argmin` in tournaments and final selection. | L | H | **Approved (PHASE 1 review): critical research-integrity risk.** Explicit NaN/Inf detection with fail-closed behaviour (a run with non-finite raw fitness in any generation or in the final program is marked failed/invalid, never silently reported) must be implemented before GP experiments (PHASE 5). No custom fitness wrapper without a separate design review and approval. |
| R-G7 | **`parsimony_coefficient='auto'` misbehaves for minimised metrics (observed):** it roughly doubles the length–fitness covariance and can reward length. | — | M | **Excluded from the main experimental design (approved).** |
| R-G8 | Assuming that larger parsimony coefficients always yield smaller final expressions. | M | M | Treated as an empirical question (RQ2); final selection ignores the penalty, so the relation is not guaranteed. |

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

## 6b. Data-engineering risks (PHASE 2)

| ID | Risk | L | I | Mitigation / status |
|---|---|---|---|---|
| R-D1 | **Dataset access blocked:** no Kaggle credentials or archive on the reference machine (observed 2026-11-21). | H (current) | H | Acquisition stops with instructions (exit 6); manual archive import supported. Real-data acceptance criteria remain open until acquisition. |
| R-D2 | pHash candidate near-duplicates include false positives, especially for low-texture images (observed on synthetic data). | H | M | Reported as candidates only; visual review of training-only previews; pre-registered threshold not tuned. |
| R-D3 | Class-specific compression/colour differences act as shortcuts (e.g. JPEG quality). | M | H | Training-only audit quantifies univariate separability (AUC); findings disclosed; no method change without approval. |
| R-D4 | Cross-split exact/near overlap in CIFAKE (inherited from CIFAR-10). | M | M | Frozen count-only integrity procedure; overlap escalated (exit 7); split unchanged. |
| R-D5 | Duplicate groups spanning CV folds inflate CV estimates. | M | M | Spanning groups reported in the fold manifest; group-aware sensitivity analysis only as a separate proposal. |
| R-D6 | Filesystem effects (antivirus scanning, 120k small files) slow I/O on Windows. | M | L | Measured per step; bounded parallelism available (`n_jobs`). |
| R-D7 | Pillow/libjpeg version changes alter decoded pixels (pixel hashes, pHash). | L | M | Versions pinned and recorded per run; file SHA-256 is version-independent. |

## 6c. Feature-extraction risks (PHASE 3)

| ID | Risk | Status / mitigation |
|---|---|---|
| R-F1 | CUDA build newer than the driver's reported CUDA version | works by measurement (minor-version compatibility); a driver downgrade or another GPU must be re-checked with `vitgp features check` |
| R-F2 | Non-bitwise differences across batch size / device | measured (≤ 1.7e-5); cache identity includes device and batch size; no cross-device equivalence claimed |
| R-F3 | Transformers API drift (v5 restructured ViTModel, processor backends) | exact version pinned; representation verified by hooks and real-checkpoint tests |
| R-F4 | 32→224 upsampling domain shift | documented limitation (also R-B3) |
| R-F5 | Restricted test cache misuse in later phases | guard + ledger + source-scan tests; purposes limited to feature_extraction |
| R-F6 | Memory-mapped files are locked on Windows while open | release memmaps before modifying/deleting caches |

## 6d. GP risks observed in PHASE 5

| ID | Risk | Status / mitigation |
|---|---|---|
| R-P1 | Log-loss landscape collapse to 1-node programs with unit-scale inputs (observed at every parsimony value) | diagnosed (sigmoid saturation); input scale 0.1 proposed, needs approval |
| R-P2 | Bloat at low parsimony raises cost ~2× and makes runtimes seed-dependent | measured multipliers; per-unit stop condition (3× estimate) |
| R-P3 | Pilot-informed GP settings (tournament 3, input scale) introduce mild optimistic bias in CV | documented; locked test set is the unbiased estimate |
| R-P4 | GP may be under-optimised at laptop budgets (pilot val ROC-AUC 0.85-0.88 vs baselines 0.97-0.99) | budget stated explicitly; Scenario A offers a stronger search |
| R-P5 | Inf program outputs pass fitness checks (finite clipped loss) | final program outputs checked; opt-in population audit + acceptance criterion (`docs/protocol.md` §8) |
| R-P6 | Selection variability across GP seeds not estimated (Scenario C) | stated limitation; Scenario A would estimate it at ~6x cost |
| R-P7 | Laptop thermal throttling / crashes during ~50-125 h of runs | unit-level atomic checkpoints, resumable sessions, stop conditions (`docs/protocol.md` §9) |

## 7. Interpretation limitations

| ID | Risk | Mitigation |
|---|---|---|
| R-I1 | GP expressions over ViT embedding dimensions are *compact* but not semantically *interpretable* — embedding dimensions have no direct human meaning. | Use "symbolic inspectability" / "compact symbolic expression"; never claim semantic or causal interpretability; claims limited to size, feature sparsity and stability. |
| R-I2 | Node count is not equivalent to cognitive simplicity (introns, redundant subtrees). | Report raw and (labelled) simplified node counts; depth and feature count as additional measures. |
| R-I3 | Complexity of GP vs. baselines is not commensurable. | No common complexity axis; baseline size measures reported separately. |
| R-I4 | Five CV folds and a handful of seeds give limited statistical power; folds are dependent. | Descriptive emphasis; corrected tests; effect sizes; cautious wording. |
| R-I5 | Results depend on one checkpoint and one representation. | Stated limitation; possible future ablation. |

## 8. Top risks and immediate mitigations

1. **gplearn compatibility (R-G3)** → resolved in PHASE 1 with a pinned, tested stack; residual private-API risk (R-G3b).
2. **GP and SVM compute budgets (R-C2, R-C3, R-G1)** → linear SVM primary; GP feasibility pilots before freezing the main matrix.
3. **GP selection hazards (R-G6, R-G7)** → fail-closed NaN/Inf detection before GP experiments; `'auto'` excluded (approved).
4. **Test-set leakage (R-L1)** → guard + ledger implemented in PHASE 4, before any classifier is trained.
5. **Shortcut / dataset validity (R-B1, R-L6)** → training-only audit and integrity-only cross-split check in PHASE 2, disclosed in reports.

## Revision history

- 2026-11-21 (PHASE 3): feature-extraction risks R-F1..R-F6.

- 2026-11-21 (PHASE 2): R-G6 fail-closed requirement and R-G7 exclusion approved; data risks R-D1..R-D7 added.

- 2026-11-21: Updated after PHASE 0 approval and PHASE 1 findings (R-G3 mitigated; added R-L6b, R-G3b, R-G6, R-G7, R-G8; R-C2/R-C3 aligned with experiment categories and linear SVM decision).
