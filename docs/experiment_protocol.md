# Experiment Protocol

Status: PHASE 0 (planning). Values marked **[to fix before run]** must be committed to configuration before the corresponding experiment starts. Values marked **[verify]** depend on facts to be checked in a later phase.

## 1. Dataset protocol

- **Dataset:** CIFAKE (Bird & Lotfi, 2023). REAL images derived from CIFAR-10; FAKE images generated with Stable Diffusion v1.4 (per the dataset's documentation **[verify]**).
- **Expected structure [verify]:** `train/{REAL,FAKE}` with 50,000 images each; `test/{REAL,FAKE}` with 10,000 each; 32×32 RGB. PHASE 2 verifies counts, sizes, modes and formats and stops on mismatch.
- **Label mapping:** `FAKE → 1` (positive class, detection target), `REAL → 0`. Defined in configuration, not inferred from folder order.
- **Official split preserved:** the official `train/` and `test/` partitions are never mixed.
- **Image identifiers:** `image_id = "<split>/<class>/<filename>"` (POSIX separators), plus file SHA-256 and decoded-pixel SHA-256.
- **Integrity checks:** corrupted files, duplicate detection within train and between train and test (exact, by pixel hash). Duplicates are **reported**, not silently removed. If train↔test duplicates exist, the final report states their count and includes a sensitivity analysis on the test subset without them.
- **Known dataset caveats to document:** CIFAR-10 is known to contain near-duplicates between its train and test sets (Barz & Denzler, "ciFAIR"); REAL and FAKE images may differ in compression/encoding history, which a classifier may exploit as a shortcut. PHASE 2 reports descriptive file-level statistics (file size, format) per class.

## 2. Feature protocol

- One frozen ViT-Base/16 checkpoint, pinned by revision (selection criteria in `technical_decisions.md` §4). Chosen **before** any classifier results are seen; not tuned.
- Images are upsampled from 32×32 to the checkpoint's input size (224×224) using the checkpoint processor's resampling method. This domain shift is documented as a limitation.
- Representation: final-layer-normalised CLS token (`last_hidden_state[:, 0, :]`), 768-d float32. The pooler output is **not** used (see risk R-F2).
- Inference in fp32, eval mode, no gradients. The same cache is used by all classifiers.

## 3. Cross-validation strategy

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=<fold_seed>)` over the 100,000 official training images only, stratified by label. **[to fix before run]** `fold_seed`.
- Folds are generated once, saved (`image_id → fold`) and hashed. All model families and all GP seeds use the same fold file.
- Each fold: training partition = 4 folds (~80,000 images), validation partition = 1 fold (~20,000 images).
- All learned preprocessing (e.g. `StandardScaler`) is part of the model pipeline and is fit on the training partition only.
- Models that need an internal validation set (MLP early stopping) carve it from the **training partition** of the current fold.
- Out-of-fold predictions are stored for every run.

## 4. Hyperparameter selection

### 4.1 Procedure

1. For each family, a search space and budget are pre-registered in `configs/search/*.yaml` and committed before execution.
2. Each candidate configuration is evaluated by 5-fold CV on the persisted folds.
3. Selection criterion: **mean CV ROC-AUC** (primary; threshold-independent), ties broken by mean CV accuracy, then by lower training time. **[to fix before run]** if a different primary criterion is preferred.
4. The selected configuration is refit on the full official training split for the final test.

### 4.2 Bias caveat

Using the same folds for selection and reporting makes the selected configuration's CV score optimistically biased. Full nested CV is computationally infeasible on the available hardware for GP and kernel SVM. Therefore:
- CV scores of selected configurations are reported as **model-selection scores** and labelled as such.
- The official test set provides the unbiased estimate of the selected configurations.
- If compute permits, a nested CV for the cheap baselines (RF, linear models) can be run as a sensitivity check (optional).

### 4.3 Search spaces (initial proposal, to be refined and fixed in PHASE 4/5)

| Family | Parameters | Proposed budget |
|---|---|---|
| MLP (sklearn `MLPClassifier`) | hidden layers {(256,), (512,), (256,128)}, `alpha` {1e-5, 1e-4, 1e-3}, `learning_rate_init` {1e-3, 3e-4}; Adam, early stopping (validation_fraction 0.1, n_iter_no_change 10) | ≤ 18 configs × 5 folds |
| Random Forest | `n_estimators` {300, 500}, `max_features` {"sqrt", 0.1}, `min_samples_leaf` {1, 5}, `max_depth` {None, 30} | ≤ 16 configs × 5 folds |
| SVM | kernel RBF: `C` {0.1, 1, 10}, `gamma` {"scale", 2 levels around it}; linear: `C` {0.01, 0.1, 1} | depends on feasibility pilot (§4.4) |
| GP | structural parameters fixed from a small pilot (§5.2); parsimony coefficient is the experimental factor (§5) | see §5 |

Budgets are documented in configurations as (number of configurations, folds, wall-clock) so that compute differences between families are visible.

### 4.4 SVM feasibility

Exact kernel SVC scales roughly quadratically to cubically in the number of samples; training on ~80,000 × 768 per fold for each grid point may be prohibitive on the target laptop. A PHASE 4 pilot measures RBF SVC fit time on stratified subsamples of the training partition (5k, 10k, 20k, 40k). Based on the measured scaling, one of the following is chosen and recorded in `docs/deviations.md`:
- (a) Exact RBF SVC on the full training partition (if feasible).
- (b) Exact RBF SVC trained on a fixed, stratified, seeded subsample of each training partition (subsample size documented), **plus** a linear SVM on the full partition.
- (c) Approximate RBF kernel (Nyström features + linear SVM) on the full partition.

This is an open decision for the research team (see `risk_analysis.md` R-C3).

## 5. Genetic Programming protocol

### 5.1 Implementation facts to verify (PHASE 5, by reading the installed source and by tests)

The following describe gplearn 0.4.x as understood at planning time; each will be verified against the installed version and recorded in `docs/gp_implementation_notes.md`:
- **Raw fitness** for `SymbolicClassifier` is the configured metric (default `'log loss'`) of the sigmoid-transformed program output on the in-bag samples.
- **Penalised fitness** = `raw_fitness − parsimony_coefficient × program_length × sign(metric)`, where `program_length` = number of nodes (functions + terminals). The penalty is applied **only during tournament selection**; it is not a literal "loss + λ·complexity" objective that the reported fitness reflects.
- **`parsimony_coefficient='auto'`** sets the coefficient each generation from the covariance between length and fitness divided by the variance of length (Poli & McPhee covariant parsimony).
- **Final program** is chosen as the best **raw** fitness in the **final generation** (no hall-of-fame across generations).
- **No hard limit** on depth or length after initialisation — bloat is controlled only by parsimony and hoist mutation.
- `max_samples < 1` enables OOB fitness estimates; default `1.0`.
- Seeds for each generation are drawn before parallel dispatch, so `n_jobs > 1` should be deterministic; `warm_start` is designed to reproduce a single long run. Both are tested.

### 5.2 Fixed GP structural configuration (initial proposal, fixed after pilot)

| Parameter | Proposed value |
|---|---|
| `population_size` | 1000 (pilot may reduce to 500 for feasibility) |
| `generations` | 30 (pilot) |
| `tournament_size` | 20 |
| `init_depth` | (2, 6) |
| `function_set` | add, sub, mul, div (protected), plus optionally neg, abs, max, min, sqrt, log **[to fix before run]** |
| `p_crossover / p_subtree / p_hoist / p_point` | 0.9 / 0.01 / 0.01 / 0.01 (library defaults; 0.07 reproduction) |
| `metric` | log loss |
| `transformer` | sigmoid |
| `max_samples` | 1.0 |
| `const_range` | (−1, 1) |
| Input scaling | `StandardScaler` fit on the training partition (so constants are on a comparable scale) |

The structural pilot uses **only the training split** (e.g., fold 0 with a small candidate set: population {500, 1000} × function set {basic, extended}) and is recorded as part of the search budget.

### 5.3 Parsimony sweep (RQ2) and repetitions (RQ3)

- Parsimony grid **[to fix before run]**: `{0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`; optional `'auto'` as an additional arm. `0` is the mandatory zero-penalty reference. Coefficients are interpreted relative to log-loss magnitude (≈0.693 for an uninformative classifier).
- Seeds: ≥ 5 independent seeds per parsimony value (target 10 if the pilot shows feasibility).
- Design: parsimony × seed × fold = 6 × 5 × 5 = **150 CV runs** (minimum). Seeds are derived as `derive_seed(master, "gp", parsimony, seed_index, fold)`.
- Per run recorded: all metrics on the validation fold, train-partition fitness, node count, depth, distinct features (list), per-generation history, train/inference time, peak memory, final expression.

### 5.4 Selecting "the" GP configuration for RQ1

For RQ1, one GP parsimony value is selected by the same rule as the baselines (mean CV ROC-AUC across folds and seeds). In addition, **all pre-registered parsimony arms** are evaluated on the test set at the final stage for RQ2 reporting — this is reporting, not selection, and the selection decision is committed before the test unlock.

## 6. Baseline fairness

All families:
- use the identical embedding cache (same `cache_id`) and identical fold file;
- have access to the same preprocessing options (standardisation inside the pipeline);
- are selected with the same criterion and a pre-registered budget;
- are refit on the full training split with the selected configuration for the final test;
- stochastic families (GP, MLP, RF) are refit with ≥ 5 seeds for the final test; deterministic SVM once.

Differences that cannot be equalised (GP is orders of magnitude more expensive per configuration; SVM may require subsampling) are **documented**, not hidden. Compute budgets are reported in configurations evaluated and in wall-clock time.

## 7. Final test procedure

1. All CV experiments complete; selected configurations and the final-test experiment config are committed.
2. The final-test config is hashed; the hash is the unlock token. The ledger records the unlock.
3. From a clean Git tree, each selected configuration is refit on all 100,000 training images (with the specified seeds) and evaluated **once** on the 20,000 test images.
4. Test predictions, metrics, timing and memory are stored under runs tagged `final_test`.
5. No configuration, threshold, or feature choice is changed after test results are seen. If a bug is discovered afterwards, the fix, the re-run, and both result sets are reported in `docs/deviations.md`.

## 8. Metrics

| Metric | Definition | Score used |
|---|---|---|
| Accuracy | (TP+TN)/N | hard predictions |
| Precision | TP/(TP+FP), positive = FAKE | hard predictions |
| Recall | TP/(TP+FN), positive = FAKE | hard predictions |
| F1 | harmonic mean of precision and recall | hard predictions |
| ROC-AUC | `roc_auc_score(y_true, score)` | GP/MLP/RF: P(FAKE); SVM: `decision_function` (no Platt scaling unless needed) |
| Confusion matrix | TP, FP, TN, FN | hard predictions |

- Hard predictions use a fixed threshold: 0.5 on probabilities, 0 on SVM decision function. No threshold tuning on the test set (and none on CV by default).
- Zero-division handling is explicit (`zero_division=0`, flagged in logs).
- **Training time:** wall-clock `perf_counter` around `pipeline.fit` (includes scaler fit), excluding data loading. Also CPU time (`process_time`) as a secondary measure.
- **Inference time:** wall-clock for predicting the full validation/test partition (batch), after one warm-up call, median of R repetitions **[to fix before run, e.g. R=5]**; reported as total and per-1,000 samples.
- **Feature extraction time:** reported separately per device; not included in classifier times.
- **Memory:** peak resident memory of the run process **plus its child processes** (sampled by a background monitor at a fixed interval, e.g. 50 ms, and cross-checked with OS peak counters: `peak_wset` on Windows, `ru_maxrss` on Linux); baseline RSS before fit recorded so that the increment can be reported. CUDA: `torch.cuda.max_memory_allocated` and `max_memory_reserved` (allocator-level, excluding CUDA context). System-wide memory is logged for context only and never reported as model memory.
- To isolate peak measurements, each measured fit runs in a fresh subprocess.

## 9. Complexity analysis

- **Node count:** `len(program)` (functions + terminals, including constants).
- **Depth:** maximum depth of the tree (root depth = 0 or 1, convention fixed in code and documented).
- **Distinct features:** number of unique `X_i` terminals; the list of indices is stored.
- **Display simplification:** SymPy simplification for readability only; complexity metrics are always computed on the evolved tree. Optionally a second "simplified node count" is reported and labelled as such.
- **Baselines** have no comparable symbolic complexity. For context only, their parameter/size measures (MLP weights, RF total nodes, SVM support vectors) are reported in a separate table; they are **not** placed on the same axis as GP node count.

## 10. Statistical analysis

### 10.1 Descriptive (always reported)

- Per family and configuration: mean ± SD (and min/max) of each metric across folds; for GP across folds × seeds, with the unit stated.
- Complexity: median and IQR (distributions are typically skewed).
- Run-to-run variability: SD across seeds within fold, and across folds within seed.

### 10.2 Inferential (only where the design supports it)

- **CV folds are not independent** (training sets overlap by 75%). A naive paired t-test over 5 folds is not used. If inferential comparison of CV scores is reported, use the corrected resampled / corrected repeated k-fold t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004), with its assumptions stated, and treat results as indicative.
- **Final test, model vs. model (single test set):** for each pair of final models, McNemar's test on paired hard predictions (accuracy) and a paired bootstrap over test images (10,000 resamples, seeded) for differences in accuracy, F1 and ROC-AUC with 95% CIs; DeLong's test for AUC as an alternative. For stochastic families with several seeds, tests are run per seed and summarised, or on seed-averaged scores — the choice is fixed before the test unlock.
- **GP seeds:** seeds are independent replications of the stochastic algorithm, but evaluated on the same data, so their spread measures algorithmic variability, not sampling variability of the data. Statements are worded accordingly.
- **Parsimony effect (RQ2):** Spearman correlation between parsimony coefficient and node count / AUC (descriptive); Friedman test across parsimony levels with blocks = (fold, seed) pairs, followed by Wilcoxon signed-rank post-hoc tests with Holm correction — with the caveat about fold dependence.
- **Feature stability (RQ3):** frequency of each embedding dimension across runs; mean pairwise Jaccard similarity of feature sets across seeds (within fold); optionally Kuncheva's index. Compared against a permutation baseline (random feature sets of matched size).
- **Multiple comparisons:** Holm–Bonferroni within each family of tests.
- **Effect sizes** are reported alongside p-values; no claim relies on a p-value alone.

### 10.3 Pareto analysis

- Objectives: minimise (1 − mean CV ROC-AUC) and minimise node count (also repeated with distinct-feature count).
- Points: individual GP runs (fold-averaged per seed × parsimony) and per-parsimony medians.
- Non-dominated sets are computed exactly; baselines are shown as horizontal reference lines (performance only), not as points on the complexity axis.
