# Experiment Protocol

Status: PHASE 0 approved with decisions (2026-11-21); GP semantics verified in PHASE 1
(`docs/compatibility_report.md`). Values marked **[to fix before run]** must be committed to
configuration before the corresponding experiment starts. Values marked **[verify]** depend on
facts to be checked in a later phase. No experiment has been run.

## 0. Experiment categories

| Category | Purpose | Data | Results usable as research evidence? |
|---|---|---|---|
| **Smoke tests** | Correctness of code paths, tiny sizes | synthetic or a few hundred training images | No |
| **Computational feasibility pilots** | Measure runtime, peak memory, program bloat and scaling (e.g. vs. population, generations, rows) | training split only (single fold or subsamples) | No (feasibility only; reported in an appendix) |
| **Main research experiments** | Answer RQ1–RQ3 | full protocol below | Yes |

The main experiment matrix (models, parsimony arms, seeds, folds), resource budget, search spaces and
stopping criteria are **frozen in Git before main experiments start**, based on pilot measurements
and never on official test results. A target of stratified 5-fold CV and ≥ 5 independent GP seeds is
maintained; any reduction is justified with pilot data and requires explicit approval.

## 1. Dataset protocol

Implementation details, procedures and artifact layout: `docs/dataset.md` (PHASE 2).

- **Dataset:** CIFAKE (Bird & Lotfi, 2023), official Kaggle release
  `https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images`.
  REAL images derived from CIFAR-10; FAKE images generated with Stable Diffusion v1.4 (per the
  dataset's documentation **[verify]**).
- **Acquisition (PHASE 2):** Kaggle API or manual download (fallback) into a configured
  project-relative directory; the dataset version and archive SHA-256 are recorded; file integrity
  and the official split structure are validated. Kaggle credentials never enter Git, configuration,
  manifests or logs.
- **Expected structure [verify]:** `train/{REAL,FAKE}` with 50,000 images each; `test/{REAL,FAKE}` with 10,000 each; 32×32 RGB. PHASE 2 verifies counts, sizes, modes and formats and stops on mismatch.
- **Label mapping:** `FAKE → 1` (positive class, detection target), `REAL → 0`. Defined in configuration, not inferred from folder order.
- **Official split preserved:** the official `train/` and `test/` partitions are never mixed.
- **Image identifiers:** `image_id = "<split>/<class>/<filename>"` (POSIX separators), plus file SHA-256 and decoded-pixel SHA-256.
- **Mechanical split-integrity checks (PHASE 2):** file counts per split × class, readability /
  corruption, image dimensions and mode, file formats, unique identifiers, label mapping. These are
  pass/fail checks against configured expectations.
- **Cross-split duplicate check (integrity-only procedure, fixed in advance):** exact duplicates
  between train and test are detected by decoded-pixel hash (near-duplicates by a perceptual hash
  with a pre-registered threshold, if adopted). Only **counts** are reported. No per-image test
  information, test statistics or test-derived patterns are inspected or used for any modelling
  decision.
- **Training-only exploratory audit (shortcut/bias assessment):** on the training split only —
  exact and near-duplicates, dimensions, file-format distribution, compression-related
  characteristics (e.g. file size, JPEG quantisation tables where applicable), basic colour and
  intensity statistics per class. This is descriptive analysis, reported separately from the
  integrity checks.
- **Duplicates are never silently removed** from the primary benchmark; the official test split is
  preserved. If a sensitivity analysis (e.g. excluding cross-split duplicates) appears necessary it
  is proposed separately and requires approval.
- **Known dataset caveats to document:** CIFAR-10 contains near-duplicates between its train and
  test sets (Barz & Denzler, "ciFAIR"); REAL and FAKE images may differ in compression/encoding
  history, which a classifier may exploit as a shortcut.

## 2. Feature protocol

- Approved checkpoint: **`google/vit-base-patch16-224`**, pinned to an exact revision before
  extraction (selection criteria in `technical_decisions.md` §4). Chosen **before** any classifier
  results are seen; not tuned; no additional checkpoints in the primary experiment. Classification
  head and pooler are not used; the encoder is fully frozen. Assumptions are verified
  experimentally in PHASE 3.
- Images are upsampled from 32×32 to the checkpoint's input size (224×224) using the checkpoint processor's resampling method. This domain shift is documented as a limitation.
- Representation: final-layer-normalised CLS token (`last_hidden_state[:, 0, :]`), 768-d float32. The pooler output is **not** used (see risk R-F2).
- Inference in fp32, eval mode, no gradients. The same cache is used by all classifiers.

## 2b. Evaluation protocols (approved after PHASE 2)

The 378 exact train/test duplicates are a **documented benchmark limitation**, not evidence that
the dataset is leakage-free, and not a known percentage of performance inflation. No CIFAKE image
is deleted, moved, relabelled or modified.

| Protocol | Definition | Role |
|---|---|---|
| **A — Official CIFAKE** | official 100,000 / 20,000 split, original stratified 5-fold CV | **primary benchmark** |
| **B — Exact-overlap-excluded test** | final evaluation repeated on the 19,622 test images remaining after excluding the 378 exact matches (file or pixel SHA-256) | sensitivity analysis, final evaluation only |
| **C — Group-aware CV** | stratified group 5-fold CV over the training split; exact-duplicate groups (pixel SHA-256) kept in one validation fold | CV sensitivity analysis, compared with Protocol A folds |

Rules:
- Protocol B results are never used for model selection. The exclusion mask is a restricted
  artifact written in PHASE 3 with provenance and ledgered access. It cannot be read before final
  evaluation and never reaches training or CV code. No test predictions are created before final
  evaluation.
- Protocol C does not replace the original folds. Both fold artifacts are versioned and hashed.
  Grouping uses verified exact duplicates only, never unverified pHash candidates.
- Reports always label results as Protocol A, B or C. Protocol A is the primary analysis.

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
3. Selection criterion (approved): **mean CV ROC-AUC** (threshold-independent), ties broken by mean CV accuracy, then by lower training time.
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
| Linear SVM (primary, full data) | `LinearSVC`, `C` {0.001, 0.01, 0.1, 1}, standardised inputs, `dual` chosen per scikit-learn guidance for n_samples ≫ n_features | ≤ 4 configs × 5 folds |
| RBF SVM / Nyström (optional) | see §4.4 | only after the feasibility assessment |
| GP | structural parameters fixed from a small pilot (§5.2); parsimony coefficient is the experimental factor (§5) | see §5 |

Budgets are documented in configurations as (number of configurations, folds, wall-clock) so that compute differences between families are visible.

### 4.4 SVM strategy (approved)

- **Primary SVM baseline: linear SVM on the full training partitions** (`LinearSVC`, or another
  linear implementation if justified and documented). ROC-AUC is computed from the decision
  function without probability calibration.
- **RBF SVM: controlled feasibility assessment in PHASE 4.** Fit time and peak memory of exact RBF
  `SVC` are measured on stratified, seeded subsamples of one training partition (e.g. 5k, 10k, 20k,
  40k) to estimate scaling. No RBF model enters the main comparison unless approved after this
  assessment.
- **Optional nonlinear baseline:** Nyström kernel approximation + linear classifier on full
  training partitions, if the assessment suggests it is informative.
- No silent substitution of SVM implementations and no reduced training data without recording the
  methodological consequences in `docs/deviations.md`. Models trained on different amounts of data
  are labelled with their training-set size in every table and figure.

## 5. Genetic Programming protocol

### 5.1 Verified implementation facts (gplearn 0.4.3, PHASE 1)

Verified from the installed source and by automated tests; full evidence with line references in
`docs/compatibility_report.md` §4.

- **Raw fitness:** binary log loss (clipped at 1e-15) of `sigmoid(program(X))` on the in-bag rows
  (all training rows when `max_samples=1.0`). Log loss is the only metric the classifier accepts.
  It is **minimised** (`sign = −1`).
- **Parsimony-adjusted fitness:** `raw − c · node_count · sign` = **raw log loss + c · node_count**.
  It is used **only for tournament selection**; it is not what gplearn reports as fitness.
- **Final individual:** the program with the lowest **raw** training log loss in the **final
  generation** (no hall of fame over generations; parsimony and validation data play no role).
- **External evaluation:** CV ROC-AUC is computed by vitgp on the held-out fold. The four
  quantities above are reported separately and never used interchangeably.
- **`parsimony_coefficient='auto'` — EXCLUDED from the main design (approved after PHASE 1):**
  for minimised metrics the implementation amplifies (≈ doubles)
  the length–fitness covariance instead of removing it. It is therefore **not** part of the planned
  parsimony arms unless the research team explicitly approves it as a documented arm.
- **No size limit** after initialisation (`init_depth` only constrains generation 0). Bloat is
  limited only by parsimony and hoist mutation and must be measured in pilots.
- **Increasing the parsimony coefficient is not assumed to guarantee smaller final expressions**;
  this is an empirical question (RQ2).
- **Non-finite fitness (approved policy):** NaN/Inf raw fitness is a critical research-integrity
  risk. Explicit detection with fail-closed behaviour is required before any GP experiment: a run
  with non-finite raw fitness in any generation or in the final program is marked invalid/failed
  and never reported as a valid result. A custom fitness wrapper requires a separate design
  review and approval.
- **Protected operations:** only `div` (returns 1.0 when |denominator| ≤ 0.001). `mul/add/sub` can
  overflow to ±inf, and inf − inf gives NaN. A NaN fitness would be *selected* by gplearn's `argmin`.
  Pilots and main runs must record and flag non-finite raw fitness; any mitigation (e.g. a custom
  fitness via the public `make_fitness`) is a method change requiring approval.
- **Determinism:** same seed → identical program and predictions; `n_jobs` does not change results
  (verified 1 vs 2 on Windows); `warm_start` staged runs equal single runs (enables per-generation
  checkpointing). The reproducibility reference uses `n_jobs=1`.
- **Private API dependency:** extraction of programs and per-individual fitness uses gplearn private
  attributes (pinned version, isolated in `vitgp/gp/inspect.py`, covered by tests).

### 5.2 Fixed GP structural configuration (initial proposal, fixed after pilot)

| Parameter | Proposed value |
|---|---|
| `population_size` | 1000 (pilot may reduce to 500 for feasibility) |
| `generations` | 30 (pilot) |
| `tournament_size` | 20 |
| `init_depth` | (2, 6) |
| `function_set` | **approved:** `("add", "sub", "mul", "div", "abs", "neg")`; additional operators only with documented justification |
| `p_crossover / p_subtree / p_hoist / p_point` | 0.9 / 0.01 / 0.01 / 0.01 (library defaults; 0.07 reproduction) |
| `metric` | log loss |
| `transformer` | sigmoid |
| `max_samples` | 1.0 |
| `const_range` | (−1, 1) |
| Input scaling | `StandardScaler` fit on the training partition (so constants are on a comparable scale) |

The structural pilot uses **only the training split** (e.g. fold 0 with a small candidate set such
as population {500, 1000}) and is recorded as part of the search budget. The function set is fixed
(approved) and is not a pilot variable.

### 5.3 Parsimony sweep (RQ2) and repetitions (RQ3)

- Candidate parsimony grid (to be confirmed by pilots and frozen before main runs):
  `{0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`. `0` is the mandatory zero-penalty reference. Coefficients are
  interpreted relative to log-loss magnitude (≈ 0.693 for an uninformative classifier): the penalty
  of a program is `c × node_count` added to its training log loss.
- Seeds: target ≥ 5 independent seeds per parsimony value.
- Design target: parsimony × seed × fold. **No total run count is committed yet.** Feasibility pilots
  measure, per parsimony arm, wall-clock time per generation, peak memory (process + workers), average
  and best program length per generation (bloat), and scaling with population size and number of
  training rows. The main matrix is then frozen; any reduction is justified and approved.
- Seeds are derived by name, e.g. `derive_seed(master, "gp", f"parsimony={c}", "seed", s, "fold", k)`.
- Per run recorded: validation-fold metrics, raw and parsimony-adjusted training fitness of the
  final program, node count, depth, distinct features (list), per-generation history, non-finite
  fitness flags, train/inference time, peak memory, final expression.

### 5.4 Selecting "the" GP configuration for RQ1

For RQ1, one GP parsimony value is selected by the same rule as the baselines (mean CV ROC-AUC across folds and seeds). In addition, **all pre-registered parsimony arms** are evaluated on the test set at the final stage for RQ2 reporting — this is reporting, not selection, and the selection decision is committed before the test unlock.

## 6. Baseline fairness

All families:
- use the identical embedding cache (same `cache_id`) and identical fold file;
- have access to the same preprocessing options (standardisation inside the pipeline);
- are selected with the same criterion and a pre-registered budget;
- are refit on the full training split with the selected configuration for the final test;
- stochastic families (GP, MLP, RF) are refit with ≥ 5 seeds for the final test; the linear SVM is fitted once with a fixed derived seed (liblinear's dual solver uses randomness; whether results vary with the seed is checked in PHASE 4).

Differences that cannot be equalised (GP is orders of magnitude more expensive per configuration; an optional RBF SVM may only be feasible on subsamples) are **documented**, not hidden. Compute budgets are reported in configurations evaluated and in wall-clock time. Every result is labelled with the number of training rows used; models trained on different amounts of data are never presented as a like-for-like comparison.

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
- **GP configurations** are compared with GP-specific Pareto analysis (§10.3).
- **Cross-family comparisons** use only: predictive performance, training time, inference latency,
  inference throughput, peak memory and serialised model size.
- **Baselines** have no comparable symbolic complexity. Their internal size measures (MLP weights,
  RF total nodes, SVM support vectors) may be reported for context in a separate table but are
  **never** equated with or plotted on the same axis as GP node count.
- **Inspectability vs. interpretability:** a small expression over embedding dimensions is
  *symbolically inspectable*; this does not make it semantically or causally interpretable, because
  ViT embedding dimensions have no established human meaning.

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

## Revision history

- 2026-11-21 (PHASE 3): Protocols A (primary), B and C defined (§2b).

- 2026-11-21 (PHASE 2): `'auto'` exclusion and fail-closed non-finite fitness policy approved; pHash threshold 4 pre-registered in configuration; reference to `docs/dataset.md`.

- 2026-11-21: PHASE 0 approval decisions incorporated (experiment categories, Kaggle acquisition, integrity-only cross-split check, training-only audit, approved checkpoint, ROC-AUC selection, linear SVM primary, fixed GP function set, verified gplearn semantics, `'auto'` parsimony excluded pending decision, no fixed total of GP runs, complexity interpretation rules).
