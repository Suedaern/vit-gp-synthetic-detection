# Baseline Evaluation Framework (PHASE 4)

Status (2026-11-21): framework implemented and tested. Stage B pilots completed on training data
only. **The main experiment matrix (Stage C proposal, §8) has NOT been run** and requires explicit
approval. Every score below is a **pilot / exploratory** value, not research evidence. No test data
was accessed: the test-access ledger has no PHASE 4 entries.

## 1. Inputs (verified before use)

- Training embeddings: cache `0e18634ac2f81bca`, (100,000 × 768) float32, manifest
  `519a10f1…`, checkpoint `google/vit-base-patch16-224@3f49326e`; verified and row-aligned with
  the training index on every load.
- Outer folds: Protocol A `folds/folds.csv` (manifest `5ee42ac4…`), Protocol C
  `group_folds/group_folds.csv` (manifest `f54c626f…`); fold rows aligned with embedding rows.
- Test embeddings, the test index and the Protocol B mask are never referenced by
  `vitgp.evaluation` or `vitgp.profiling` (source-scan test).

## 2. Selection / estimation protocol: nested cross-validation

For each outer fold k (the immutable artifact folds):

1. Outer training partition T_k (80,000) and outer validation fold V_k (20,000).
2. Inner folds from T_k only: Protocol A = `StratifiedKFold(3, shuffle)`; Protocol C =
   `StratifiedGroupKFold(3, shuffle)` with exact-duplicate groups (pixel SHA-256), so duplicates
   never cross inner boundaries either. The inner seed depends on (protocol, k, inner K) only, so
   every model family sees identical inner folds.
3. Every candidate is fitted on each inner training part and scored by ROC-AUC on the matching
   inner validation part; the highest mean inner ROC-AUC wins (ties: earliest candidate in the
   pre-registered order).
4. The selected candidate is refitted on T_k and evaluated once on V_k.

The outer metrics therefore estimate the performance of the *whole selection procedure*. The
inner scores used for selection are stored separately and are never reported as generalisation
estimates. Fold-level SDs describe fold-to-fold variation (folds share training data); they are not
standard errors. Selections at a grid boundary are reported, never fixed post hoc.

Three inner folds (instead of five) halve the tuning cost. The inner training parts (~53k) remain
two-thirds of the outer training partition.

## 3. Metrics (`vitgp.evaluation.metrics`)

FAKE = 1 is the positive class. ROC-AUC uses continuous scores (`predict_proba[:, 1]` for MLP/RF,
uncalibrated `decision_function` for SVMs). F1, precision and recall are for the positive class.
Zero denominators give 0.0 and are listed in `zero_division_events`. Balanced accuracy is a
diagnostic. A confusion matrix is stored per evaluation. Validated against hand-computed values
and scikit-learn on synthetic data.

## 4. Models (`vitgp.evaluation.models`)

| Family | Pipeline | Score | Notes |
|---|---|---|---|
| MLP | StandardScaler → MLPClassifier | P(FAKE) | early stopping draws its split from the training data passed to `fit` (verified by test) |
| Random Forest | RandomForestClassifier | P(FAKE) | no scaling (tree invariance); `n_jobs` threads |
| Linear SVM | StandardScaler → LinearSVC (primal, `dual=False`, l2, squared hinge) | decision function | deterministic primal solver |
| RBF SVM (pilot only) | StandardScaler → SVC(rbf) | decision function | `probability` not passed (deprecated in scikit-learn 1.9) |

Diagnostics per fit: MLP epochs, early-stop / max-iter flag, validation score, parameter count;
RF tree count, total nodes, depths; LinearSVC iterations; SVC support vectors. Convergence and
other warnings are recorded per fit. Serialized model size is measured with pickle protocol 5.

## 5. Leakage-prevention evidence (automated tests)

| Property | Test |
|---|---|
| Preprocessing fitted only on training rows | sentinel step records the row ids seen by every `fit` during a full nested run: each equals an inner training part or T_k, never V_k |
| MLP early stopping uses training rows only | sentinel before MLP sees exactly T_k |
| Inner folds ⊂ outer training partition; disjoint; complete | `test_inner_folds_come_from_outer_training_only`; runtime assertions in `run_outer_fold` |
| Protocol C groups never split (outer and inner) | runtime `assert_groups_not_split` + tests |
| No test data access | source scan; integration test confirms an empty ledger |
| Reproducibility | identical metrics for identical seeds (all families); worker re-execution equals the stored unit |
| Failures never reported as success | failing worker subprocess → failure record, no unit result, non-zero exit |
| Corrupted results detected | content-hash check stops the run |

## 6. Orchestration and profiling

- `vitgp eval plan|run|status --experiment configs/experiments/<name>.yaml`.
- Each unit (family × outer fold × repetition × subsample) runs in an isolated subprocess
  (`vitgp.evaluation.worker`) with fixed thread environment variables (`threadpoolctl` re-applied).
  Units run sequentially, so there is no nested uncontrolled parallelism.
- Results: `artifacts/experiments/<name>-<hash10>/units/*.json` with a content SHA-256.
  Completed units are never recomputed or overwritten. Failures go to `failures/`. Runs resume
  automatically. `main` experiments require a clean Git tree.
- Per unit: data-loading time, search time (all inner fits), outer refit time (includes in-pipeline
  scaling), outer inference time and throughput, model size, sampled peak RSS of the worker process
  tree (interval 0.2 s; short spikes can be missed; shared pages counted per process), and the
  worker's OS lifetime peak working set (exact, excludes descendants). Also recorded: thread
  configuration, seeds, Git state, cache and fold manifests.

## 7. Stage B pilots (EXPLORATORY: not research evidence)

All pilots ran from clean commit `aa2c7cb` on Protocol A/C outer fold 0, with repetition 0.

### 7.1 Full-size cost pilot (`pilot_fullsize_v1`, one fixed configuration, T_0 = 80,000)

| Family (configuration) | outer ROC-AUC | F1 | Acc. | Prec. | Recall | Bal. acc. | fit s | infer s (20k) | peak tree RSS | model size |
|---|---|---|---|---|---|---|---|---|---|---|
| LinearSVC (C = 1) | 0.9889 | 0.9493 | 0.9493 | 0.9479 | 0.9508 | 0.9492 | 14.3 | 0.16 | 2,351 MiB | < 0.1 MiB |
| MLP ((256), α 1e-4, lr 1e-3, 4 BLAS threads) | 0.9965 | 0.9721 | 0.9720 | 0.9701 | 0.9740 | 0.9720 | 44.0 (36 epochs, early stop) | 0.20 | 1,228 MiB | 2.3 MiB |
| RF (100 trees, sqrt, leaf 1, 4 threads) | 0.9700 | 0.9049 | 0.9056 | 0.9119 | 0.8981 | 0.9057 | 74.9 | 0.45 | 806 MiB | 88.7 MiB |

No convergence warnings. LinearSVC (primal liblinear) has the largest memory peak (2.35 GiB).

### 7.2 Nested machinery pilots (8,000-image subsample of T_0, 3 inner folds, full V_0)

| Protocol | Family | candidates | selected | outer ROC-AUC | search s | refit s | peak tree RSS |
|---|---|---|---|---|---|---|---|
| A | LinearSVC | C ∈ {0.01, 0.1, 1} | C = 0.01 (boundary) | 0.9803 | 20.1 | 1.2 | 420 MiB |
| A | MLP | 2 × 2 | (256), α 1e-3 | 0.9891 | 20.1 | 3.1 | 500 MiB |
| A | RF | leaf ∈ {1, 5} | leaf 1 | 0.9543 | 17.3 | 4.9 | 409 MiB |
| C | LinearSVC | as A | C = 0.01 (boundary) | 0.9823 | 16.5 | 1.2 | 434 MiB |
| C | MLP | as A | (256), α 1e-3 | 0.9895 | 23.1 | 3.4 | 423 MiB |
| C | RF | as A | leaf 1 | 0.9529 | 17.5 | 4.9 | 407 MiB |

Observations: MLP inner ROC-AUCs differ by ≤ 0.0003 across candidates, so selection is close to
noise level. LinearSVC selected the smallest C, which motivates a wider proposed C grid.

### 7.3 RBF SVM feasibility (`pilot_rbf_feasibility_v1`; C = 1, gamma = scale, 1 thread)

| training subset | fit s | inference s (20,000) | support vectors | peak tree RSS | model size | outer ROC-AUC |
|---|---|---|---|---|---|---|
| 2,000 | 0.7 | 18.1 | 1,191 | 551 MiB | 7.0 MiB | 0.9811 |
| 4,000 | 2.7 | 36.2 | 1,988 | 563 MiB | 11.7 MiB | 0.9871 |
| 8,000 | 8.8 | 59.9 | 3,107 | 590 MiB | 18.3 MiB | 0.9907 |
| 16,000 | 28.8 | 94.7 | 4,908 | 806 MiB | 28.9 MiB | 0.9930 |

- Fit time scales as n^1.77 (log–log fit; local exponents 1.89, 1.71, 1.72). Support vectors scale
  as ~n^0.68.
- Extrapolation (uncertain, 5× beyond the largest measured size): one fit on 80,000 ≈ 8 min
  (plausible 5–17 min for exponents 1.5–2.2). One 20,000-image prediction pass ≈ 5 min. Larger n
  may be slower than extrapolated once the kernel cache (1 GiB) is exceeded.
- **Conclusion:** a single full-data RBF fit is practical on this laptop. A nested RBF search
  (e.g. 9 candidates × 3 inner × 5 outer, plus inner-validation predictions) is estimated at
  ~8–20 h. RBF remains an optional, separately labelled analysis.
- Subset-trained RBF scores are **not comparable** with full-data baselines (different training
  sizes) and must not be presented side by side as equivalent.

## 8. Stage C proposal (requires approval)

### 8.1 Final search spaces (committed as proposals, not executed)

| Family | Fixed | Searched | Candidates |
|---|---|---|---|
| LinearSVC | primal, l2, squared hinge, max_iter 5000, tol 1e-4 | C ∈ {0.001, 0.01, 0.1, 1, 10} | 5 |
| MLP | relu, batch 256, max_iter 200, early stopping (10 % of the training partition, patience 10) | hidden ∈ {(256), (512), (256, 128)} × α ∈ {1e-5, 1e-4, 1e-3} × lr ∈ {1e-3, 3e-4} | 18 |
| RF | 300 trees, max_depth None | max_features ∈ {sqrt, 0.1} × min_samples_leaf ∈ {1, 5} | 4 |

Files: `configs/search/{linear_svm,mlp,rf}.yaml`.

### 8.2 Experimental matrix

| Experiment | Protocol | Role | Units | Fits (LinearSVC / MLP / RF) |
|---|---|---|---|---|
| `main_protocol_A_v1` | A (official folds) | **primary** | 15 | 80 / 275 / 65 |
| `main_protocol_C_v1` | C (group-aware folds) | sensitivity | 15 | 80 / 275 / 65 |
| seed study (to be implemented after approval) | A | stochastic variability of MLP/RF: refit each outer fold's selected configuration with 5 seeds | 50 | – / 25 / 25 |
| optional RBF analysis (decision needed) | A | untuned full-data RBF (C = 1, gamma = scale), 5 outer folds; labelled as untuned | 5 | – |

Repetitions: one nested run per protocol (LinearSVC is deterministic; MLP/RF variability is covered
by the seed study instead of repeating the full nested search). Threads: LinearSVC 1, MLP 4 BLAS
threads, RF 4 threads (`n_jobs × blas_threads ≤ 8`).

### 8.3 Estimated computational budget (sequential, reference laptop)

Per-fit costs are scaled from the pilots (inner training parts ≈ 53,333; refit 80,000). Factors for
slower settings: lower learning rate ≈ 2–3× epochs; (512) or (256, 128) ≈ 1.5–2×; RF
`max_features = 0.1` ≈ 2.8× (77 vs 27 features per split); LinearSVC C = 10 up to ~5×.

| Item | Estimate per protocol | Plausible range |
|---|---|---|
| LinearSVC (80 fits) | ~0.4 h | 0.25–1 h |
| MLP (275 fits) | ~5.7 h | 3–10 h |
| RF (65 fits) | ~5.1 h | 3–8 h |
| **Total per protocol** | **~11 h** | **6–19 h** |
| A + C | ~22 h | 12–38 h |
| Seed study | ~4 h | 2–7 h |
| Optional RBF (untuned, 5 folds) | ~1.1 h | 0.7–2.5 h |

Peak memory is expected at ≤ ~3 GiB per unit (LinearSVC 2.35 GiB measured at 80k). Disk use
is small (unit JSONs; models are not persisted). Ranges are judgement-based multipliers around
measured times. They are not confidence intervals.

### 8.4 Execution schedule (after approval)

1. Commit the approved configurations (clean tree).
2. `vitgp eval run --experiment configs/experiments/main_protocol_A_v1.yaml` (resumable; can be
   split over several sessions with `--max-units`).
3. Protocol C, then the seed study, then the optional RBF analysis if approved.
4. `vitgp eval status` summaries feed PHASE 7. The test set stays locked until PHASE 7.

## 9. PHASE 5 preparation (GP)

GP will plug into the same interfaces: training embeddings via `load_training_data`, the same
outer and inner folds (identical inner seeds), `run_outer_fold` with a GP pipeline factory (scaling
inside the pipeline), `binary_metrics` (score = `predict_proba[:, 1]`), the same result store,
worker isolation and profiling. GP-specific outputs (expression, node count, depth, features,
per-generation history) are added to the unit payload.

### Fail-closed handling of non-finite GP fitness: implemented in PHASE 5 (see `docs/gp.md` §3)

- **Why:** gplearn selects with `np.argmin` in tournaments and final selection, and NumPy returns
  the first NaN as the minimum. One NaN program can propagate through selection
  (`docs/compatibility_report.md` §4.10).
- **Mechanism (no gplearn modification, no custom fitness):** fit generation by generation with
  `warm_start` (verified equivalent to a single run in PHASE 1). After each generation, check
  `raw_fitness_` of every program in the current population with `np.isfinite`. Also check the
  final program's raw fitness and `predict_proba` outputs on the training partition.
- **Fail-closed rule:** at the first non-finite raw fitness, stop the fit, mark the unit
  `FAILED_NONFINITE` with generation, count and seed, and store no metrics for it. The unit then
  counts as a failure in every summary and is never silently retried with another seed. Any retry
  policy must be pre-registered and approved.
- **Optional (needs separate design review):** a public `gplearn.fitness.make_fitness` wrapper
  mapping non-finite losses to a large finite value would change the fitness definition.
  It is not proposed for the primary design.
