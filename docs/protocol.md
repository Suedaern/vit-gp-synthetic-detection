# Main-experiment protocol and pre-registration (Scenario C)

Status: **FROZEN for the main experiments** by `docs/protocol/freeze_manifest_scenario_c_v1.json`
(file SHA-256s, data-artifact manifests, ledger state, experiment ids, Git commit). Scenario C was
approved in principle in the PHASE 6A review together with the corrections recorded here. Any later
change of a scientific setting, file listed in the freeze manifest, analysis or stopping rule requires
a documented deviation (`docs/deviations.md`), approval and a new scenario version with its own
freeze; `vitgp eval run` / `vitgp eval stage` refuse to run main experiments whose frozen files have
changed. No main experiment has been executed; the official test set has not been used.

## 1. Approved decisions

| Decision | Value |
|---|---|
| Embeddings | unchanged: cache `0e18634ac2f81bca` (ViT-B/16 @ `3f49326e`, CLS after final LayerNorm, FP32) |
| GP preprocessing | `StandardScaler` (fit on the current training partition only) then fixed `input_scale = 0.1`; **pilot-informed** (§6) |
| Protocols | A (official folds) primary; C (group-aware folds) sensitivity; B only at final evaluation |
| Selection metric | ROC-AUC (mean over inner folds) |
| GP seeds | five independent GP training seeds of the selected configuration per protocol |
| Population audit | enabled, 1,000 training rows (diagnostic only, §8) |
| RBF SVM | approved optional secondary analysis, untuned (C = 1, gamma = scale), stage S6, not yet run |
| Test set | locked; not used in PHASE 6; access only with a separate PHASE 7 authorisation |

## 2. Scenario C configuration (unchanged by the review)

**GP** (`configs/search/gp_scenario_c.yaml`): `MonitoredSymbolicClassifier` (gplearn 0.4.3,
unmodified), population 500, 30 generations, tournament size 3, `init_depth (2, 6)`,
`half and half`, function set `add, sub, mul, div, abs, neg`, fitness = log loss (sigmoid
transformer), crossover 0.9, subtree/hoist/point mutation 0.01 each, point replace 0.05,
`max_samples 1.0`, constants in [-1, 1], `n_jobs 1`, BLAS threads 1,
`parsimony_coefficient ∈ {0, 1e-4, 1e-3, 3e-3}` (numeric; `"auto"` excluded),
`input_scale 0.1`, `audit_rows 1000`.

**Baselines** (approved PHASE 4 search spaces): LinearSVC (`dual=False`, L2, squared hinge,
C ∈ {1e-3, 1e-2, 1e-1, 1, 10}), MLP (18 candidates: hidden {256, 512, 256-128} × alpha
{1e-5, 1e-4, 1e-3} × learning rate {1e-3, 3e-4}; early stopping on 10 % of the current training
partition), RF (300 trees, max_features {sqrt, 0.1} × min_samples_leaf {1, 5}; 4 jobs).

**CV**: 5 outer folds (Protocol A `folds.csv`, Protocol C `group_folds.csv`); 3 inner folds
drawn from each outer training partition (Stratified / StratifiedGroup K-fold); all learned
preprocessing inside the pipeline, fitted on the current training partition only.

## 3. Experiment matrix

Machine-readable: `docs/protocol/matrix_scenario_c_v1.{csv,json}` (`vitgp eval matrix`; the
frozen matrix SHA-256 is recorded in the freeze manifest). One row per unit: stage, experiment,
family, protocol, outer fold, inner folds, candidate/config, repetition, model seed, inner-split seed,
fits (inner / refit / grid), fits if reuse is refused, reuse source, expected / conservative / worst
duration, `n_jobs`, BLAS threads, peak-RSS estimate, dependencies and output path.

| Stage | Experiment | Mode | Prot. | Units | Fits (expected) | Fits (no reuse) | Expected h | Worst h |
|---|---|---|---|---|---|---|---|---|
| S1 | `main_protocol_A_v1` (LinearSVC, MLP, RF) | nested | A | 15 | 420 | 420 | 10.5 | 26.3 |
| S2 | `main_gp_scenarioC_A_v1` | nested, rep 0 | A | 5 | 65 | 65 | 5.2 | 13.0 |
| S2 | `sweep_gp_scenarioC_A_v1` | grid, reps 0-4 | A | 100 | 100 | 100 | 11.5 | 28.7 |
| S3 | `seed_study_gp_scenarioC_A_v1` | seed study, reps 1-4, verified reuse | A | 20 | 0 | 20 | 0.0 | 8.6 |
| S3 | `seed_study_baselines_A_v1` (MLP, RF) | seed study, reps 1-4 | A | 40 | 40 | 40 | 3.1 | 7.7 |
| S4 | `main_protocol_C_v1` (LinearSVC, MLP, RF) | nested | C | 15 | 420 | 420 | 10.5 | 26.3 |
| S5 | `main_gp_scenarioC_C_v1` | nested, rep 0 | C | 5 | 65 | 65 | 5.2 | 13.0 |
| S5 | `seed_study_gp_scenarioC_C_v1` | seed study, reps 1-4 | C | 20 | 20 | 20 | 3.5 | 8.6 |
| | **Mandatory total** | | | **220** | **1130** | **1150** | **49.4** | **132.2** |
| S6 | `secondary_rbf_untuned_A_v1` (optional) | single configuration | A | 5 | 5 | 5 | 1.1 | 2.8 |

**Exact fit counts** (a fit = one model trained and evaluated once):

| Family | Inner | Refit | Grid | Total (expected) | Composition |
|---|---|---|---|---|---|
| LinearSVC | 150 | 10 | 0 | **160** | 2 protocols × 5 folds × (5 × 3 + 1) |
| MLP | 540 | 30 | 0 | **570** | 2 × 5 × (18 × 3 + 1) + seed study 4 × 5 |
| RF | 120 | 30 | 0 | **150** | 2 × 5 × (4 × 3 + 1) + seed study 4 × 5 |
| GP nested (A + C) | 120 | 10 | 0 | **130** | 2 × 5 × (4 × 3 + 1) |
| GP sweep (A) | 0 | 0 | 100 | **100** | 4 coefficients × 5 folds × 5 seeds |
| GP seed study (A) | 0 | 0 (≤ 20) | 0 | **0 (≤ 20)** | 4 seeds × 5 folds; reuse if verified, otherwise executed |
| GP seed study (C) | 0 | 20 | 0 | **20** | 4 seeds × 5 folds |
| RBF (optional) | 0 | 5 | 0 | **5** | 5 folds, one configuration |

**Differences from the PHASE 6A proposal (1,130 mandatory / 1,135 with RBF).** The scientific
design is unchanged. The only structural change is the explicit experiment
`seed_study_gp_scenarioC_A_v1` (20 units) which replaces the implicit use of sweep results as
Protocol A seed replicates. Each of its units either reuses a sweep unit after field-by-field
verification (0 new fits) or executes the fit. Hence: mandatory units 200 → 220; mandatory fits
1,130 expected (unchanged, all reuses verified) up to **1,150** (no reuse); with RBF 1,135 up to
1,155. Expected runtime is unchanged (49.4 h); conservative 74.2 → 79.3 h and worst 123.6 → 132.2 h
because the conservative and worst estimates now assume that every reuse is refused.

**Determinism replicates.** The 5 sweep units (rep 0, nested-selected coefficient) repeat the
nested-A refits exactly; they serve as the determinism reference for reuse and are never counted as
additional evidence.

## 4. Seed design and the conditional seed-study dependency

Scheme `vitgp-seedseq-v1`, master seed 20261121.

* **Model seed**: `derive_seed(master, "model", family, "rep", r, "outer", k)`; shared by every inner
  fit and the refit of a unit (common random numbers across candidates).
* **Inner-split seed**: `derive_seed(master, "inner_cv", "protocol=P", "outer", k, "k", 3)` — all
  families see identical inner folds.
* **Outer folds**: fixed artifacts (`cv_folds_v1` seed 925451915; `group_folds_exact_v1` seed
  1019309982).
* **Audit sample**: positions `sorted(default_rng([model seed, 0x5EEDA0D1]).choice(n_train, 1000,
  replace=False))` within the training partition passed to `fit` (§8).

**Selection is separated from seed stability.** Nested selection runs once per protocol (rep 0).
The selected configuration is then refitted with repetitions 1-4 by a seed study:

| Protocol | Rep 0 | Reps 1-4 |
|---|---|---|
| A | `main_gp_scenarioC_A_v1` | `seed_study_gp_scenarioC_A_v1` (reuse of `sweep_gp_scenarioC_A_v1` only after verification) |
| C | `main_gp_scenarioC_C_v1` | `seed_study_gp_scenarioC_C_v1` (always executed) |

**Reuse verification** (`vitgp.evaluation.reuse`, executed for every unit at run time; a unit is
reused only if *all* checks pass, otherwise the seed-study fit is executed and the refusal reason is
stored in the unit):

1. experiment level, seed study vs sweep: dataset id, embedding cache directory and manifest
   SHA-256 (cache identity), fold manifest SHA-256, protocol, master seed, project configuration hash,
   training subsample (none), kind, train-metrics flag, search-space hash, `n_jobs`, BLAS threads;
2. the nested source unit of fold k exists and selected exactly the seed study's parameters;
3. the sweep unit (selected candidate, fold k, rep r) exists, passed its content-hash check, and has
   identical parameters (preprocessing `standardize`/`input_scale`, parsimony coefficient,
   population, generations, tournament size, audit rows and every other model setting), identical
   model seed, identical training and validation **sample ids** (SHA-256 of the ordered image ids)
   and training/validation sizes equal to the nested source unit;
4. determinism reference: the sweep unit (selected candidate, fold k, rep 0) reproduces the nested
   refit of fold k exactly (same seed, expression and outer metrics); otherwise no unit of fold k
   is reused.

A reused unit stores the sweep unit id, its content SHA-256 and the list of verified fields.
**Five repetitions of the selected configuration are claimed only for (protocol, fold) pairs with
five valid completed units** (rep 0 nested + reps 1-4 seed study); this is checked on stored results.

| Family | Seed controls | Replicates | Reproducibility |
|---|---|---|---|
| LinearSVC | nothing (primal solver deterministic) | none | bitwise |
| MLP | initial weights, minibatch order, early-stopping split | reps 0-4, Protocol A | 4 BLAS threads may break bitwise identity |
| RF | bootstrap samples, feature subsets | reps 0-4, Protocol A | deterministic with 4 jobs |
| GP | initial population, genetic operators, constants | reps 0-4, A and C | bitwise with `n_jobs 1` (tested) |
| RBF | nothing | none | bitwise |

Folds share 75 % of their training rows and seeds within a fold share data and selection: neither
folds nor seeds are independent samples or independent datasets (§10). Selection variability across
seeds is not estimated (limitation; Scenario A would estimate it at ~6× cost).

## 5. Nested CV and parsimony methodology

* Inner loop: every candidate is fitted on each of the 3 inner training sets and scored by ROC-AUC on
  its inner validation set; highest mean inner ROC-AUC wins (ties: earliest candidate). One refit on
  the full outer training partition; one evaluation on the outer fold. Only outer scores are estimates.
* GP quantities are kept distinct (`docs/compatibility_report.md` §4.7): raw fitness (training log
  loss); parsimony-adjusted fitness (raw + c × length, used only in gplearn tournaments); final
  individual (lowest raw fitness of the last generation); external selection (mean inner ROC-AUC);
  estimate (outer ROC-AUC).
* RQ2 uses the sweep (every coefficient, every outer fold, 5 seeds). Sweep scores are descriptive
  and never select anything.

## 6. Pilot-informed choices and residual researcher bias

PHASE 4/5 pilots used training data only, but scored on **outer fold 0** validation rows:
GP `input_scale 0.1` (scales 1, 0.3, 0.1, 0.03 compared), tournament size 3 (vs 20) and the
parsimony grid (S3b) — optimistic for GP; baseline grids (PHASE 4 nested pilots on fold 0) — mildly
optimistic for baselines; population/generations from runtime pilots only.

Consequences: CV estimates are not untouched by design decisions; the fold-0-excluded aggregate is
reported as a secondary figure, but **excluding fold 0 does not remove all researcher-induced
selection bias** (the pilots trained on rows of every other fold, and design knowledge carries over).
The locked official test set provides the final, design-independent estimate. After the freeze no
setting may be changed on the basis of any outer score.

## 7. Proposed PHASE 7 procedure (documented only; requires separate authorisation)

1. Final hyperparameter selection on the official training data only: the same selection procedure
   (3 stratified inner folds over the 100,000 training rows, seed
   `derive_seed(master, "final_cv", 3)`, mean ROC-AUC).
2. Refit the selected configuration on the complete official training partition.
3. After the final configurations are frozen, evaluate the official test partition **once**
   (Protocol A).
4. Apply the predefined exact-overlap exclusion mask (378 test images) only in the final sensitivity
   analysis (Protocol B), re-scoring the same predictions.
5. GP: the selected coefficient is refitted with repetitions 0-4; all five test scores and their mean
   are reported (no best-seed selection).

Test-access authorisation (a new restricted purpose) will be requested separately in PHASE 7. No test
predictions are created in PHASE 6.

## 8. Numerical monitoring policy

**Validity (fail-closed, blocking at unit level)** — `NonFiniteFitnessError`, unit category
`FAILED_NONFINITE`: any non-finite raw or adjusted fitness of any program, non-finite generation
statistic, non-finite fitness of the selected program, non-finite training outputs of the selected
program, or non-finite inference outputs/probabilities. No such unit ever produces a score.

**Diagnostics (non-blocking warnings)** — the population audit executes every program of every
generation on 1,000 rows of the current training partition (deterministic, seed and method recorded,
SHA-256 of the positions recorded; never outer-validation or test rows) and records per generation
the number of programs with non-finite outputs, with saturated outputs (|f| > 34.54, probability
clipped) and whether the best-raw-fitness program is non-finite there. Evolution is bitwise unchanged
(tested). Review flags of the reported model: `audit_nonfinite_fraction_above_0.05` (after generation 1)
and `audit_best_program_nonfinite`. Flags never delete, exclude or alter a result. A clean audit is
**not** proof that program outputs are finite on all rows. Audits of inner-fold fits are not stored.

**Failure handling** (`vitgp.evaluation.policy`; every attempt is an immutable failure record with the
error details and the per-generation history before the failure):

| Event | Handling | Blocks continuation? |
|---|---|---|
| First `FAILED_NONFINITE` | one controlled retry, same seed and configuration | no |
| Retry fails with the same signature (where, generation, count) | `FAILED_NONFINITE_REPRODUCIBLE`, terminal, reported as a failure | no (≤ 2 in the scenario) |
| More than 2 terminal numerical failures in the scenario | — | **yes** |
| Retry fails with a different signature | `FAILED_NONFINITE_INCONSISTENT`, terminal | **yes** |
| Retry succeeds | result kept with flag `nonfinite_not_reproduced` (non-determinism) | **yes** |
| Infrastructure failure (crash, OOM, kill, I/O; any other non-zero exit) | recorded; retried on a later invocation with the same seed, ≤ 3 attempts, then terminal | **yes** (main runs stop) |
| Unit wall time > worst-case estimate | result kept | **yes** |
| Unit wall time > 1.5 × expected | noted | no |
| Free memory below the guard before a unit | — | **yes** |
| Integrity error (manifests, folds, corrupted unit, changed frozen file) | — | **yes** |
| Audit review flags | stored and reported | no |

A new seed is never substituted and an invalid result is never replaced by a valid-looking score.

## 9. Budget, execution stages and recovery

Estimate model `configs/scenarios/estimates_v1.yaml` (constants from stored training-data pilots:
`pilot_fullsize_v1-c7a49f10a2`, `pilot_gp_s5_v2-7523ea4fb4`, `pilot_gp_s3b_v1-63c683ad39`,
`pilot_gp_s4_threads1_v2-ea80051a90`, `pilot_rbf_feasibility_v1-d1ea265544`; audit overhead
measured). Conservative = ×1.5 and worst = ×2.5 of the cost *assuming no reuse*.

| Scenario | Units | Fits | GP seeds (A / C) | Expected h | Conservative h | Worst h |
|---|---|---|---|---|---|---|
| A (PHASE 5) | 425 | 2135 | 5 / 5 | 290 | 435 | 726 |
| B (PHASE 5) | 155 | 1205 | **3 / 1** | 51 | 77 | 128 |
| **C (frozen)** | 225 | 1135 (≤ 1155) | 5 / 5 | **50.6** | **81.0** | **135.0** |

(C including the optional RBF; mandatory only: 49.4 / 79.3 / 132.2 h.) Peak RSS ≤ 2.4 GiB (LinearSVC),
GP ≈ 1.5 GiB, RBF ≈ 3 GiB; units sequential, one subprocess each. Disk ≈ 14 MiB of unit JSONs plus
run logs (< 100 MiB); models are not stored.

**Stages** (each launched separately with `vitgp eval stage --scenario configs/scenarios/scenario_c_v1.yaml --stage Sx`,
only after approval; `--dry-run` inspects without running): S1 baselines A (10.5 h) → S2 GP nested A +
sweep (16.7 h) → S3 seed studies A (3.1 h + up to 3.5 h if reuse is refused) → *Protocol A complete
≈ 30 h* → S4 baselines C (10.5 h) → S5 GP nested C + seed study C (8.6 h) → S6 optional RBF (1.1 h).
Dependencies (enforced): S3 needs S1 and S2; S5's seed study needs S5's nested experiment.

**Monitoring and recovery**: every unit runs in a subprocess under `ProcessTreeMonitor` (peak tree
RSS, CPU); the stage runner checks the memory guard before each unit and compares the unit's wall
time with its matrix estimates. Each completed unit is written atomically with a content hash and is
never recomputed; re-running a stage resumes at the first pending unit (`--max-units` bounds a
session). A crash loses at most the unit in progress (expected ≤ 65 min, worst 2.7 h). Laptop thermal
risk: mains power, cooling, sleep disabled; unit times are compared with estimates after each session.

## 10. Pre-registered statistical analysis

Primary metric ROC-AUC; primary estimand: each family's nested outer-fold ROC-AUC under Protocol A.

1. **All five outer-fold results** per family × protocol (ROC-AUC, F1, accuracy, precision, recall,
   confusion matrix) and the **primary five-fold aggregate** (mean, SD, min, max).
2. **Secondary fold-0-excluded aggregate** (folds 1-4), with the caveat of §6.
3. **Matched outer-fold comparisons within each protocol** (GP vs each baseline): per-fold differences
   on identical partitions, their mean, all five values and the sign count.
4. **Exploratory inference only**: Nadeau-Bengio corrected resampled-t intervals (variance factor
   1/5 + 20k/80k; assumes the correction adequately captures training-set overlap, approximately
   normal fold differences) and, if reported, corrected t-tests with Holm adjustment over the three
   baselines. With five correlated folds these are approximate and exploratory; no confirmatory
   claim rests on them. Null and negative results are reported.
5. **Training-seed variability per model family**: GP (A and C), MLP and RF (A): within-fold SD over
   seeds, between-fold SD of seed means, range; GP expression/feature-set overlap (Jaccard). Seeds are
   summarised within folds first; folds and seeds are never pooled as independent observations or
   treated as independent datasets.
6. **GP structural complexity**: node count, depth, distinct features, constants; baseline size
   measures reported separately and never equated with GP node count.
7. **Parsimony-performance relationship** (sweep): per coefficient, ROC-AUC and node count (seed means
   per fold, then fold summaries), fold-wise curves, nested selection frequencies, empirical Pareto set.
8. **Runtime and memory** per unit and family; audit diagnostics and review flags per GP unit.
9. **Protocol A vs C**: different partitions, so fold-mean differences only (no pairing).
10. **Final test (PHASE 7, §7)** with bootstrap CIs over test images; Protocol B as sensitivity.
11. **Untuned RBF**: reported separately, labelled untuned.

## 11. Freeze procedure

`vitgp eval freeze-check` (clean Git tree; embedding, fold, group-fold and index manifests; test
ledger unchanged; every main experiment resolves and has not started; matrix files current; ≥ 5 GP
seeds per protocol) → `vitgp eval freeze` writes `docs/protocol/freeze_manifest_scenario_c_v1.json`
once (refuses to overwrite) → the manifest is committed. Main runs verify every frozen file hash.

## 12. Remaining limitations

Selection variability across seeds not estimated; pilot-informed settings; GP may be under-optimised
at this budget (pilot ROC-AUC 0.85-0.88 vs baselines 0.97-0.99); 378 exact train/test overlaps;
runtime estimates extrapolated from fold-0 pilots; laptop execution (thermal, interruptions).

## Revision history

- 2026-11-21 (PHASE 6A): initial proposal.
- 2026-11-21 (PHASE 6A review): explicit verified seed study for Protocol A; audit enabled with
  sampling metadata; failure/retry policy; statistical wording; PHASE 7 procedure; stages; freeze.
