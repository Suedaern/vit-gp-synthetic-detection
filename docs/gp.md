# Genetic Programming: Implementation, Safety and Feasibility (PHASE 5)

Status (2026-11-21): GP is integrated into the evaluation framework and verified on synthetic and
real training data. All pilots used the official **training** split only. **Every score in this
document is a pilot / exploratory value, not research evidence.** No main experiment matrix was run
and no test data was accessed (no PHASE 5 entries in the test-access ledger).

## 1. Implementation

- `vitgp.gp.estimator.MonitoredSymbolicClassifier` wraps `gplearn.genetic.SymbolicClassifier`
  (gplearn 0.4.3, unmodified): approved function set (add, sub, mul, div, abs, neg), log-loss
  fitness, sigmoid transformer, numeric parsimony only (`"auto"` and negative/non-finite values
  rejected), `n_jobs = 1` default, deterministic seeds from the evaluation framework.
- Evolution runs one generation per `warm_start` call (`low_memory=True`). Tests show this is
  **identical** to a single gplearn run: same program, same probabilities, same best-fitness history.
- After fitting, the validated final population is discarded, so the fitted model holds only the
  selected program. The serialized size then reflects the program; the size reported by pilots
  S1/S2 included the population and is superseded.
- Registry family `gp`: `[StandardScaler →] [input_scale →] MonitoredSymbolicClassifier`. All
  preprocessing is fitted inside the training partition. Scores for ROC-AUC = `predict_proba[:, 1]`.
- Same interfaces as the baselines: training embeddings, Protocol A/C outer folds, identical inner
  folds and seeds, nested selection by mean inner ROC-AUC, metrics, worker isolation, profiling,
  result store and RunTracker.

## 2. Fitness and parsimony semantics (re-verified)

The PHASE 1 compatibility suite (33 tests) still passes. The wrapper tests additionally confirm:
- log loss is minimised;
- parsimony-adjusted fitness = raw log loss + c × node count, and equals the raw value at c = 0;
- the final individual is the lowest *raw* fitness of the last generation;
- run statistics equal plain gplearn.

Four quantities are stored separately for every fit: raw fitness, adjusted fitness, the selection
rule, and external ROC-AUC.

## 3. Numerical safety (critical gate)

**Mechanism.** After every generation the wrapper checks, for *every* program of that generation,
raw fitness and parsimony-adjusted fitness, plus the generation statistics in `run_details_`. At the
first non-finite value it raises `NonFiniteFitnessError` (category `FAILED_NONFINITE`). Afterwards
it also checks the selected program's fitness, its outputs on the training partition, and (at
inference) raw outputs and probabilities. ROC-AUC inputs are additionally checked by
`binary_metrics`.

**Can a non-finite value affect selection before detection?** Tournament selection for generation
g+1 uses only the fitness values of generation g, and those are checked before generation g+1 is
created. Controlled injection tests (NaN, +inf, −inf in generations 1 and 3) show the fit stops at
the injected generation and **no program of the next generation is ever evaluated**. So no
non-finite fitness takes part in evolutionary selection.

**Documented limitations:**
1. Within the generation where a non-finite value first appears, gplearn's own bookkeeping
   (best-program statistics; final-program choice if it is the last generation) may already use
   it. That generation is rejected as a whole, so nothing from it is reported.
2. Monitoring covers **fitness values** (the inputs to selection), not every program's raw outputs.
   A program whose output is ±inf on some rows has a *finite* clipped log loss, so it can take part
   in selection like any finite-fitness program. Only the **final** program's outputs are checked
   (training and inference). Inf outputs there are treated as a failure (fail-closed), as tested.
3. Without the wrapper, plain gplearn completes silently and selects a NaN program. This is shown by
   a test and is why the wrapper is mandatory.

**Failure handling.** The worker writes a structured failure (`category`, `where`, `generation`,
`count`) with exit code 3. The unit gets no result, is listed under `failures/` with the category,
and the run reports a failure. In nested CV, a non-finite fit in any inner or outer fit fails the
whole unit (fail-closed; no partial selection). RunTracker states are unchanged (the run is FAILED).
Values are never replaced.

**Observed:** 0 `FAILED_NONFINITE` and 0 other failures in all GP pilots (49 units). The gate is
satisfied: detection, fail-closed reporting and the selection property are demonstrated by tests,
with the limitations above.

**Candidate outputs (PHASE 6A review).** The mechanism guarantees finite fitness in selection and
valid reported programs, *not* finite outputs of every candidate: gplearn's clipped log loss gives
±inf outputs a finite fitness. The opt-in population audit (`audit_rows`, default 0) records per
generation the number of programs with non-finite or saturated (|f| > 34.54) outputs on a fixed
seeded subsample of training rows; evolution is bitwise unchanged and the overhead is about 2 %.
Enabled (1,000 rows) in Scenario C; monitoring and failure policy: `docs/protocol.md` §8.

## 4. Complexity and history recorded per fit

Expression string, node count, depth, distinct embedding dimensions (indices), constants, raw and
adjusted fitness, generations completed, and per-generation history (mean/max/best length, mean/best
raw and adjusted fitness, generation time). Also recorded: fit time, inference latency/throughput,
peak process-tree RSS and serialized size. These are **structural** measures. Embedding dimensions
have no established human meaning, so symbolic inspectability is not semantic or causal
interpretability.

Example (pilot S3b, c = 0.001, ×0.1 input, tournament 3; mean population length by generation 1 →
10 → 40: 13.1 → 8.1 → 71.7): best program 116 nodes, depth 25, 22 distinct dimensions.

## 5. Feasibility pilots (training data only, outer fold 0 of Protocol A unless stated)

### 5.1 Collapse diagnosis (S1–S3, S3b)

With standardised inputs (×1), **evolution collapsed to 1–5-node programs at every parsimony value,
including 0** (S3: 30 generations, pop 500; S3b: tournament 3 and 20). Validation ROC-AUC was
0.60–0.70. Mechanism, from the histories: random generation-1 programs have a mean log loss of 1.77
(large outputs saturate the sigmoid), and the best program (0.707) is worse than predicting 0.5
(ln 2 = 0.693). Selection therefore rewards near-zero outputs, so informative but unscaled
structure is penalised before it can be refined. The one exception was S3 unscaled with c = 0,
which bloated (mean length 82) without improving (0.626).

**Diagnostic input scaling (S3b/S3c/S3d; n = 16,000, pop 1000, 40 generations, tournament 3):**

| input scale | parsimony | best program nodes / depth / dims | population mean length (gen 40) | train ROC-AUC | validation ROC-AUC | fit s |
|---|---|---|---|---|---|---|
| 1.0 | 0 | 3 / 1 / 2 | 2.9 | 0.703 | 0.697 | 42 |
| 1.0 | 0.001 | 3 / 1 / 2 | 2.9 | 0.703 | 0.697 | 42 |
| 0.1 | 0 | 210 / 33 / 40 | 197.6 | 0.880 | 0.876 | 347 |
| 0.1 | 0.0001 | 177 / 28 / 41 | 165.2 | 0.880 | 0.874 | 299 |
| 0.1 | 0.0003 | 164 / 36 / 31 | 119.6 | 0.870 | 0.866 | 247 |
| 0.1 | 0.001 | 116 / 25 / 22 | 71.7 | 0.861 | 0.858 | 176 |
| 0.1 | 0.003 | 53 / 24 / 8 | 19.8 | 0.794 | 0.795 | 80 |
| 0.1 | 0.01 | 1 / 0 / 1 | 1.0 | 0.641 | 0.635 | 36 |
| 0.03 | 0.001 | 153 / 43 / 12 | 63.5 | 0.800 | 0.798 | 151 |
| 0.3 | 0.001 | 37 / 13 / 17 | 35.5 | 0.851 | 0.848 | 100 |

With tournament 20 at ×0.1: c = 0 gave 240 nodes and mean length 415 (strong bloat, 0.848); c = 0.001
gave 91 nodes (0.830).

Findings:
- At ×0.1 the proposed grid gives a **monotone, wide complexity gradient**: best-program size
  210 → 1 nodes, population length 198 → 1. Performance falls with stronger parsimony.
- c = 0.01 collapses (useful as an extreme reference). c = 0 shows bloat.
- Train and validation ROC-AUC are close, so there is no sign of overfitting at this budget.

### 5.2 Scaling (measured)

| Pilot | setting | measured |
|---|---|---|
| S1 (×1, collapsed) | pop 200, 10 gen, n = 1k / 4k / 16k | fit 1.0 / 1.2 / 2.5 s |
| S2 (×1, collapsed) | n = 4k, 10 gen, pop 100 / 300 / 1000 | fit 0.7 / 1.8 / 6.2 s (≈ linear in population) |
| S4 (×0.1) | n = 16k, pop 1000, 10 gen, n_jobs 1 vs 4 | 12.1 s vs 11.3 s; peak RSS 0.6 vs 1.3 GiB; identical program |
| S5 (×0.1) | **n = 80k**, pop 1000, 40 gen, c = 0.001 | **851 s**; time per generation 21 → 33 s (bloat); peak tree RSS 1.4 GiB; val ROC-AUC 0.845; 92 nodes |
| S6 (×0.1) | nested, n = 4k, pop 200, 10 gen, 2 candidates, 3 inner folds | Protocol A 6.4 s search + 1.2 s refit; Protocol C 6.4 + 1.2 s |

- Time per generation scales roughly linearly with n (16k → 80k: 4.4 → 21.2 s, ×4.8) and with
  population. It grows with mean program length, so bloat dominates the cost at low parsimony
  (c = 0 is ≈ 2× c = 0.001; c = 0.003 is ≈ 0.46×).
- `n_jobs > 1` gives no benefit at these sizes (process overhead, data copies) and doubles memory.
  `n_jobs = 1` is kept.
- Inference is cheap: ~0.3 s for 20,000 images.

### 5.3 Preprocessing decision (StandardScaler and input scale)

- Unscaled ×1 and standardised ×1 behave alike (collapse; embedding values are already
  LayerNorm-scaled within about ±7). Standardisation alone does not help.
- The **output scale** of programs relative to the sigmoid is decisive. Multiplying standardised
  inputs by 0.1 (or 0.3) avoids the collapse. This is a stateless, fold-safe constant that keeps all
  768 dimensions; it is not feature selection or dimensionality reduction.
- **Proposal (requires approval):** standardisation (fitted in the training partition) followed by
  a fixed input scale of 0.1 as the GP preprocessing. Alternative: include
  input_scale ∈ {0.1, 0.3} in the inner selection (doubles GP cost).

### 5.4 Pilot-informed choices: bias note

Tournament size 3 and input scale 0.1 were informed by outer-fold-0 pilot results. The baseline
search spaces were informed by the same fold. Main-experiment outer estimates may therefore be
slightly optimistic, especially for fold 0. The official test set, which remains untouched, provides
the unbiased estimate.

## 6. Repeated seeds

Implemented (tested), not executed on real data:
- **Nested repetitions** (`repetitions: [0..R-1]`): each repetition derives new model seeds for all
  inner and outer fits, while folds stay fixed. Variation therefore combines selection variability
  and training randomness.
- **Seed study** (`mode: seed_study`, `selection_source`): refits each outer fold's selected
  configuration from repetition 0 of a completed nested experiment with new seeds. Selection is
  preserved and only training randomness varies. It refuses to run if the source is incomplete.

**Statistical interpretation:**
- Outer folds share 75 % of their training data, so the 5 outer scores are **correlated** and are
  not 5 independent datasets.
- Seeds within a fold measure algorithmic variability on fixed data, not sampling variability.
- Summaries report mean ± SD across folds per seed and across seeds per fold, as descriptive
  statistics.
- Inferential CV comparisons use corrected resampled tests (Nadeau & Bengio) and are treated as
  indicative. Confirmatory comparisons use the single locked test evaluation in PHASE 7 (McNemar,
  paired bootstrap, DeLong).

## 7. RBF SVM secondary analysis (prepared, not run)

`configs/experiments/secondary_rbf_untuned_A_v1.yaml` is an **untuned** full-data RBF SVM (C = 1,
gamma = scale), Protocol A, 5 outer folds, trained on 80,000 per fold.

Expected per fold (from the PHASE 4 feasibility study): fit ≈ 8 min (5–17 min), prediction on
20,000 ≈ 5 min, memory ≲ 1–2 GiB (uncertain beyond 16k). Total ≈ 1.1 h (0.7–2.5 h).

Limitations: the hyperparameters are not tuned, so results are **not equivalent** to the tuned
baselines and are reported separately. No nested RBF search is proposed.

## 8. Unified main experiment proposal (requires approval; nothing frozen or run)

> Superseded in PHASE 6A by Scenario C (`docs/protocol.md`); the runtime model there
> (`configs/scenarios/estimates_v1.yaml`) replaces the estimates below (Scenario A: 290 h, B: 51 h).

### 8.1 Hypotheses (directional expectations are not assumed to hold)

- **H1 (RQ1):** On identical embeddings and outer folds, GP's outer ROC-AUC differs from MLP,
  RF and linear SVM. Pilots suggest GP may be lower at laptop budgets; this is to be tested,
  not assumed.
- **H2 (RQ2):** Increasing the parsimony coefficient monotonically reduces node count, depth and
  distinct dimensions, at a cost in ROC-AUC, with a knee region on the Pareto front.
- **H3 (RQ3):** GP outcomes (ROC-AUC, complexity, selected dimensions) vary across independent
  seeds. Stability is quantified by SD, the coefficient of variation of node count, and Jaccard
  similarity of feature sets.

### 8.2 Common design (both scenarios)

- Families: GP, MLP, RF, LinearSVC (+ untuned RBF secondary).
- Protocol A primary, Protocol C sensitivity.
- Nested CV: 5 outer folds (artifacts) × 3 inner folds (from the outer training partition; group-aware
  for C). Selection by mean inner ROC-AUC. One refit per outer fold.
- Baseline search spaces as in `docs/evaluation.md` §8.1.
- GP fixed settings: tournament 3, init depth (2, 6), standardisation + input scale 0.1 (approval
  needed), approved function set, log loss, `n_jobs = 1`.
- **RQ2 sweep:** every parsimony coefficient fitted on each outer training partition and evaluated
  on its outer fold (`mode: grid_evaluation`). Descriptive per-coefficient estimates, never used
  for selection.
- **Numerical validity:** any `FAILED_NONFINITE` unit is a failure, never a result. If one occurs,
  the matrix is paused and reviewed before continuing. Failure counts are reported per family,
  coefficient and protocol.
- **Stop conditions:**
  - a unit exceeds 3× its estimated time → pause and review;
  - available RAM falls below the memory guard;
  - any non-finite failure;
  - the projected total exceeds the approved budget by more than 25 % → re-plan before continuing.
- **Statistics:** per-fold and aggregate metrics (descriptive), corrected resampled t-tests for
  CV contrasts (indicative, Holm-corrected).
- **Complexity:** node count, depth and dimensions per coefficient. Pareto front of (1 − ROC-AUC,
  node count). Feature-frequency and pairwise Jaccard across seeds.
- **Resources:** fit, search and inference time, throughput, peak tree RSS and model size per unit.
  The total budget is checked against actual consumption.

### 8.3 Scenario A: full methodological design

- GP: pop 1000, 40 generations, parsimony {0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}, **5 seeds**, nested
  under Protocols A and C, plus the RQ2 sweep under Protocol A (5 seeds; Protocol C sweep optional).
- Baselines: Protocols A and C nested, seed study (MLP/RF, 5 seeds total), untuned RBF secondary.

| Experiment | fits | estimate |
|---|---|---|
| GP nested, Protocol A (25 units) | 475 | ~86 h |
| GP nested, Protocol C (25 units) | 475 | ~86 h |
| GP RQ2 sweep, Protocol A (150 units) | 150 | ~40 h |
| Baselines A + C | 840 | ~22 h |
| Seed study MLP/RF | 40 | ~4 h |
| Untuned RBF | 5 | ~1 h |
| **Total** | | **~240 h ≈ 10 days continuous (plausible 6–16 days)** |

Supports: robust RQ3 stability claims (5 seeds incl. selection variability); a fine Pareto front
including the collapse endpoint; protocol sensitivity with seeds; GP evaluated at a stronger search
budget. Weakness: impractical on one laptop without long unattended runs, and higher exposure to
interruptions and thermal throttling.

### 8.4 Scenario B: resource-constrained design (laptop)

- GP: pop 500, 30 generations, parsimony {0, 3e-4, 1e-3, 3e-3}, **3 seeds**, nested under Protocol A;
  Protocol C nested with 1 seed; RQ2 sweep under Protocol A (3 seeds).
- Baselines: Protocols A and C nested, seed study, untuned RBF secondary.

| Experiment | fits | estimate |
|---|---|---|
| GP nested, Protocol A (15 units) | 195 | ~13.5 h |
| GP nested, Protocol C (5 units) | 65 | ~4.5 h |
| GP RQ2 sweep, Protocol A (60 units) | 60 | ~6 h |
| Baselines A + C | 840 | ~22 h |
| Seed study MLP/RF | 40 | ~4 h |
| Untuned RBF | 5 | ~1 h |
| **Total** | | **~51 h ≈ 2–3 days (plausible 30–80 h)** |

Supports: RQ1 under an explicitly stated laptop budget; RQ2 monotonic trends and a coarse Pareto
front. Weakened:
- RQ3 rests on 3 seeds (SD and stability estimates are imprecise);
- the parsimony grid omits 1e-4 and the collapse endpoint 1e-2;
- the smaller GP budget may under-optimise GP, so GP-vs-baseline conclusions are conditional on
  the budget;
- Protocol C for GP is indicative only (1 seed).

### 8.5 Estimation method and uncertainty

GP per-fit times were scaled from the measured S5 run (80k, pop 1000, 40 gen, c = 0.001: 851 s)
using the measured approximately linear dependence on n and population, a generations factor, and the
measured parsimony multipliers (c = 0: 1.97; 1e-4: 1.70; 3e-4: 1.41; 1e-3: 1.0; 3e-3: 0.46;
1e-2: 0.21). The ranges are judgement-based (bloat varies with seed and fold). They are not
confidence intervals. Real progress is tracked per unit, and the stop conditions apply.
