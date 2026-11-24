# Final evidence summary (PHASE 7; for the IEEE paper)

Scope: the frozen Scenario C protocol (`docs/protocol.md`, freeze SHA-256 `74d94355…`, 220/220 units)
and the single frozen final evaluation (`docs/final_evaluation.md`, final manifest SHA-256 `a970c124…`,
commit `b621d49`). Every number below is computed from stored, hash-verified artifacts. Differences
are computed from unrounded stored metrics and rounded only for display. Publication tables and
figures (CSV, PNG, PDF) are in `artifacts/final/final_eval_v1/publication/` (`vitgp final report`).
Labels: **[pre-registered]** analyses defined in `docs/protocol.md` §10; **[exploratory]** analyses
added afterwards. No claim of novelty relative to the literature is made; that requires a separate
literature comparison.

## RQ1: Predictive performance

**[pre-registered] Official test set, Protocol A** (20,000 images; models refitted on all 100,000
training images after training-only selection; 95 % stratified bootstrap CIs over test images):

| Model (selected configuration) | ROC-AUC [95 % CI] | Accuracy | F1 | Precision | Recall | Balanced acc. |
|---|---|---|---|---|---|---|
| MLP (512, α = 1e-5, lr 1e-3) | 0.9967 [0.9961, 0.9971] | 0.9739 | 0.9740 | 0.9728 | 0.9752 | 0.9739 |
| LinearSVC (C = 0.001) | 0.9904 [0.9892, 0.9913] | 0.9523 | 0.9523 | 0.9530 | 0.9515 | 0.9523 |
| RF (300 trees, sqrt, leaf 1) | 0.9766 [0.9749, 0.9782] | 0.9214 | 0.9210 | 0.9267 | 0.9153 | 0.9214 |
| GP (c = 0), mean of 5 seeds | 0.8266 [0.8224, 0.8305] | 0.7500 | 0.7518 | 0.7463 | 0.7574 | 0.7500 |
| GP seeds r0-r4 | 0.8542, 0.7962, 0.8358, 0.8343, 0.8123 | 0.720-0.776 | | | | |

The SD over the five GP seeds is 0.0225 ROC-AUC (training-seed variability; it is not part of the
bootstrap CIs, which reflect test-sample uncertainty only). Paired bootstrap differences on identical
resamples, GP (seed mean) − baseline: −0.150 [−0.153, −0.147] vs RF, −0.164 [−0.168, −0.160] vs
LinearSVC, −0.170 [−0.174, −0.166] vs MLP. The Holm-adjusted bootstrap p-values are < 0.001
(none of the 2,000 resamples crossed 0); they are exploratory and conditional on the five trained GP
models.

**[pre-registered] Nested CV** (Protocol A, 5×3): MLP 0.9969 ± 0.0003, LinearSVC 0.9898 ± 0.0007,
RF 0.9746 ± 0.0007, GP 0.8229 ± 0.0234. GP is below each baseline in 5/5 matched folds, under both
Protocol A and Protocol C. The exploratory Nadeau-Bengio intervals exclude 0, with Holm-adjusted
p ≤ 0.0012. The test results agree closely with the CV estimates for every family.

Answer: at the evaluated budget (population 500, 30 generations), evolved symbolic classifiers on
frozen ViT-B/16 CLS embeddings are far less accurate (ROC-AUC ≈ 0.83) than conventional classifiers
(0.977-0.997). This is a negative result for this configuration. Limited GP optimisation is a
plausible but unproven explanation: training fitness was still improving at generation 30.

## RQ2: Accuracy-complexity trade-off

**[pre-registered]** Parsimony sweep (Protocol A; each c × 5 folds × 5 seeds; descriptive; seeds are
averaged within folds):

| c | ROC-AUC (fold means) | Median nodes [IQR] | Median depth | Median features |
|---|---|---|---|---|
| 0 | 0.8240 ± 0.0087 | 133 [117, 148] | 23 | 26 |
| 1e-4 | 0.8231 ± 0.0118 | 123 [104, 136] | 21 | 25 |
| 1e-3 | 0.8097 ± 0.0159 | 80 [73, 92] | 16 | 14 |
| 3e-3 | 0.7385 ± 0.0127 | 27 [21, 37] | 10 | 5 |

The trade-off is monotone and all four coefficient summaries are Pareto non-dominated. Final
training-only selection chose c = 0 (inner ROC-AUC 0.849, 0.844, 0.828 and 0.766 for c = 0, 1e-4,
1e-3, 3e-3).

**[exploratory] Program structure** (100 sweep programs plus 25 Protocol C programs; deterministic
duplicates excluded; exact symbolic reduction under gplearn's protected-operator semantics):

| c | add / sub / neg / abs / mul / div share | Programs with mul/abs/div | Exactly linear | Effective features (median) | Distinct coordinates | Seed Jaccard |
|---|---|---|---|---|---|---|
| 0 | 63.2 / 26.3 / 8.8 / 0.4 / 1.2 / 0.05 % | 12/25 | 13/25 | 25 | 350 | 0.036 |
| 1e-4 | 62.5 / 27.4 / 8.9 / 0.2 / 1.0 / 0 % | 5/25 | 20/25 | 24 | 322 | 0.043 |
| 1e-3 | 67.6 / 25.5 / 6.8 / 0 / 0.1 / 0 % | 1/25 | 24/25 | 14.5 | 185 | 0.047 |
| 3e-3 | 74.6 / 24.8 / 0.6 / 0 / 0 / 0 % | 0/25 | 25/25 | 5 | 57 | 0.051 |

- All exactly linear programs have **integer** coefficients (|coefficient| 1-9, median 2-3), and one
  constant appears across all programs. Of the final GP models (c = 0), 2/5 are exactly linear.
- Linearity refers to the *score expression*. The classifier outputs sigmoid(score), so a linear score
  gives a linear decision boundary but a non-linear probability.
- Feature sets of different seeds on the same fold barely overlap (Jaccard ≈ 0.04-0.05). Many
  different sparse rules reach similar performance; a few coordinates recur (e.g. 24 and 28).
  Embedding coordinates are not claimed to correspond to visual concepts.
- Operator frequencies describe the evolved programs; they do not establish why GP produces them.
  A plausible but unproven reading is that the gap to a dense linear model (LinearSVC, 0.990) relates
  to sparsity, integer-coefficient restriction and search budget.

## RQ3: Evolutionary stability

**[pre-registered]** Five training seeds of each fold's selected configuration (seeds are not
independent datasets):

| Model | Within-fold seed SD | Between-fold SD of seed means | Largest within-fold range |
|---|---|---|---|
| GP, Protocol A | 0.0184 | 0.0107 | 0.071 |
| GP, Protocol C | 0.0169 | 0.0079 | 0.058 |
| MLP, Protocol A | 0.0004 | 0.0002 | 0.0013 |
| RF, Protocol A | 0.0001 | 0.0007 | 0.0004 |

GP outcomes and program sizes depend strongly on the seed: within-fold seed SD exceeds the between-fold
SD, and the five final test seeds span 0.796-0.854 ROC-AUC. MLP and RF are practically
seed-insensitive. Selection variability across seeds is not estimated (D-4).

## RQ4: Exact-duplicate sensitivity

**[pre-registered] CV, Protocol A vs C** (fold means; folds differ and are not paired; Protocol C keeps
the 920 exact pixel-duplicate training groups within single folds, verified for all outer and inner
splits):

| Model | ROC-AUC C − A | Accuracy C − A | F1 C − A |
|---|---|---|---|
| LinearSVC | +0.0001 | −0.0003 | −0.0003 |
| MLP | −0.0001 | −0.0003 | −0.0003 |
| RF | −0.0006 | −0.0018 | −0.0019 |
| GP, nested (seed 0) | −0.0027 | −0.0002 | −0.0007 |
| GP, 5 seeds per fold | +0.0007 | | |

Among the baselines, RF shows the largest observed ROC-AUC decrease. The single-seed GP comparison
has a larger absolute ROC-AUC difference, and the five-seed GP comparison reverses its direction. All
differences are of the order of the fold or seed variability. These descriptive observations
establish neither a causal effect nor statistical equivalence.

**[pre-registered] Official test, Protocol B** (the same locked predictions after removing the 378 test
images that have exact training counterparts; all 378 are FAKE, so 19,622 images remain: 10,000 REAL
and 9,622 FAKE). ROC-AUC B − A: LinearSVC −0.0001, MLP −0.0001, RF −0.0009, GP seeds −0.0021 to
+0.0025 (seed mean +0.0001). **[exploratory]** The removed images were almost always classified
correctly by the baselines (misclassified: RF 0/378, MLP 1/378, LinearSVC 9/378), but not by GP (54-134
of 378). Removing them changes the class balance, so precision and F1 shift partly for that reason.
Protocol B is a sensitivity re-scoring of the same predictions on a subset, not an independent test
set.

Scope: exact pixel duplicates only. Near-duplicates and perceptual or semantic similarity are not
controlled, and the absence of a difference does not prove the absence of leakage.

## Candidate contribution statement (to be checked against the literature)

A pre-registered, leakage-aware comparison of evolved symbolic classifiers with conventional
classifiers on frozen ViT embeddings for synthetic-image detection. Under identical folds, seeds and a
single locked test evaluation it reports:

1. a large and consistent performance gap at a stated compute budget;
2. a monotone accuracy-complexity trade-off in which GP mostly yields sparse integer-weighted linear
   score expressions, exactly linear in all programs at the strongest parsimony;
3. GP seed sensitivity that exceeds fold variability, in contrast to near-deterministic MLP/RF;
4. negligible measured sensitivity of all estimates to exact-duplicate handling, in CV and on the
   official test overlap.
