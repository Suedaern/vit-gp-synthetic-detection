# Research contribution note (after S5; for the IEEE paper)

Status: written after all mandatory stages S1-S5 of the frozen Scenario C protocol
(`docs/protocol.md`, freeze manifest SHA-256 `74d94355…`). Training data only; the official test
set is locked. Every number is computed from stored, hash-verified units in
`artifacts/experiments/`: `main_protocol_A_v1-ed118dc98e`, `main_protocol_C_v1-57e5c4258c`,
`main_gp_scenarioC_A_v1-907bcb6eb8`, `sweep_gp_scenarioC_A_v1-9f1b9a71f6`,
`seed_study_gp_scenarioC_A_v1-e02685a484`, `seed_study_baselines_A_v1-ff94b4e78a`,
`main_gp_scenarioC_C_v1-5c6fd57819`, `seed_study_gp_scenarioC_C_v1-797cfd1598`. Cross-validation
estimates are not final test results. Nothing here claims novelty with respect to the literature;
that requires a separate literature comparison. Labels: **[pre-registered]** = analysis defined in
`docs/protocol.md` §10; **[exploratory]** = added after the freeze, descriptive only.

## RQ1: Predictive performance

**[pre-registered]** Nested 5×3 CV, Protocol A, outer-fold ROC-AUC (mean ± SD over 5 folds):

| Model | ROC-AUC | Accuracy | F1 |
|---|---|---|---|
| MLP | 0.9969 ± 0.0003 | 0.9742 | 0.9742 |
| LinearSVC | 0.9898 ± 0.0007 | 0.9520 | 0.9521 |
| RF | 0.9746 ± 0.0007 | 0.9172 | 0.9166 |
| GP (pop 500, 30 gen) | 0.8229 ± 0.0234 | 0.7450 | 0.7477 |

Matched outer folds (same partitions): GP is below every baseline in 5/5 folds. Mean difference in
ROC-AUC: −0.152 vs RF, −0.167 vs LinearSVC, −0.174 vs MLP. The Nadeau-Bengio corrected 95 % intervals
(exploratory, approximate with five correlated folds) exclude 0: [−0.194, −0.109],
[−0.210, −0.124], [−0.218, −0.131]. Secondary fold-0-excluded means: GP 0.8277; the baselines change
by at most +0.0003. Excluding fold 0 does not remove pilot-induced bias.

Interpretation: at this laptop-scale budget, evolved symbolic classifiers are not competitive in
ranking performance with conventional classifiers on frozen ViT-B/16 CLS embeddings. This is a
negative result for the evaluated configuration, not for GP in general. The fitness curves had not
plateaued by generation 30 (best raw log loss still decreasing in every fold), so the gap is in part a
budget gap.

## RQ2: Accuracy-complexity trade-off

**[pre-registered]** Parsimony sweep (each coefficient × 5 outer folds × 5 seeds; descriptive, never
used for selection; seeds averaged within folds before summarising):

| c | ROC-AUC (fold means) | Median nodes [IQR] | Median depth | Median distinct features |
|---|---|---|---|---|
| 0 | 0.8240 ± 0.0087 | 133 [117, 148] | 23 | 26 |
| 1e-4 | 0.8231 ± 0.0118 | 123 [104, 136] | 21 | 25 |
| 1e-3 | 0.8097 ± 0.0159 | 80 [73, 92] | 16 | 14 |
| 3e-3 | 0.7385 ± 0.0127 | 27 [21, 37] | 10 | 5 |

The trade-off is monotone and all four coefficient summaries are Pareto non-dominated. Going from
c = 0 to 1e-4 costs ≈ 0.001 ROC-AUC for ≈ 8 % smaller programs; 1e-3 costs ≈ 0.014 for ≈ 40 % smaller
programs; 3e-3 costs ≈ 0.086 for ≈ 80 % smaller programs. Nested selection chose c = 0 (2 folds) or
1e-4 (3 folds).

**[exploratory] Program structure** (saved expressions; exact symbolic reduction under gplearn
semantics: add/sub/neg, and multiplication or division by constants, are linear; abs/mul/div of
non-constant terms are not). Exactly linear programs, by coefficient (sweep, 25 programs each):
13/25 at c = 0, 20/25 at 1e-4, 24/25 at 1e-3, 25/25 at 3e-3. All linear programs have **integer**
coefficients (median |coefficient| 2, maximum 7-9), use no constants and leave no features cancelled
(median 0). Effective features per linear program: median 25, 24, 14.5 and 5. The remaining
programs contain rare non-linear subterms (mul/abs/div are ≤ 2.2 % of operators). The same holds for
the selected configurations: 3/5 (nested A) and 13/25 (Protocol C) are exactly linear. Under the
approved function set and settings, GP therefore mostly discovers sparse, integer-weighted *linear*
rules over the embedding, and parsimony pressure makes this exact. By contrast, an unrestricted
dense linear model on all 768 coordinates (LinearSVC) reaches 0.990. This suggests, as a hypothesis
rather than a demonstrated cause, that the gap relates more to sparsity, integer-coefficient
restriction and search budget than to missing non-linearity. Feature reuse: feature sets of
different seeds on the same fold barely overlap (mean pairwise Jaccard 0.036-0.051). Programs use
350, 322, 185 and 57 distinct coordinates in total (c = 0 → 3e-3). A few coordinates recur often
(e.g. 24 and 28 in 8-9 of 25 programs), so many different sparse rules reach similar performance.
Recurrence is descriptive and carries no semantic meaning.

Size measures are reported per family and are not equivalent: GP 102-242 nodes (nested programs);
LinearSVC 769 coefficients; MLP 197,121-394,241 parameters; RF ≈ 3.48 M tree nodes (≈ 266 MiB).
The symbolic rules are *inspectable* functions of learned embedding coordinates. They do not explain
the ViT's internal representation, and they make no causal or semantic claim about image content.

## RQ3: Evolutionary stability

**[pre-registered]** Five training seeds of each fold's selected configuration (rep 0 = nested refit,
reps 1-4 = seed study; GP reps 1-4 reused from identical, field-by-field verified sweep fits, 20/20).
Seeds within a fold are not independent datasets:

| Model | Mean within-fold seed SD | Between-fold SD of seed means | Worst-best range within a fold |
|---|---|---|---|
| GP | 0.0184 (max 0.0292) | 0.0107 | up to 0.071 |
| MLP | 0.0004 | 0.0002 | ≤ 0.0013 |
| RF | 0.0001 | 0.0007 | ≤ 0.0004 |

GP outcomes depend strongly on the random seed: seed variability exceeds fold-to-fold variability, so
a single-seed GP estimate carries substantial seed uncertainty, and program size also varies by seed
(e.g. 96-211 nodes within one fold). MLP and RF are practically seed-insensitive. Limitation: seeds
are conditional on the repetition-0 selection; variability of the selection itself is not estimated
(deviation D-4).

## RQ4: Exact-duplicate sensitivity

**[pre-registered]** Protocol C uses group-aware outer and inner folds in which the 920 exact
pixel-duplicate groups (1,840 images, 1.8 % of training) never cross a boundary (verified
independently for all outer and inner splits). Folds differ between protocols, so only fold-mean
differences are compared and folds are not paired.

| Model | ROC-AUC A → C (C−A) | Accuracy C−A | F1 C−A | Fold SD of ROC-AUC A → C |
|---|---|---|---|---|
| LinearSVC | 0.9898 → 0.9899 (+0.0001) | −0.0003 | −0.0003 | 0.0007 → 0.0008 |
| MLP | 0.9969 → 0.9968 (−0.0001) | −0.0003 | −0.0003 | 0.0003 → 0.0004 |
| RF | 0.9746 → 0.9741 (−0.0006) | −0.0018 | −0.0019 | 0.0007 → 0.0016 |
| GP (nested, seed 0) | 0.8229 → 0.8201 (−0.0027) | −0.0002 | −0.0007 | 0.0234 → 0.0155 |
| GP (5 seeds per fold) | 0.8250 → 0.8257 (+0.0007) | | | 0.0107 → 0.0079 |

GP Protocol C nested estimate: 0.8201 ± 0.0155 (folds 1-4: 0.8225); within-fold seed SD 0.0169,
between-fold SD 0.0079, consistent with Protocol A. Selected coefficients: c = 1e-4 (3 folds),
c = 0 (2 folds).

All differences are of the order of the fold standard deviation or smaller. For GP they are far
smaller than the seed variability, and the sign flips when seeds are averaged. Exact-duplicate-aware
splitting therefore changes CV estimates only negligibly for all four families. The largest (still
small) decrease is for RF (**[exploratory]** relative accuracy-error increase +2.1 %). That fits the
small share of duplicated images; whether deep, unpruned trees benefit more from exact copies is a
hypothesis, not a demonstrated mechanism.

Scope: Protocol C controls only *exact* pixel duplicates within the training set. It does not
address near-duplicates or perceptual and semantic similarity, nor the 378 exact train/test overlaps
of the official split (Protocol B, final evaluation only). A difference between protocols is not
proof of leakage, and its absence is not proof that no leakage exists.

## Candidate contribution statement (to be checked against the literature)

A fully pre-registered, leakage-aware comparison of evolved symbolic classifiers with conventional
classifiers on frozen ViT embeddings for synthetic-image detection. It reports, under identical folds
and seeds: (i) a large, consistent performance gap at a stated compute budget; (ii) a monotone
accuracy-complexity trade-off in which parsimony drives GP toward sparse integer-weighted linear rules;
(iii) seed sensitivity of GP that exceeds fold variability, in contrast to near-deterministic MLP/RF;
and (iv) a negligible effect of exact-duplicate grouping on CV estimates of all four families.
