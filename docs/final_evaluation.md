# PHASE 7 final evaluation

Implements the pre-registered procedure of `docs/protocol.md` §7 and §10.8 with the minimal code in
`src/vitgp/final/`. Configuration: `configs/final/final_eval_v1.yaml`. Freeze record:
`docs/protocol/final_eval_manifest_final_eval_v1.json` (written once, before any test access).
The original Scenario C freeze (`docs/protocol/freeze_manifest_scenario_c_v1.json`, SHA-256
`74d94355…`) is preserved and re-verified by every command.

## Procedure

1. **`vitgp final train`** (training data only; clean Git tree; original freeze verified)
   - For each approved family (LinearSVC, MLP, RF, GP): the existing frozen grid is scored by mean
     ROC-AUC over 3 stratified folds of all 100,000 official training images (split seed
     `derive_seed(master, "final_cv", 3)`; candidates share the repetition-0 model seed, like the
     nested inner loop). Ties go to the earliest candidate.
   - The selected configuration is refitted on all 100,000 images. Seeds:
     `derive_seed(master, "final_model", family, "rep", r)`. GP uses r = 0..4 (five models, same
     configuration); the baselines use r = 0.
   - Stored per model: pickle and SHA-256, seed, parameters, fitted preprocessing parameters
     (scaler means/scales, input scale), diagnostics, convergence warnings, fit time and peak
     memory. Outputs are immutable and the stage is resumable.
   - GP `FAILED_NONFINITE`: one controlled retry with the same seed, then the seed is recorded as
     failed. It is never substituted.
2. **`vitgp final freeze`** writes the final-evaluation manifest. It contains the hashes of the
   final-evaluation code (of the imported package), the configuration and search grids, every
   selection record and model file, plus all seeds, metric and threshold definitions, the prediction
   format, the Protocol B procedure, the bootstrap configuration, the failure policy, the authorised
   purposes and the ledger state (6 entries). The manifest is then committed.
3. **`vitgp final evaluate`** runs once. Gates, all checked before any restricted access:
   - no predictions exist yet;
   - the Git tree is clean;
   - the original freeze is intact;
   - every final-manifest hash matches;
   - the configuration is unchanged;
   - the ledger is unchanged.

   It then opens the test index, the test embeddings and the Protocol B mask through the guarded
   loaders with purpose `final_evaluation` (three ledger entries). It checks id alignment, 20,000
   rows and exactly 378 excluded images, and writes the predictions
   (`predictions/<family>__r<rep>.csv`: `image_id,label,score,pred,protocol_b_excluded`) before any
   metric. Any error after test access stops the run with all artifacts preserved. An existing
   predictions directory blocks every re-run.
4. **`vitgp final report`** builds the publication tables and figures from stored results only.

## Metrics, thresholds, aggregation

- Metrics come from `vitgp.evaluation.metrics.binary_metrics`, with FAKE = 1. ROC-AUC is computed
  on the continuous score: `predict_proba[:, 1]` for MLP, RF and GP (for GP this is the sigmoid of
  the program output), `decision_function` for LinearSVC.
- Labels come from the estimator's `predict`: probability argmax (threshold 0.5) or LinearSVC
  decision > 0. No threshold is tuned.
- GP: all five seeds are reported. The aggregate is the mean and SD over seeds; there is no
  best-seed selection and no ensemble.

## Uncertainty (assumptions and limitations)

- **Test-sample uncertainty**: stratified percentile bootstrap (2,000 resamples, class counts
  preserved). Seeds: `derive_seed(master, "final_bootstrap")` for Protocol A and
  `derive_seed(master, "final_bootstrap", "B")` for Protocol B. Every model uses the same resample
  indices, so comparisons are paired. The intervals treat test images as i.i.d. draws from the
  test distribution; they ignore training-set and training-seed randomness and the dependence
  introduced by near-duplicates.
- **GP versus baselines on the test set**: the bootstrap distribution of GP(mean over the five
  seeds) − baseline is computed on the same resamples, with two-sided percentile-bootstrap
  p-values Holm-adjusted over the three baselines. This is exploratory and conditional on the five
  trained GP models.
- **Training-seed variability** is reported separately (SD over GP seeds) and is not part of the
  bootstrap intervals.
- **CV statistics** (`docs/protocol.md` §10): Nadeau-Bengio corrected resampled-t intervals and
  tests over five correlated folds, Holm-adjusted over the three baselines per protocol. These are
  exploratory. They assume approximately normal fold differences and that the variance correction
  captures training-set overlap.
- Protocol A vs C is never paired by fold index. Protocol A vs B uses the same predictions on
  nested test sets, so the two are not independent samples.

## Clarifications of `docs/protocol.md` §7 (recorded before test access)

`docs/protocol.md` §7 did not fix the following details. They were fixed in the final
configuration and manifest before any test access. They are recorded here as clarification D-7
and not in `docs/deviations.md`, because that file belongs to the Scenario C freeze and must stay
unchanged. Baselines use one final seed
(r = 0, as in the primary nested estimate); the selection candidates share the r = 0 model seed;
Protocol B gets its own bootstrap seed; bootstrap intervals are computed for ROC-AUC, accuracy,
F1 and balanced accuracy.
