# Methodological deviations

Every departure from the methodology fixed in `docs/experiment_protocol.md` and
`docs/technical_decisions.md` is recorded here with its justification and approval status.

| ID | Date | Deviation | Justification | Status |
|---|---|---|---|---|
| D-1 | 2026-11-21 | GP inputs: `StandardScaler` followed by a fixed factor 0.1 (`input_scale`) instead of unit-variance inputs | PHASE 5 pilots: with unit-scale inputs the log-loss landscape collapses to 1-5 node programs at every parsimony value (sigmoid saturation); 0.1 restores non-trivial programs. **Pilot-informed on outer fold 0** (`docs/protocol.md` §6) | approved (PHASE 6A instruction) |
| D-2 | 2026-11-21 | GP tournament size 3 (gplearn default 20) | PHASE 5 pilots S2/S3 on outer fold 0: tournament 20 with small populations converges prematurely; pilot-informed | approved (PHASE 6A review, Scenario C) |
| D-3 | 2026-11-21 | Untuned RBF SVM analysis without training-set metrics (`train_metrics: false`) | kernel prediction on 80k training rows costs ~20 min per unit for a diagnostic-only number | approved (PHASE 6A review) |
| D-4 | 2026-11-21 | GP seed replicates conditional on the repetition-0 selection (selection not repeated per seed) | repeating the nested search for every seed (Scenario A) costs ~6×; Scenario C keeps five seeds per protocol | approved (PHASE 6A review) |
| D-5 | 2026-11-21 | Population audit enabled (`audit_rows 1000`) in the main GP experiments | measures non-finite/saturated candidate outputs, which the fitness check cannot see; diagnostic only, evolution unchanged (tested), overhead ~2 % | approved (PHASE 6A review) |
| D-7 | 2026-11-24 | PHASE 7 details not fixed by `docs/protocol.md` §7: baselines with one final seed (r = 0); selection candidates share the r = 0 seed; separate Protocol B bootstrap seed; bootstrap CIs for ROC-AUC, accuracy, F1, balanced accuracy (`docs/final_evaluation.md`) | specification needed to implement §7; fixed in the frozen final configuration and manifest before any test access | approved (PHASE 7 instruction) |
| D-6 | 2026-11-21 | Protocol A GP seed replicates by an explicit seed study that reuses sweep units only after field-by-field verification (otherwise executed) | replaces the implicit use of sweep results; no claim of five repetitions without five valid matching fits | approved (PHASE 6A review) |
