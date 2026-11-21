# Methodological deviations

Every departure from the methodology fixed in `docs/experiment_protocol.md` and
`docs/technical_decisions.md` is recorded here with its justification and approval status.

| ID | Date | Deviation | Justification | Status |
|---|---|---|---|---|
| D-1 | 2026-11-21 | GP inputs: `StandardScaler` followed by a fixed factor 0.1 (`input_scale`) instead of unit-variance inputs | PHASE 5 pilots: with unit-scale inputs the log-loss landscape collapses to 1-5 node programs at every parsimony value (sigmoid saturation); 0.1 restores non-trivial programs. **Pilot-informed on outer fold 0** (`docs/protocol.md` §6) | approved (PHASE 6A instruction) |
| D-2 | 2026-11-21 | GP tournament size 3 (gplearn default 20) | PHASE 5 pilots S2/S3 on outer fold 0: tournament 20 with small populations converges prematurely; pilot-informed | proposed with Scenario C (`docs/protocol.md` D1) |
| D-3 | 2026-11-21 | Untuned RBF SVM analysis without training-set metrics (`train_metrics: false`) | kernel prediction on 80k training rows costs ~20 min per unit for a diagnostic-only number | proposed (`docs/protocol.md` D7) |
| D-4 | 2026-11-21 | GP seed replicates conditional on the repetition-0 selection (selection not repeated per seed) | repeating the nested search for every seed (Scenario A) costs ~6×; Scenario C keeps five seeds per protocol | proposed (`docs/protocol.md` §4, D8) |
