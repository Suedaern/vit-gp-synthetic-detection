# Compatibility Report (PHASE 1)

Date: 2026-11-21. Machine: Windows 10 22H2 x64, Intel i5-10300H, CPython 3.12.3.
Scope: dependency compatibility of the core research stack and the verified behaviour of
`gplearn.genetic.SymbolicClassifier`. All statements below are backed either by the installed
source code (file:line references are to gplearn **0.4.3** as installed in `.venv`) or by an
automated test in `tests/smoke/test_gplearn_compat.py`. These are compatibility smoke tests on a
400-sample synthetic dataset, **not research results**.

## 1. Result summary

| Gate | Result |
|---|---|
| Python 3.12 + NumPy + SciPy + scikit-learn + gplearn + Pydantic + PyYAML + psutil + pytest + Ruff install together | **PASS** |
| `pip check` | **PASS** ("No broken requirements found") |
| Clean re-install from `requirements/constraints-py312.txt` in a fresh venv reproduces identical versions | **PASS** |
| All 15 compatibility checks for `SymbolicClassifier` | **PASS** |
| Same seed, `n_jobs=1` → identical program, fitness history and predictions | **PASS** |
| `n_jobs=2` identical to `n_jobs=1` (programs, history, predictions) | **PASS** (this machine) |
| `warm_start` staged run identical to a single run | **PASS** |
| pickle / joblib round-trip preserves predictions bit-exactly | **PASS** |

Gate status: **satisfied**. No library source was modified; no dependency override was needed.

## 2. Exact installed versions (tested)

| Package | Version | Role |
|---|---|---|
| CPython | 3.12.3 | interpreter |
| numpy | 2.5.5 | core |
| scipy | 1.18.1 | core |
| scikit-learn | 1.9.1 | core |
| gplearn | 0.4.3 | core (pinned exactly) |
| joblib | 1.6.0 | core (gplearn/sklearn parallelism) |
| threadpoolctl | 3.8.0 | core (BLAS thread limits) |
| pydantic / pydantic_core | 2.14.4 / 2.50.5 | core (configuration) |
| PyYAML | 6.0.4 | core (configuration) |
| psutil | 7.2.2 | core (environment, process identity) |
| pytest / pytest-cov / coverage | 9.2.0 / 7.1.0 / 7.17.4 | dev |
| ruff | 0.17.6 | dev |

Transitive: annotated-types 0.8.0, cloudpickle 3.1.3, colorama 0.4.6 (Windows, via pytest),
iniconfig 2.3.1, narwhals 2.29.0, packaging 26.3, pluggy 1.7.0, Pygments 2.21.0,
typing-inspection 0.4.5, typing_extensions 4.16.0. Full list: `requirements/constraints-py312.txt`.

Not installed in PHASE 1 (by design): torch, transformers, kaggle.

## 3. Dependency resolution findings

### 3.1 The PHASE 0 assumption was wrong, and the simpler option works

PHASE 0 assumed gplearn 0.4.2 (2022) was the latest release and was incompatible with
scikit-learn ≥ 1.6, so it proposed pinning scikit-learn 1.5.x. Investigation showed:

- **gplearn 0.4.3** is available. Its metadata declares `Requires-Python >=3.11`,
  `Requires-Dist: scikit-learn>=1.8.0`, `joblib>=1.3.0`.
- It uses the public `sklearn.utils.validation.validate_data` (genetic.py:27, 294, 326, 875,
  1174, 1496) instead of the removed `BaseEstimator._validate_data`.
- A probe in an isolated throw-away venv with the newest releases (scikit-learn 1.9.1,
  NumPy 2.5.5) fitted `SymbolicClassifier` without errors or warnings.

Decision: use the current releases (scikit-learn 1.9.1, NumPy 2.x). The 1.5.x pin is **not**
needed and was not adopted. `pyproject.toml` allows `scikit-learn>=1.8,<1.10` (compatibility
intent); exact tested versions are fixed by the constraints file.

### 3.2 Known limitations and private-API dependencies

| Item | Detail | Risk / mitigation |
|---|---|---|
| gplearn private import | genetic.py:24 imports `sklearn.utils.validation._check_sample_weight` (private sklearn API) | A future scikit-learn could break gplearn. Mitigation: scikit-learn upper bound `<1.10`, exact constraint, compat suite must pass before any upgrade. |
| vitgp uses gplearn private API | `SymbolicClassifier._program`, `._programs`, `_Program.raw_fitness_`, `.fitness_`, `.length_`, `.depth_`, `.program`, `gplearn.functions._Function`, `gplearn.fitness._fitness_map`, `gplearn.functions._function_map` | No public API exposes the fitted tree or per-individual fitness. Dependency is isolated in `vitgp/gp/inspect.py` and the smoke tests; `gplearn==0.4.3` is pinned exactly. |
| gplearn maintenance | Single upstream maintainer; infrequent releases | Pin exactly; re-run the compat suite on any change. |
| Parallel determinism | Verified only on this Windows machine with joblib/loky 1.6.0 | CI repeats the test on Ubuntu and Windows (once executed remotely). `n_jobs=1` remains the reproducibility reference. |
| Platform locks | One constraints file, generated on Windows | Used as constraints (not requirements). All pinned packages publish wheels for both Windows and Linux for CPython 3.12, but Ubuntu installation is **unverified** until CI runs remotely. CUDA/PyTorch locks will be separate (PHASE 3). |
| Bitwise reproducibility | Not claimed across OS / BLAS / library versions | Only same-machine, same-environment equality is tested. |

## 4. Verified gplearn semantics (source evidence + tests)

### 4.1 Raw fitness

- `_Program.raw_fitness` (`_program.py:441-467`): `y_pred = execute(X)`; if a transformer is set
  `y_pred = transformer(y_pred)`; returns `metric(y, y_pred, sample_weight)`.
- For `SymbolicClassifier` the only accepted metric is `'log loss'` (`genetic.py:372-375`); the
  default transformer is `'sigmoid'` (`genetic.py:423-424`, `functions.py:147-150`).
- `_log_loss` (`fitness.py:140-145`): probabilities clipped to `[1e-15, 1-1e-15]`, weighted mean of
  `-(y log p + (1-y) log(1-p))`.
- Evaluation rows (`genetic.py:136-152`): with `max_samples=1.0` all training rows have weight 1
  and no OOB fitness is computed. **Observed:** the attribute `oob_fitness_` is then *not created at
  all*, and `run_details_['best_oob_fitness']` is NaN.
- Tests: `test_05b_raw_fitness_is_training_log_loss` (raw fitness equals an independent log-loss
  implementation on all training rows, rel. 1e-12).

### 4.2 Optimisation direction

- `_Fitness.sign = 1 if greater_is_better else -1` (`fitness.py:46`); `log_loss` is defined with
  `greater_is_better=False` (`fitness.py:159-160`). **Log loss is minimised; sign = -1.**
- Test: `test_10a_log_loss_is_minimised`.

### 4.3 Parsimony penalty

- `_Program.fitness` (`_program.py:469-487`):
  `penalty = parsimony_coefficient * len(program) * metric.sign`; returns `raw_fitness_ - penalty`.
- For log loss (sign = -1): **penalised fitness = raw log loss + c · node_count**. It is
  minimised, so the penalty works in the intended direction for a fixed coefficient c ≥ 0.
- The PHASE 0 formula (`raw − c·length·sign`) is literally correct, but must be read with
  sign = -1. Describing it as "loss − c·length" would be wrong.
- Length used by the penalty = `len(program)` = all nodes (functions + feature terminals + constants).
- Tests: `test_10b_penalised_fitness_formula` (c ∈ {0, 0.001, 0.05}, every program of the final
  population), `test_10c_reported_fitness_is_raw_not_penalised`.

### 4.4 `parsimony_coefficient='auto'` — observed problem for minimised metrics

- Source (`genetic.py:507-512`): `c = np.cov(length, fitness)[1, 0] / np.var(length)` using **raw**
  fitness, then `fitness_ = raw - c·length·sign`.
- For a minimised metric this yields `fitness_ = raw + c·length` with `c = cov(l, raw)/var(l)`, hence
  `cov(l, fitness_) = cov(l, raw)·(1 + N/(N−1))` (`np.cov` uses ddof=1, `np.var` ddof=0).
  The covariance between length and fitness is **roughly doubled instead of removed**, the opposite
  of the covariant-parsimony intent (Poli & McPhee). In the common bloat situation (longer programs
  have lower loss, cov < 0) the 'auto' coefficient is negative and *rewards* length.
- Test: `test_10e_auto_parsimony_amplifies_covariance_for_minimised_metrics` (exact relation verified).
- Consequence: `'auto'` is **excluded** from the planned parsimony arms unless the research team
  decides otherwise. No library change was made.

### 4.5 Tournament selection

- `_tournament` (`genetic.py:60-68`): draws `tournament_size` contenders with replacement and picks
  `argmin` (minimised metric) of the **penalised** `fitness_`.
- Each new individual is created by crossover / subtree / hoist / point mutation / reproduction
  according to cumulative probabilities (`genetic.py:81-117`, `381-390`); the remaining probability
  mass (1 − sum of the four) is reproduction.
- Test (mechanism demonstration only): `test_10d_extreme_parsimony_shrinks_population` — with
  c = 10 per node average length falls across generations. This does **not** show that moderate
  parsimony always yields smaller final programs; no such claim is made.

### 4.6 Final program selection

- `genetic.py:596-601`: `self._program = self._programs[-1][argmin(fitness)]`, where `fitness` is the
  list of **raw** fitness values of the **final generation** (`genetic.py:504`).
- Therefore the final model is: best *unpenalised training log loss* in the *last generation*.
  Not a hall of fame over all generations; not the best penalised individual; not selected by any
  validation data.
- `run_details_['best_fitness']` is the raw fitness of the best-raw individual per generation
  (`genetic.py:533-543`).
- Tests: `test_11_final_program_is_best_raw_in_last_generation`,
  `test_11b_selection_ignores_penalty_and_earlier_generations`.

### 4.7 Four distinct quantities (must not be used interchangeably)

| Quantity | Definition | Where |
|---|---|---|
| Raw evolutionary fitness | training log loss of sigmoid(program) on in-bag rows | `_Program.raw_fitness_` |
| Parsimony-adjusted fitness | raw + c · node_count (log loss) | `_Program.fitness_`, used only by tournaments |
| Final individual selection criterion | min raw fitness within the final generation | `genetic.py:596-601` |
| External CV ROC-AUC | ROC-AUC of `predict_proba[:, 1]` on the held-out fold | computed by vitgp (PHASE 4/5), never by gplearn |

### 4.8 Program length and depth

- `length_ = len(program)` (`_program.py:338-340, 669`).
- `depth_` (`_program.py:323-336, 668`): counts edges on the longest root-to-leaf path; a lone
  terminal has depth 0.
- vitgp re-implements both independently (`vitgp/gp/inspect.py`, iterative, no recursion limit) and
  checks equality against gplearn for every program of a final population
  (`test_07_length_and_depth_match_gplearn`). Feature indices are cross-checked against the printed
  expression (`test_08_feature_indices_are_reliable`).

### 4.9 Function set semantics (`function_set=("add","sub","mul","div","abs","neg")`)

| Name | Arity | Implementation (`functions.py`) | Protection |
|---|---|---|---|
| add | 2 | `np.add` (153) | none |
| sub | 2 | `np.subtract` (154) | none |
| mul | 2 | `np.multiply` (155) | none |
| div | 2 | `_protected_division` (124-127, 156): `x1/x2` if `abs(x2) > 0.001` else `1.0` | division by near-zero only |
| abs | 1 | `np.abs` (161) | n/a |
| neg | 1 | `np.negative` (159) | n/a |

Tests: `test_09b_function_semantics`, `test_09c_protected_division` (boundary `|x2| = 0.001` → 1.0).

**Overflow is not protected** (`test_09d_overflow_is_not_protected`): `mul` can overflow to ±inf and
`sub(inf, inf)` gives NaN. The sigmoid maps ±inf to 1/0, but NaN propagates.

### 4.10 NaN hazard in selection (observed, not yet seen in practice)

- A NaN program output gives NaN log loss (`test_09e_nan_predictions_give_nan_fitness_and_win_argmin`).
- gplearn selects with `np.argmin` (tournament `genetic.py:67`, final `genetic.py:601`), and
  `np.argmin([0.5, nan, 0.3]) == 1`: NumPy returns the first NaN. A NaN-fitness program would
  therefore **win** tournaments and final selection.
- Likelihood on standardised embeddings is low but non-zero for bloated trees (chained `mul`/`div`
  amplification). PHASE 5 must monitor non-finite raw fitness per generation and in the final
  program; any mitigation (e.g. a custom fitness via the public `gplearn.fitness.make_fitness` that
  maps non-finite values to a large finite loss) changes the method and requires approval.

### 4.11 Expression size limits

- Parameters (pinned in `test_public_parameter_surface_is_pinned`): there is **no** `max_depth`,
  `max_length` or size cap. `init_depth` constrains only generation 0. After that, size is bounded
  only by selection pressure (parsimony) and hoist mutation. Bloat is therefore possible and must
  be measured in pilots.
- Early stopping: `stopping_criteria=0.0` for the classifier (`genetic.py:554-562`) means stopping
  only if training log loss ≤ 0, i.e. practically never.
- `low_memory=False` keeps only ancestors of the current population (`genetic.py:516-531`).

### 4.12 Determinism, parallelism, warm start

- Per-generation seeds are drawn from the estimator's `RandomState` **before** parallel dispatch
  (`genetic.py:486-499`), each individual uses its own seed, and results are re-concatenated in
  order (`genetic.py:502`). Consequently `n_jobs` does not affect results; verified for
  `n_jobs ∈ {1, 2}` (`test_12c_parallel_matches_serial`).
- `warm_start` discards the seeds that earlier generations consumed (`genetic.py:466-470`); a 3+2
  generation staged run equals a single 5-generation run (`test_12d_warm_start_matches_single_run`).
  This enables generation-level checkpointing in PHASE 5.
- Same seed → identical program, raw fitness, `run_details_` (excluding wall-clock times) and
  predictions (`test_12a`). Different seeds → different programs (`test_12b`).
- Reproducibility reference: `n_jobs=1` (configuration default).

### 4.13 Predictions

- `predict_proba` (`genetic.py:1155-1186`): `p1 = sigmoid(program(X))`, returns `[1-p1, p1]`.
- `predict` (`genetic.py:1188-1204`): `argmax` over the two columns; an exact tie (p1 = 0.5) maps to
  `classes_[0]`. With labels {0: REAL, 1: FAKE}, FAKE is predicted iff p1 > 0.5.
- Labels are re-encoded via `np.unique` (`genetic.py:316`); only binary targets are accepted
  (`genetic.py:299-307`).

### 4.14 scikit-learn integration

- `clone` produces an unfitted estimator with identical parameters; refitting reproduces the
  same program (`test_14_clone`).
- Works as the final step of a `Pipeline(StandardScaler, SymbolicClassifier)` and inside
  `cross_val_score` with `StratifiedKFold` (`test_15_pipeline_and_cross_validation`).

## 4b. PHASE 2 additions (image stack)

Verified on 2026-11-21 with Pillow 13.0.0 and matplotlib 3.11.2 (plus contourpy 1.4.0,
cycler 0.12.1, fonttools 4.68.0, kiwisolver 1.5.1, pyparsing 3.3.3, python-dateutil 4.0.0,
tzdata 2026.6); `pip check` passes; a clean install reproduces the constraints file.

- `ImageFile.LOAD_TRUNCATED_IMAGES` defaults to `False`; a truncated JPEG raises `OSError` on
  `load()` (used for corruption detection).
- `Image.quantization` returns tables {0: luma, 1: chroma} with 64 entries; the IJG quality-50
  luminance table sums to 3688, so the sum-ratio quality estimate is order-independent.
- `JpegImagePlugin.get_sampling` returns 0/1/2 for 4:4:4/4:2:2/4:2:0.
- `numpy.bitwise_count` (NumPy >= 2.0) is used for Hamming distances.

## 4c. PHASE 3 additions (deep-learning stack)

torch 2.14.1+cu126 (CUDA runtime 12.6, cuDNN 9.10.02), transformers 5.24.0, huggingface_hub 2.4.0,
safetensors 0.8.0, tokenizers 0.23.3; `pip check` passes. CUDA verified on the GTX 1650 (sm_75
native kernels; CPU/GPU agreement within float32 rounding). Transformers 5 notes: `ViTModel` has
no `encoder` attribute (children `embeddings`, `layers`, `layernorm`); `ViTImageProcessor`
prefers a torchvision backend, so `ViTImageProcessorPil` is used explicitly. Details:
`docs/features.md`.

## 5. Re-verification procedure

Run before any change to Python, NumPy, scikit-learn, joblib or gplearn versions:

```bash
python -m pytest -m smoke -v
```

If any test fails, the semantics in §4 may have changed; update this report and the protocol before
running experiments.
