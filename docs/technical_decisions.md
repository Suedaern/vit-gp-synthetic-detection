# Technical Decisions

Status: PHASE 0 approved with decisions (2026-11-21); §1, §2, §3, §5, §8 and §10 verified or
implemented in PHASE 1. Each decision lists its rationale, alternatives, and how unverified
assumptions will be checked.

## Approved decisions (2026-11-21)

| Topic | Decision |
|---|---|
| ViT checkpoint | `google/vit-base-patch16-224`; exact revision pinned before extraction; final normalised CLS token (768-d); no pooler, no classification head; frozen encoder; eval mode; no gradients; checkpoint-specific preprocessing; same embeddings for all classifiers; no extra checkpoints in the primary experiment. Verified experimentally in PHASE 3. |
| SVM | Linear SVM (`LinearSVC` or justified alternative) on full data is the primary SVM baseline; ROC-AUC from the decision function, no calibration. RBF SVM: controlled feasibility assessment (PHASE 4). Nyström + linear classifier: optional nonlinear baseline. |
| GP fitness | Binary log loss (verified: the only classifier metric in gplearn 0.4.3). |
| GP function set | `("add", "sub", "mul", "div", "abs", "neg")`; semantics verified (`compatibility_report.md` §4.9). |
| Model selection | Mean CV ROC-AUC. Also reported: F1, accuracy, precision, recall, confusion matrix. |
| Budget | Stratified 5-fold CV, ≥ 5 GP seeds target; smoke → pilot → main; main matrix frozen after pilots; no fixed total committed. |
| Dataset | Official Kaggle CIFAKE; Kaggle API + manual fallback; version + archive checksum recorded; credentials never stored (PHASE 2). |
| Dependency stack | Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, gplearn 0.4.3 (verified in PHASE 1; the proposed scikit-learn 1.5.x pin was unnecessary). |

## 0. Observed environment (inspected 2026-11-21, read-only)

| Item | Observation |
|---|---|
| OS | Windows 10 Home 22H2 (10.0.19045) |
| CPU | Intel Core i5-10300H, 4 cores / 8 threads |
| RAM | 15.9 GB total, ~7.7 GB free at inspection time |
| GPU | NVIDIA GeForce GTX 1650, 4 GB VRAM, driver 552.44 (CUDA 12.4 runtime support); Turing TU117, compute capability 7.5, no Tensor Cores, no bf16/TF32 |
| Disk | C: ~669 GB free; D: ~222 GB free |
| Python | 3.13.3 (default), 3.12 and 3.10 also installed; no conda |
| Git | 2.47.1 |

Implications: embedding extraction is feasible on the GTX 1650 in fp32 with moderate batch sizes; CPU parallelism for GP/RF is limited to ~4–8 workers; RAM requires float32 embeddings and care with joblib copies.

## 1. Python version

**Decision:** Python **3.12** (64-bit), in a project-local virtual environment (`py -3.12 -m venv .venv`).

**Rationale:** 3.12 is installed, well supported by PyTorch, NumPy, pandas and scikit-learn wheels. The binding constraint is gplearn + scikit-learn compatibility (§3), which is better established on 3.12 than on 3.13. 3.13 would remain a supported target only if CI shows the pinned stack works there.

**PHASE 1 status:** implemented: `requires-python = ">=3.12,<3.13"`, project-local `.venv` created with `py -3.12` (CPython 3.12.3).

**Alternatives:** 3.11 (very safe, but not installed); 3.13 (installed default, higher risk of missing wheels for an older pinned scikit-learn).

## 2. Libraries

| Purpose | Library | Notes |
|---|---|---|
| Arrays / tables | numpy, pandas, pyarrow | Parquet for indices/results, `.npy` for embeddings |
| Configuration | pydantic v2 + PyYAML | Typed schema, validation errors before compute |
| Images | Pillow | Version recorded (JPEG decoding can differ across libjpeg builds) |
| Deep learning | torch, transformers (+ safetensors) | CUDA wheel from the PyTorch index (§7) |
| GP | gplearn | Primary, subject to verification (§3) |
| Baselines | scikit-learn | MLP, RF, SVM, metrics, StratifiedKFold, Pipeline |
| Statistics | scipy | Tests; statsmodels only if a needed test is missing |
| Expression display | sympy | Optional, display only |
| Profiling | psutil | Process + child memory, hardware info |
| Plots | matplotlib | Publication figures |
| Dev | pytest, pytest-cov, ruff, (mypy optional) | |
| Data acquisition | kaggle (optional extra) | Only if the user uses the Kaggle API |

CLI uses stdlib `argparse` to avoid an extra dependency. No Hydra, MLflow, DVC, or databases by default (§5).

## 3. Dependency compatibility considerations

- **gplearn ↔ scikit-learn — RESOLVED in PHASE 1.** The PHASE 0 premise (gplearn 0.4.2 as the latest release, incompatible with scikit-learn ≥ 1.6, hence a 1.5.x pin) was outdated. gplearn **0.4.3** requires scikit-learn ≥ 1.8 and uses the public `validate_data`. Verified with scikit-learn 1.9.1 and NumPy 2.5.5 by 33 smoke tests (`docs/compatibility_report.md`). No shim, fork or DEAP migration is needed. Residual risk: gplearn imports the private `sklearn.utils.validation._check_sample_weight`, so scikit-learn is bounded `<1.10` and pinned exactly via constraints.
- **scikit-learn version affects baselines** too: all four families use the same scikit-learn version, which keeps the comparison consistent.
- **NumPy 2.x — verified** compatible (2.5.5).
- **PyTorch on Windows:** PyPI provides CPU-only wheels for Windows; CUDA wheels come from `https://download.pytorch.org/whl/cu1xx`. The CUDA build must be ≤ the driver's supported CUDA version (12.4). Installation instructions will document both CPU and CUDA variants; the lock file records which was installed.
- **joblib/loky on Windows:** process-based parallelism requires `if __name__ == "__main__":` guards in entry points; covered by CLI design.
- **Locking (implemented):** `requirements/constraints-py312.txt` (exact versions from `pip freeze --exclude-editable` of the tested Windows environment), applied with `pip install -c`. Constraints rather than requirements, so platform-specific entries (e.g. `colorama`) are harmless on Linux. A clean re-install reproduced identical versions. Ubuntu is verified only by CI (not yet executed remotely). PyTorch CPU/CUDA variants will get separate constraint files in PHASE 3, because one lock is not portable across CPU-only and CUDA environments. `pyproject.toml` holds compatible ranges; `gplearn==0.4.3` is exact.

## 4. ViT checkpoint selection

**Criteria:**
1. Architecture is exactly ViT-Base, patch 16, 224×224 input, 768-d hidden size.
2. Publicly available, widely cited, permissive licence.
3. Available with immutable revisions (Hugging Face commit hash) and safetensors weights.
4. Pretraining data predates Stable Diffusion (no exposure to SD-generated images).
5. Preprocessing is documented in the processor config.
6. Chosen *a priori*; not selected by looking at CIFAKE results (avoids test-informed choices and checkpoint "shopping").

**Approved (2026-11-21):** `google/vit-base-patch16-224` (ImageNet-21k pretraining, ImageNet-1k fine-tuning) via `transformers.ViTModel`, revision pinned to a commit hash before extraction. No additional checkpoints in the primary experiment (the `-in21k` variant is not used).

**To verify in PHASE 3 (no downloads in PHASE 0):**
- Processor: resize to 224 with the documented resample filter, rescale 1/255, normalise with mean = std = (0.5, 0.5, 0.5) (expected for Google ViT checkpoints).
- Output: `last_hidden_state` shape `(B, 197, 768)`; CLS = index 0; final LayerNorm already applied in `ViTModel`.
- Pooler: for the 1k-fine-tuned checkpoint, pooler weights may be **absent and randomly initialised** when loading `ViTModel` — the loader warning is captured and the pooler is never used. We load with `add_pooling_layer=False`.
- Determinism: same image → same embedding for repeated runs; embedding differences between batch sizes and between CPU and CUDA quantified (expected ~1e-5 relative) and documented. Because a single cache is used by all models, these differences cannot affect the comparison.

## 5. Experiment tracking strategy

**Decision:** filesystem-based tracking — one directory per run with `manifest.json`, `config.resolved.yaml`, `status.json`, `metrics.json`, `measurements.json`, `environment.json`, structured logs; an append-only `runs_index.jsonl`; aggregated Parquet tables rebuilt from run directories.

**PHASE 1 implementation (`vitgp.tracking`):** a single atomically rewritten `manifest.json` per run holds schema version, run id, name, status (RUNNING / COMPLETED / FAILED / INTERRUPTED), start/finish timestamps, full config, config hash, seed and seed scheme, Git provenance, environment report, owning process (pid, hostname, creation time), metrics, artifact digests and error details; `log.jsonl` captures run logs. Further files (predictions, GP history) are registered as hashed artifacts by later phases. A killed process leaves its run RUNNING; `reconcile_stale_runs` marks it INTERRUPTED once the owning process is gone. Terminal manifests are immutable; metrics and artifacts cannot be overwritten. The aggregated results index is introduced in PHASE 6.

**Rationale:** zero infrastructure, works offline on Windows/Linux, transparent, easy to archive with a paper, trivially diffable. All required provenance fields (RPR-1) fit in JSON.

**Alternatives:** MLflow (UI and comparison features, but a server/DB and extra dependencies, Windows path quirks); Weights & Biases (cloud, account, violates no-cloud constraint); Sacred/Hydra (heavier config systems than needed); SQLite (good for concurrent writers; can be added later as an index if `jsonl` becomes limiting).

## 6. Caching strategy

- **Cache key:** `cache_id = sha256(dataset_index_hash, checkpoint_id, revision, representation, preprocessing_params, dtype, torch/transformers major versions)`[:16]. A change to any component produces a new cache, never overwrites.
- **Format:** sharded `.npy` files (e.g. 5,000 images per shard) with per-shard `*.done` markers containing shard hash; consolidated into `train/embeddings.npy` (memmap-able, float32) and `train/index.parquet` (row-aligned `image_id`, `label`), same for `test/`.
- **Resume:** on restart, shards with a valid `.done` marker and matching hash are skipped; incomplete shards are recomputed.
- **Verification on load:** SHA-256 of arrays vs. manifest, shape `(n, 768)`, dtype, all finite, `image_id` order equals the dataset index order for that split, label equality with the index.
- **Atomicity:** write to a temp file in the same directory, then `os.replace`.
- **Model weights:** standard Hugging Face cache (`HF_HOME` configurable); the commit hash is recorded; optional `local_files_only=True` after first download for offline reproducibility.

## 7. CPU/GPU execution strategy

- **Feature extraction:** CUDA if available and configured (`device: auto|cpu|cuda`), fp32 (GTX 16-series has a history of fp16 instabilities and no Tensor Cores; fp16 offers limited speed-up). Batch size configurable (initial guess 64–128 for 4 GB at 224×224 in inference mode; determined by a PHASE 3 probe that catches OOM and halves). `torch.backends.cudnn.benchmark = False`, deterministic algorithms where available. DataLoader workers configurable (Windows: start with 2–4; uses spawn).
- **Classifiers:** CPU only. gplearn and scikit-learn are CPU libraries. `n_jobs` configurable; BLAS threads limited (`OMP_NUM_THREADS`, via `threadpoolctl`) to avoid oversubscription when joblib parallelism is used. **Defaults (implemented): `n_jobs=1`, `blas_threads=1`** as the reproducibility reference; `n_jobs=-1` is not accepted by the schema; `vitgp config validate` rejects `n_jobs × blas_threads >` logical cores and warns when all cores are used. Higher values only after measured pilots.
- **Timing comparability:** CPU and GPU timings are reported in separate tables, never directly compared as "model A faster than model B" across devices. Run-level hardware state (power plan, AC power, other load) is logged as far as observable; laptop thermal throttling is a documented limitation.
- **Resource limits:** configuration provides `max_workers`, `blas_threads`, `batch_size`, `memory_guard_gb` (refuse to start if available RAM is below a threshold).

## 8. Reproducibility mechanics

- Master seed → `SeedSequence` → per-(stage, model, config, fold, repetition) seeds; seeds stored in every manifest.
- Fold file and embedding cache identified by hash; hash mismatch aborts.
- Git commit + dirty flag recorded; final-test runs require a clean tree.
- `environment.json` per run: `pip freeze`, Python, OS, CPU model, RAM, GPU model, driver, CUDA/cuDNN versions, thread settings.
- Determinism tests in CI: same seed → identical GP program string and identical metrics on toy data; `n_jobs=1` vs `n_jobs=2` equivalence for gplearn.

## 9. Alternatives and trade-offs (summary)

| Decision | Chosen | Main alternative | Trade-off |
|---|---|---|---|
| GP library | gplearn | DEAP | gplearn: sklearn API, fast to integrate, but unmaintained, no depth limit; DEAP: full control (depth limits, multi-objective NSGA-II for true Pareto search), more code |
| Multi-objective GP | Not in primary study (parsimony sweep) | NSGA-II on (loss, size) | Sweep answers RQ2 as posed; MOGP could be a future extension |
| MLP | sklearn `MLPClassifier` (CPU) | PyTorch MLP on GPU | sklearn: same API, simpler, deterministic on CPU; PyTorch: faster, more flexible, adds complexity |
| SVM | `LinearSVC` on full data (primary); RBF `SVC` feasibility assessment; optional Nyström | exact RBF `SVC` on full data; ThunderSVM / cuML (GPU) | exact RBF is likely infeasible at 80k × 768 per fold on a laptop; GPU SVM libraries have poor Windows support and add fragile dependencies |
| Config | pydantic + YAML | Hydra | Hydra is powerful for sweeps but heavier and has its own working-directory semantics |
| Tracking | files + JSON | MLflow | see §5 |
| Embedding format | `.npy` + Parquet index | HDF5 / Zarr | `.npy` is simplest, memmap-able; HDF5 adds a dependency and locking issues on Windows |
| Representation | CLS token | mean-pooled patch tokens | CLS is standard for ViT classification; mean pooling could be an ablation |
| CLI | stdlib `argparse` | Typer/Click | no extra dependency; sufficient for few commands |
| Lock format | pip constraints file | uv / pip-tools lock | constraints work with plain pip and tolerate platform-only packages |

## 10. Configuration semantics (implemented in PHASE 1)

- **Format and safety:** YAML parsed with a `SafeLoader` subclass that also rejects duplicate keys;
  arbitrary Python tags are refused.
- **Schema:** Pydantic v2, `extra="forbid"`, `strict=True`, frozen models, no defaults (the committed
  YAML is the single source of truth). Errors list each field path with a readable reason.
- **Paths:** stored as project-relative POSIX strings. Backslashes are normalised to `/`, while
  absolute paths, drive letters, `~` and `..` are rejected. They are resolved against the project
  root only at runtime. Absolute paths are never hashed, so the configuration and its hash are
  identical across Windows and Linux and across checkout locations.
- **Hash:** SHA-256 of canonical JSON (sorted keys, no whitespace, ASCII, finite numbers only) of
  `{"config_hash_version": 1, "config": <all sections except logging>}`. `logging` is excluded
  because it does not influence results; `resources` is included because thread counts can affect
  floating-point results.
- **Seeds:** scheme `vitgp-seedseq-v1`: `SeedSequence(entropy=master_seed, spawn_key=sha256-derived
  words of type-tagged names)`. Seeds are name-based, so they are independent of the order in which
  experiments are added. The scheme name is recorded in every run manifest.
- **Credentials:** never part of the configuration. Environment reports only include an allow-list
  of thread and device variables.

## 11. PHASE 1 review decisions and PHASE 2 implementation choices

Approved after PHASE 1: `parsimony_coefficient="auto"` excluded; documented gplearn behaviour
preserved; no third-party code changes; non-finite GP fitness = critical risk with fail-closed
detection before GP experiments; no custom fitness wrapper without design review; no remote
repository/push/PR.

| Choice | Decision | Alternative | Reason |
|---|---|---|---|
| Config | schema v2 adds required `dataset`, `audit`, `cv` sections; `label_map` fixed to {REAL: 0, FAKE: 1} by the schema | defaults in code | one versioned source of truth |
| Image library | Pillow 13 (full decode, `LOAD_TRUNCATED_IMAGES=False`) | OpenCV | smaller, pure-wheel, sufficient |
| Figures | matplotlib (Agg) | Pillow drawing | needed again in PHASE 7 |
| Perceptual hash | own 64-bit DCT pHash (imagehash definition, tested against an independent re-implementation) | `imagehash` package | avoids a dependency; definition documented |
| Near-duplicate search | exact multi-index Hamming search | brute force O(n²) / approximate LSH | exact and fast enough for 100k |
| Index/fold format | CSV (stdlib), LF, sorted | Parquet | no pandas/pyarrow dependency; human-readable; ~25 MB |
| Artifact integrity | staged directories + manifest with per-file SHA-256 | database | atomic, verifiable, offline |
| Kaggle access | official `kaggle` CLI as an optional, user-installed tool invoked as a subprocess | HTTP API client | credentials handled only by the official tool |
| Test isolation | restricted loader + purpose allow-list + append-only ledger + source-scan test | convention only | enforceable and auditable |

## 12. PHASE 3 decisions

| Choice | Decision | Reason / evidence |
|---|---|---|
| PyTorch build | 2.14.1+cu126 | empirically works on driver 552.44 (CUDA ≤ 12.4) via minor-version compatibility; native sm_75 kernels |
| Transformers | 5.24.0 (`ViTModel` children: embeddings, layers, layernorm) | current release; API verified with a tiny model before use |
| Weights format | `model.safetensors` only | no pickle loading; SHA-256 equals Hub LFS hash |
| Processor | `ViTImageProcessorPil` (explicit) | default `ViTImageProcessor` now prefers a torchvision backend; PIL path equals the manual formula exactly |
| Attention | `eager` | reference implementation; avoids SDPA kernel selection differences |
| Precision | FP32, TF32 disabled | primary experiment; GTX 1650 has no Tensor Cores |
| Batch size | 32 | GPU-bound (≈ 37 img/s for 4–96); 806 MiB reserved, ~4× headroom |
| Cache identity | includes device, batch size, library versions | measured non-bitwise differences across batch sizes (5e-6) and devices (1.7e-5) |
| Locks | core constraints without torch + `requirements/torch-cu126.txt` / `torch-cpu.txt` | one lock is not portable across CUDA/CPU |
| Protocol C splitter | `StratifiedGroupKFold(5, shuffle=True)` over pixel-SHA-256 groups | keeps exact duplicates together; balance tolerance pre-registered (0.2 % of class size) |

## Revision history

- 2026-11-21 (PHASE 3): §12 added.

- 2026-11-21 (PHASE 2): §11 added.

- 2026-11-21: Approved decisions table added; gplearn/scikit-learn compatibility resolved (gplearn 0.4.3 + scikit-learn 1.9.1); locking, tracking, resource defaults and configuration semantics updated to the PHASE 1 implementation; checkpoint fixed.
