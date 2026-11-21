# Technical Decisions

Status: PHASE 0 (planning). Each decision lists its rationale, alternatives, and how unverified assumptions will be checked.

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

- **gplearn ↔ scikit-learn (highest risk).** gplearn's latest release (0.4.2, 2022) relies on `BaseEstimator._validate_data`, which newer scikit-learn versions (≥ 1.6, to be confirmed) removed/changed. **Plan:** pin `scikit-learn` to the newest version that passes a gplearn smoke test (expected `1.5.x`), verified in PHASE 1 by a CI test that fits `SymbolicClassifier` and `SymbolicRegressor` on toy data. If no acceptable combination exists: (a) a minimal, documented compatibility shim in our package (subclass providing the missing method), (b) installing gplearn from a specific Git commit, (c) switching to DEAP (§9). The chosen route is recorded.
- **scikit-learn pin affects baselines** too: all four families use the same scikit-learn version, which keeps the comparison consistent.
- **NumPy 2.x:** verify gplearn and the pinned scikit-learn are compatible with NumPy 2; otherwise pin `numpy<2`.
- **PyTorch on Windows:** PyPI provides CPU-only wheels for Windows; CUDA wheels come from `https://download.pytorch.org/whl/cu1xx`. The CUDA build must be ≤ the driver's supported CUDA version (12.4). Installation instructions will document both CPU and CUDA variants; the lock file records which was installed.
- **joblib/loky on Windows:** process-based parallelism requires `if __name__ == "__main__":` guards in entry points; covered by CLI design.
- **Lock file:** `requirements-lock.txt` generated with `pip freeze` (or `uv pip compile` if the user prefers uv), committed; `pyproject.toml` holds compatible ranges.

## 4. ViT checkpoint selection

**Criteria:**
1. Architecture is exactly ViT-Base, patch 16, 224×224 input, 768-d hidden size.
2. Publicly available, widely cited, permissive licence.
3. Available with immutable revisions (Hugging Face commit hash) and safetensors weights.
4. Pretraining data predates Stable Diffusion (no exposure to SD-generated images).
5. Preprocessing is documented in the processor config.
6. Chosen *a priori*; not selected by looking at CIFAKE results (avoids test-informed choices and checkpoint "shopping").

**Primary recommendation:** `google/vit-base-patch16-224` (ImageNet-21k pretraining, ImageNet-1k fine-tuning) via `transformers.ViTModel`, revision pinned to a commit hash recorded at PHASE 3 time.
**Alternative:** `google/vit-base-patch16-224-in21k` (ImageNet-21k only; less class-specific features, includes a trained pooler). Either is defensible; the choice should be made by the research team before PHASE 3. A second checkpoint could be a future ablation, not part of the primary study.

**To verify in PHASE 3 (no downloads in PHASE 0):**
- Processor: resize to 224 with the documented resample filter, rescale 1/255, normalise with mean = std = (0.5, 0.5, 0.5) (expected for Google ViT checkpoints).
- Output: `last_hidden_state` shape `(B, 197, 768)`; CLS = index 0; final LayerNorm already applied in `ViTModel`.
- Pooler: for the 1k-fine-tuned checkpoint, pooler weights may be **absent and randomly initialised** when loading `ViTModel` — the loader warning is captured and the pooler is never used. We load with `add_pooling_layer=False`.
- Determinism: same image → same embedding for repeated runs; embedding differences between batch sizes and between CPU and CUDA quantified (expected ~1e-5 relative) and documented. Because a single cache is used by all models, these differences cannot affect the comparison.

## 5. Experiment tracking strategy

**Decision:** filesystem-based tracking — one directory per run with `manifest.json`, `config.resolved.yaml`, `status.json`, `metrics.json`, `measurements.json`, `environment.json`, structured logs; an append-only `runs_index.jsonl`; aggregated Parquet tables rebuilt from run directories.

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
- **Classifiers:** CPU only. gplearn and scikit-learn are CPU libraries. `n_jobs` configurable; BLAS threads limited (`OMP_NUM_THREADS`, via `threadpoolctl`) to avoid oversubscription when joblib parallelism is used.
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
| SVM | sklearn `SVC`/`LinearSVC` after a feasibility pilot | ThunderSVM / cuML (GPU) | GPU SVM libraries have poor Windows support; would add fragile dependencies |
| Config | pydantic + YAML | Hydra | Hydra is powerful for sweeps but heavier and has its own working-directory semantics |
| Tracking | files + JSON | MLflow | see §5 |
| Embedding format | `.npy` + Parquet index | HDF5 / Zarr | `.npy` is simplest, memmap-able; HDF5 adds a dependency and locking issues on Windows |
| Representation | CLS token | mean-pooled patch tokens | CLS is standard for ViT classification; mean pooling could be an ablation |
