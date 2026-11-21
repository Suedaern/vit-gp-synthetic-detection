# Architecture

Status: PHASE 0 (planning). This document describes the **target** architecture. Nothing is implemented yet.

## 1. Design principles

1. **Pipeline of immutable, content-addressed artifacts.** Each stage reads artifacts identified by hash and writes new ones with a manifest. A later stage never mutates an earlier artifact.
2. **Expensive things happen once.** Images are decoded and embedded once; every classifier reads the same cache.
3. **The test set is physically and programmatically isolated.** Test embeddings are in a separate file that only one code path can load (§5.4).
4. **Fold assignments are data, not code.** They are generated once, saved and hashed; every model family loads the same file.
5. **Preprocessing lives inside sklearn `Pipeline` objects**, so it is always fit on the training partition of the current split.
6. **Plain files over infrastructure.** YAML configs, JSON manifests, NumPy/Parquet arrays, one directory per run. No database server, no web UI.

## 2. Proposed repository structure

```
evrimsel/                         # repository root
├── pyproject.toml                # metadata, dependencies, ruff/pytest config
├── requirements-lock.txt         # fully pinned environment (generated)
├── README.md
├── .gitignore                    # data/, artifacts/, .venv/, caches
├── .github/workflows/ci.yml      # lint + unit/integration tests (no dataset, no GPU)
├── configs/
│   ├── paths.yaml                # data_root, artifacts_root (relative or env-overridable)
│   ├── dataset/cifake.yaml       # expected structure, label map, fold seed
│   ├── extractor/vit_b16.yaml    # checkpoint id + revision, representation, batch size
│   ├── models/{gp,mlp,rf,svm}.yaml        # default hyperparameters
│   ├── search/{gp,mlp,rf,svm}.yaml        # pre-registered search spaces + budgets
│   └── experiments/
│       ├── baselines_cv.yaml
│       ├── gp_parsimony_cv.yaml
│       └── final_test.yaml       # locked before test unlock
├── src/vitgp/
│   ├── __init__.py
│   ├── cli.py                    # entry points: data, extract, cv, gp, final-test, analyse
│   ├── config/                   # typed schemas (pydantic) + YAML loader + resolution
│   ├── utils/                    # seeding, hashing, paths, logging, atomic file writes
│   ├── data/                     # acquisition, validation, index, duplicates, folds
│   ├── features/                 # ViT loading, preprocessing check, extraction, cache
│   ├── models/                   # model registry + builders for gp/mlp/rf/svm pipelines
│   ├── gp/                       # complexity metrics, expression export, history
│   ├── evaluation/               # metrics, CV runner, hyperparameter search, test guard
│   ├── profiling/                # timers, memory monitors, environment capture
│   ├── tracking/                 # run directories, manifests, result store, ledger
│   └── analysis/                 # aggregation, statistics, Pareto, stability, plots
├── tests/
│   ├── unit/
│   ├── integration/              # small synthetic end-to-end pipelines
│   ├── smoke/                    # tiny real-library runs (gplearn, sklearn, torch CPU)
│   └── fixtures/                 # tiny synthetic image tree (generated at test time)
├── docs/                         # planning + protocol + reproduction docs
├── data/                         # (git-ignored) raw CIFAKE
└── artifacts/                    # (git-ignored) all generated outputs
    ├── index/                    # dataset index + validation report
    ├── splits/                   # fold assignments
    ├── embeddings/<cache_id>/    # train/ and test/ embeddings + manifest
    ├── runs/<run_id>/            # one directory per run
    ├── results/                  # aggregated tables (parquet/csv)
    ├── ledger/test_access.jsonl  # append-only test-set access log
    └── reports/                  # figures and tables for the paper
```

The package name `vitgp` is a proposal and can be changed in PHASE 1.

## 3. Components and responsibilities

| Component | Responsibility | Key outputs |
|---|---|---|
| `config` | Load YAML, merge overrides, validate with typed schemas, compute a canonical config hash. | `ResolvedConfig`, `config_hash` |
| `utils.seeding` | Derive deterministic per-run seeds from a master seed (`SeedSequence`), seed `random`, `numpy`, `torch`. | integer seeds |
| `utils.hashing` | SHA-256 of files, arrays (canonical byte order/dtype) and canonical JSON. | hex digests |
| `utils.io` | Atomic writes (write to temp, `os.replace`), JSON/Parquet/NumPy helpers. | — |
| `data.acquire` | Download via Kaggle API **or** verify a manually placed copy; never substitutes a dataset. | `data/raw/cifake/` |
| `data.validate` | Check folder structure, counts, image size/mode/format, corrupt files, against config expectations. | validation report (JSON) |
| `data.index` | Build the dataset index with stable `image_id`s and hashes. | `index.parquet` + hash |
| `data.duplicates` | Exact duplicate detection within train and train↔test. | duplicate report |
| `data.folds` | Stratified 5-fold assignment over the training split only. | `folds.parquet` + hash |
| `features.vit` | Load the pinned checkpoint and its processor; verify output dims and representation. | model handle |
| `features.extract` | Batched, sharded, resumable inference; separate train and test outputs. | shards → consolidated arrays |
| `features.cache` | Manifest writing, integrity verification, aligned loading (`EmbeddingSet`). | `EmbeddingSet` |
| `models.registry` | Map family name → pipeline builder; build `Pipeline(scaler?, estimator)` from config + seed. | sklearn `Pipeline` |
| `gp.complexity` | Node count, depth, distinct features, feature list from a gplearn `_Program`. | `ComplexityReport` |
| `gp.expression` | String/serialised export; optional SymPy simplification for display only. | expression artifacts |
| `gp.history` | Per-generation statistics from `run_details_` (and warm-start checkpoints). | `history.parquet` |
| `evaluation.metrics` | One shared implementation of all metrics. | `MetricReport` |
| `evaluation.cv` | Run a pipeline across the persisted folds; fit/predict timing; per-fold results. | per-fold records |
| `evaluation.search` | Pre-registered grid/random search using CV; selects config by mean CV score. | selected hyperparameters |
| `evaluation.test_guard` | The only loader of test embeddings; checks clean Git tree + locked config; writes ledger. | test `EmbeddingSet` |
| `profiling` | `perf_counter` timers, peak memory (process + children), CUDA memory, environment snapshot. | measurement records |
| `tracking` | Create run dirs, write manifest/status/metrics atomically, skip/retry logic, results index. | `artifacts/runs/<run_id>/` |
| `analysis` | Aggregation, descriptive stats, inferential tests, Pareto fronts, stability, plots. | tables + figures |
| `cli` | Thin command-line layer; no logic beyond argument parsing and dispatch. | — |

## 4. Component interfaces (target signatures)

These signatures are design intents for PHASES 1–7; names may be refined during implementation.

```python
# config
def load_config(path: Path, overrides: list[str] | None = None) -> ResolvedConfig: ...
def config_hash(cfg: BaseModel) -> str: ...

# seeding
def derive_seed(master_seed: int, *keys: str | int) -> int: ...
def seed_everything(seed: int, *, torch_deterministic: bool = True) -> None: ...

# data
def validate_dataset(root: Path, expected: DatasetExpectations) -> ValidationReport: ...
def build_index(root: Path, label_map: dict[str, int]) -> pd.DataFrame: ...   # image_id, rel_path, split, label, sha256, pixel_hash
def make_folds(index: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame: ...  # train rows only

# features
@dataclass(frozen=True)
class EmbeddingSet:
    X: np.ndarray            # (n, 768) float32
    y: np.ndarray            # (n,) int8
    image_ids: np.ndarray    # (n,) str
    split: Literal["train", "test"]
    manifest: CacheManifest

def extract_embeddings(index: pd.DataFrame, cfg: ExtractorConfig, out_dir: Path) -> CacheManifest: ...
def load_train_embeddings(cache_dir: Path, *, verify: bool = True) -> EmbeddingSet: ...
# test embeddings: ONLY via evaluation.test_guard.load_test_embeddings_for_final_evaluation(...)

# models
def build_pipeline(family: str, params: dict, seed: int) -> Pipeline: ...
def continuous_score(pipeline: Pipeline, X: np.ndarray) -> np.ndarray: ...  # proba[:,1] or decision_function

# gp
def complexity_report(program: "gplearn._program._Program") -> ComplexityReport:  # nodes, depth, features
    ...

# evaluation
def compute_metrics(y_true, y_pred, y_score) -> MetricReport: ...
def run_cv(pipeline_factory, train: EmbeddingSet, folds: pd.DataFrame, tracker: RunTracker) -> list[FoldResult]: ...

# tracking
class RunTracker:  # context manager: creates run dir, writes manifest, status, metrics; marks failed on exception
    def __enter__(self) -> "RunTracker": ...
    def log_metrics(self, fold: int | None, metrics: Mapping[str, float]) -> None: ...
    def log_artifact(self, name: str, path: Path) -> None: ...
```

## 5. Data flow

```mermaid
flowchart TD
    A[CIFAKE raw images<br/>train/ test/] --> B[data.validate<br/>structure, counts, corrupt files]
    B --> C[data.index<br/>image_id, label, split, hashes]
    C --> D[data.folds<br/>stratified 5-fold, TRAIN ONLY]
    C --> E[features.extract<br/>frozen ViT-B/16, pinned revision]
    E --> F[(train embeddings<br/>100k x 768)]
    E --> G[(test embeddings<br/>20k x 768<br/>ISOLATED)]
    F --> H[evaluation.search + cv<br/>GP / MLP / RF / SVM pipelines]
    D --> H
    H --> I[runs/: per-fold metrics,<br/>timing, memory, GP expressions]
    I --> J[selected configs<br/>committed + locked]
    J --> K[final refit on full train]
    F --> K
    K --> L[evaluation.test_guard<br/>one-time test evaluation]
    G --> L
    L --> M[final test results]
    I --> N[analysis: CV tables, parsimony,<br/>Pareto, stability, statistics]
    M --> N
    N --> O[reports/: figures + tables]
```

### 5.1 Stage contracts

| Stage | Inputs (by hash) | Outputs | Re-run policy |
|---|---|---|---|
| Validate + index | raw dataset dir | `index.parquet`, `validation.json` | deterministic; recomputed on demand |
| Folds | index hash, fold seed | `folds.parquet` | generated once; regenerating with a different hash is refused unless forced |
| Extract | index hash, extractor config | `embeddings/<cache_id>/` | resumable per shard; `cache_id = hash(index_hash, checkpoint, revision, representation, preprocessing, dtype)` |
| CV / search | cache_id, folds hash, model + search config | `runs/<run_id>/` | completed runs skipped; failed runs retried |
| Final refit + test | cache_id, locked config | `runs/<run_id>/` with `final_test` tag | requires test unlock |
| Analysis | results tables | `reports/` | always regenerable |

### 5.2 Run directory layout

```
artifacts/runs/<run_id>/
├── config.resolved.yaml     # exact configuration used
├── manifest.json            # provenance (RPR-1)
├── status.json              # running | completed | failed (+ traceback summary)
├── metrics.json             # per-fold + aggregate metrics
├── measurements.json        # train/infer time, peak RSS, CUDA memory
├── predictions.parquet      # image_id, fold, y_true, y_score, y_pred (CV out-of-fold)
├── gp/                      # GP only
│   ├── history.parquet
│   ├── expression.txt
│   ├── program.pkl          # serialised best program (trusted, local only)
│   └── complexity.json
├── environment.json         # pip freeze, python, OS, CPU, RAM, GPU, driver
└── log.jsonl
```

`run_id = <UTC timestamp>-<short config hash>-<family>-<seed>`; the config hash makes duplicate submissions detectable.

### 5.3 Result store

An append-only `artifacts/results/runs_index.jsonl` (one line per completed run, written atomically) plus an aggregated Parquet table rebuilt from run directories. The run directories remain the source of truth; the aggregate is a derived artifact.

### 5.4 Test-set isolation

- Test embeddings are stored in `embeddings/<cache_id>/test/`, never concatenated with training data.
- `load_train_embeddings` cannot return test rows (it asserts `split == "train"` for every row).
- `load_test_embeddings_for_final_evaluation(cfg, unlock_token)` is the sole entry point. It refuses to run unless (a) the Git working tree is clean, (b) the final-test config file is committed, (c) the unlock token matches a hash of that config. Every call appends to `ledger/test_access.jsonl` (timestamp, commit, config hash, caller).
- A unit test scans the package source to ensure no other module reads the test embedding paths.

Note: extracting test embeddings with a frozen, untrained-on-CIFAKE model is not leakage (no parameters are fit to test data); the isolation targets downstream *use*.

## 6. Artifact management

| Artifact | Location | In Git? | Size estimate |
|---|---|---|---|
| Raw CIFAKE | `data/raw/` | No | ~100–150 MB (to verify) |
| ViT weights | HF cache (`HF_HOME`, configurable) | No | ~350 MB |
| Dataset index, folds | `artifacts/index`, `artifacts/splits` | No (hashes recorded in manifests; folds may optionally be committed as small CSV for transparency) | < 20 MB |
| Embeddings | `artifacts/embeddings/` | No | train ≈ 307 MB, test ≈ 61 MB (float32) |
| Runs | `artifacts/runs/` | No | KB–MB per run; RF models not saved by default |
| Reports | `artifacts/reports/` | No by default; final figures may be copied to a paper repo | small |
| Configs, docs, code, lock file | repo | Yes | small |

Fitted models are not persisted by default (except GP programs, which are tiny and are research outputs). Pickle files are treated as trusted-local only and are never loaded from external sources.
