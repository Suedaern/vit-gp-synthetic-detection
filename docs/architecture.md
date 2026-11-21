# Architecture

Status: PHASE 0 approved with decisions (2026-11-21). This document describes the **target**
architecture. PHASE 1 implemented the infrastructure part (§0); everything else is planned.

## 0. Implemented in PHASE 1

```
evrimsel/
├── pyproject.toml                    # metadata, deps (core/dev), ruff/pytest/coverage config
├── requirements/constraints-py312.txt  # exact tested versions (pip -c)
├── configs/default.yaml              # version-controlled project configuration
├── .github/workflows/ci.yml          # Ubuntu + Windows, Python 3.12
├── AGENTS.md, CLAUDE.md, README.md
├── src/vitgp/
│   ├── __init__.py, __main__.py, py.typed
│   ├── cli.py                        # vitgp env | config validate
│   ├── errors.py                     # VitgpError, ConfigError, IntegrityError, RunStateError, ResourceError
│   ├── config/{schema,loader}.py     # Pydantic schema, safe YAML, hash, path resolution
│   ├── utils/seeding.py              # vitgp-seedseq-v1 name-based seeds
│   ├── utils/hashing.py              # streaming SHA-256, canonical JSON, verify_file
│   ├── utils/fileio.py               # atomic writes, ensure_dir
│   ├── utils/log.py                  # console + JSON-lines logging
│   ├── utils/git.py                  # commit, branch, dirty flag
│   ├── utils/environment.py          # hardware/software report (allow-listed env vars)
│   ├── utils/resources.py            # thread caps, core checks, memory guard
│   ├── tracking/{manifest,run}.py    # RunManifest, RunTracker, verify, reconcile
│   └── gp/inspect.py                 # gplearn program complexity (needed by the PHASE 1 gate)
└── tests/{unit,integration,smoke}/
```

PHASE 4 added `src/vitgp/evaluation/` (metrics, models, search, splits, nested, experiment,
worker, commands) and `src/vitgp/profiling/`; details in `docs/evaluation.md`.

PHASE 3 added `src/vitgp/features/` (checkpoint, model, cache, commands), `data/protocol_b.py`,
group-aware folds in `data/folds.py`, per-resource restricted access in `data/restricted.py`, and
the `vitgp features` CLI (details: `docs/features.md`).

PHASE 2 added `src/vitgp/data/` (layout, archive, acquire, discovery, images, validation, index,
restricted, neardup, audit, integrity, folds, manifest, commands), `utils/parallel.py`,
`ResourceMonitor` in `utils/resources.py`, external artifact references in run manifests, and the
`vitgp data` CLI. Details: `docs/dataset.md`.

Deviations from the proposal below, decided during PHASE 1:
- `utils.io` → `utils/fileio.py`; `utils.logging` → `utils/log.py` (avoids shadowing the stdlib name).
- `profiling.environment` → `utils/environment.py`. `profiling/` (timing, memory) is created when
  it is first needed (PHASE 4), not as an empty package.
- `utils.paths` merged into `config.loader` (`resolve_paths`, `find_project_root`).
- `requirements-lock.txt` → `requirements/constraints-py312.txt`; one default config file
  `configs/default.yaml` instead of many files (further config files are added by the phases that use them).
- Run directory: a single `manifest.json` (config, status, metrics, artifacts, error, provenance)
  plus `log.jsonl` replaces separate `config.resolved.yaml` / `status.json` / `metrics.json` files.
- `gp.complexity` is implemented early as `gp/inspect.py`.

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

The package name `vitgp` was confirmed in PHASE 1. `data.duplicates` is split in PHASE 2 into a
training-only audit (`data.audit`) and a count-only cross-split integrity check (`data.integrity`).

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
| `data.audit` | Training-only exploratory audit: exact/near-duplicates, dimensions, formats, compression characteristics, colour/intensity statistics. | audit report |
| `data.integrity` | Predefined, count-only train↔test duplicate check (no test statistics exposed). | integrity report |
| `data.folds` | Stratified 5-fold assignment over the training split only. | `folds.parquet` + hash |
| `features.vit` | Load the pinned checkpoint and its processor; verify output dims and representation. | model handle |
| `features.extract` | Batched, sharded, resumable inference; separate train and test outputs. | shards → consolidated arrays |
| `features.cache` | Manifest writing, integrity verification, aligned loading (`EmbeddingSet`). | `EmbeddingSet` |
| `models.registry` | Map family name → pipeline builder; build `Pipeline(scaler?, estimator)` from config + seed. SVM family = `LinearSVC` (primary); RBF/Nyström only as labelled optional variants. | sklearn `Pipeline` |
| `gp.inspect` *(implemented)* | Node count, depth, distinct features, feature list from a gplearn program (private-API access isolated here). | `ProgramComplexity` |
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

These signatures are design intents for PHASES 2–7; names may be refined during implementation.
The PHASE 1 interfaces as actually implemented are:

```python
# vitgp.config
def load_config(path: str | Path) -> ProjectConfig: ...                  # raises ConfigError
def config_hash(config: ProjectConfig) -> str: ...                       # SHA-256, excludes `logging`
def resolve_paths(config: ProjectConfig, project_root: str | Path) -> ResolvedPaths: ...
def find_project_root(start: str | Path | None = None) -> Path | None: ...

# vitgp.utils.seeding  (scheme "vitgp-seedseq-v1")
def derive_seed(master_seed: int, *keys: str | int) -> int: ...          # [0, 2**32-1]
def derive_rng(master_seed: int, *keys: str | int) -> np.random.Generator: ...
def seed_global_rngs(seed: int) -> dict[str, bool]: ...

# vitgp.utils.hashing / fileio
def sha256_file(path, chunk_size=1 << 20) -> str: ...
def sha256_json(obj) -> str: ...                                         # canonical JSON
def verify_file(path, expected_sha256, expected_size=None) -> None: ...  # raises IntegrityError
def atomic_write_json(path, obj, *, overwrite=True) -> Path: ...

# vitgp.tracking
class RunTracker:  # context manager; COMPLETED / FAILED / INTERRUPTED on exit
    def log_metrics(self, metrics: Mapping[str, float]) -> None: ...     # no overwrite
    def artifact_path(self, relpath: str) -> Path: ...
    def log_artifact(self, name: str, path: str | Path) -> ArtifactEntry: ...
def verify_run_artifacts(run_dir) -> RunManifest: ...
def reconcile_stale_runs(runs_dir) -> list[str]: ...                     # RUNNING + dead pid -> INTERRUPTED

# vitgp.gp.inspect
def program_complexity(nodes: Sequence) -> ProgramComplexity: ...
def fitted_program_nodes(estimator) -> list: ...
```

Original PHASE 0 design sketch (kept for reference):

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

**As implemented in PHASE 1:** `run_id = <UTC timestamp, µs>-<name>-<config hash[:8]>-<6 random hex>`;
`manifest.json` holds config, status, metrics, artifact digests, errors, Git, environment and the
owning process; `log.jsonl` holds the run log. The other files above (predictions, measurements,
GP outputs) are registered as hashed artifacts in the manifest by the phases that produce them.
Lifecycle: RUNNING → COMPLETED | FAILED | INTERRUPTED; a crashed process leaves RUNNING, which
`reconcile_stale_runs` converts to INTERRUPTED once the owning process is gone.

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

Generated directories (`data/`, `artifacts/`) are created at runtime only; no empty placeholder
directories are committed, so nothing in the repository can be mistaken for a research artifact.

## Revision history

- 2026-11-21 (PHASE 2): data package and CLI as implemented (see `docs/dataset.md`).

- 2026-11-21: Added §0 (PHASE 1 implementation and deviations from the proposed layout), implemented
  interfaces, run-directory semantics, the audit/integrity split of `data.duplicates`, and the linear
  SVM decision.
