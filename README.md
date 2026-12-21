# Evolutionary Symbolic Classification of Vision Transformer Embeddings for Synthetic Image Detection: Accuracy–Complexity Trade-offs

A research project that asks whether Genetic Programming (GP) can find compact symbolic classifiers
over frozen ViT-Base/16 embeddings (`google/vit-base-patch16-224`) of the CIFAKE dataset
(REAL vs. FAKE), and how they compare with MLP, Random Forest and linear SVM baselines in predictive
performance, symbolic complexity, runtime, memory and run-to-run stability.

## Research questions

- **RQ1:** How does GP compare with MLP, Random Forest and SVM when all models use identical ViT embeddings?
- **RQ2:** How does parsimony pressure affect predictive performance and symbolic expression complexity?
- **RQ3:** How stable are GP performance, expression complexity and selected features across independent random seeds?

GP is not assumed to outperform the baselines.

## Current status

**Experimental program complete: 220/220 main units (Scenario C) and the single frozen final test evaluation (PHASE 7).**
Protocol: [docs/protocol.md](docs/protocol.md); final evaluation: [docs/final_evaluation.md](docs/final_evaluation.md);
final evidence summary: [docs/results/research_contribution_note.md](docs/results/research_contribution_note.md).

Publication figures (Turkish IEEE manuscript) are built only from stored, hash-verified results, without
training, inference or restricted access: `python -m vitgp figures build | verify | package` writes
`artifacts/publication_figures_final/` (PDF, PNG, SVG, captions, LaTeX snippets, provenance manifest).

| Phase | Scope | Status |
|---|---|---|
| 0 | Requirements, architecture, protocol, risks | Approved with decisions |
| 1 | Repository, packaging, configuration, tests, CI | Approved |
| 2 | Dataset acquisition, validation, audit, folds | Approved (overlap accepted as documented limitation) |
| 3 | Frozen ViT feature extraction and caching | Approved |
| 4 | Baselines, cross-validation, metrics, test guard | Approved (main matrix deferred) |
| 5 | GP, parsimony experiments, complexity analysis | Approved (implementation + pilots) |
| 6 | Orchestration, profiling, result tracking | Complete (S1-S5; S6 skipped) |
| 7 | Statistical analysis, final test, reports | Complete (awaiting PHASE 8 approval) |

What exists now: typed configuration with deterministic hashing, name-based seed derivation,
streaming hashing and atomic file writes, structured logging, an environment report, a
filesystem run tracker with crash recovery, a CLI, a verified gplearn compatibility gate, and
the CIFAKE data-engineering pipeline (safe acquisition, validation, deterministic indexes with a
guarded test index, training-only audit, count-only cross-split check, stratified 5-fold
assignments).

## Setup (short version)

Requires CPython 3.12. Full instructions, including Linux and future CUDA notes, are in
[docs/setup.md](docs/setup.md).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/torch-cu126.txt --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -c requirements/constraints-py312.txt -e ".[dev,features]"
.\.venv\Scripts\python.exe -m pip check
```

## CLI

Data is acquired only by the explicit `vitgp data acquire`. No command downloads model weights or
trains models.

| Command | Purpose |
|---|---|
| `vitgp --help` | Show commands and options |
| `vitgp env [--json] [--output FILE]` | Report Python, OS, CPU, RAM, GPU/driver, PyTorch CUDA runtime (if installed), packages, Git state |
| `vitgp config validate [--config FILE]` | Validate a configuration, check resource limits, print the configuration hash |
| `vitgp data acquire --kaggle \| --archive PATH` | Explicitly acquire the official CIFAKE dataset (archive preserved and hashed) |
| `vitgp data status` | Show acquisition and artifact state |
| `vitgp data validate` / `index` / `audit` / `integrity` / `folds` | Pipeline steps (see [docs/dataset.md](docs/dataset.md)) |
| `vitgp data verify [--deep]` | Re-verify the archive, the extraction and all artifact hashes |
| `vitgp data group-folds` / `protocol-b-mask` | Protocol C folds / restricted Protocol B mask |
| `vitgp features check` / `download` / `verify-model` / `benchmark` | Environment, pinned checkpoint, representation checks, batch-size benchmark |
| `vitgp features extract --split train\|test` / `verify` | Resumable embedding extraction and cache verification |
| `vitgp eval plan` / `run` / `status --experiment FILE` | Nested-CV baseline experiments (resumable, isolated units) |

Exit codes: 0 OK, 1 internal error, 2 usage error, 3 configuration error, 4 other vitgp error
(integrity, resources, artifacts, refused test access), 5 validation failed, 6 acquisition cannot
proceed (e.g. missing credentials), 7 cross-split overlap detected (review required).

## Development

```bash
python -m pip check
ruff check .
ruff format --check .
python -m pytest --cov --cov-report=term-missing   # coverage gate: 90 %
python -m pytest -m smoke -v                       # gplearn compatibility gate only
```

Project rules for contributors and AI agents: [AGENTS.md](AGENTS.md). CI:
[.github/workflows/ci.yml](.github/workflows/ci.yml) (Ubuntu + Windows, Python 3.12). It has not
run remotely yet because no remote repository exists.

## Hardware considerations

Reference machine: Intel i5-10300H (4 cores / 8 threads), 16 GB RAM, NVIDIA GTX 1650 (4 GB VRAM).
Defaults are conservative: `n_jobs: 1`, `blas_threads: 1`, `device: cpu`. All four classifier
families run on the CPU. The GPU is planned only for ViT feature extraction (PHASE 3). Parallelism
will be raised only after pilot measurements.

## Limitations (current)

- CIFAKE contains 378 test images that exactly duplicate training images (1.9%) and 920
  duplicate pairs inside the training FAKE class; these are documented benchmark limitations.
  Feature extraction, models and analyses are future phases.
- Dependencies were verified on Windows 10 only. Ubuntu is covered by the CI configuration, which
  has not been executed remotely.
- gplearn exposes the fitted program only through private attributes. The dependency is pinned
  (`gplearn==0.4.3`) and covered by tests. See [docs/compatibility_report.md](docs/compatibility_report.md)
  for verified semantics and two observed hazards (`'auto'` parsimony with log loss; NaN selection).
- Planned scope limits: one dataset (CIFAKE, 32×32, one generator), one frozen checkpoint. Symbolic
  inspectability is not semantic interpretability.

## Documentation

- [Requirements](docs/requirements.md)
- [Architecture](docs/architecture.md)
- [Experiment protocol](docs/experiment_protocol.md)
- [Technical decisions](docs/technical_decisions.md)
- [Risk analysis](docs/risk_analysis.md)
- [Implementation roadmap](docs/implementation_roadmap.md)
- [Compatibility report](docs/compatibility_report.md)
- [Dataset engineering](docs/dataset.md)
- [Feature extraction](docs/features.md)
- [Baseline evaluation](docs/evaluation.md)
- [Genetic programming](docs/gp.md)
- [Main-experiment protocol (pre-registration)](docs/protocol.md)
- [Methodological deviations](docs/deviations.md)
- [Final evaluation (PHASE 7)](docs/final_evaluation.md)
- [Setup](docs/setup.md)

## Methodological commitments

- The official CIFAKE train/test split is preserved. Stratified 5-fold CV runs only inside the training split.
- The official test set is isolated and used once, to evaluate pre-committed configurations.
- All models use the same embedding cache and the same persisted fold assignments.
- Smoke tests → feasibility pilots → frozen main experiments. Scope reductions need approval.
- No result is reported unless it can be traced to a stored run.
