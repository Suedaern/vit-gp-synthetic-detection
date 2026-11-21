# Evolutionary Symbolic Classification of Vision Transformer Embeddings for Synthetic Image Detection: Accuracy–Complexity Trade-offs

A research project that asks whether Genetic Programming (GP) can find compact symbolic classifiers over frozen ViT-Base/16 embeddings of the CIFAKE dataset (REAL vs. FAKE), and how those classifiers compare with MLP, Random Forest and SVM baselines in accuracy, complexity, runtime and stability.

## Research questions

- **RQ1:** How does GP compare with MLP, Random Forest and SVM when all models use identical ViT embeddings?
- **RQ2:** How does parsimony pressure affect predictive performance and symbolic expression complexity?
- **RQ3:** How stable are GP performance, expression complexity and selected features across independent random seeds?

## Current status

**PHASE 0 — planning complete, awaiting approval.** No code, data, model weights or results exist yet.

| Phase | Scope | Status |
|---|---|---|
| 0 | Requirements, architecture, protocol, risks | Done (pending review) |
| 1 | Repository, packaging, configuration, tests, CI | Not started |
| 2 | Dataset acquisition, validation, folds | Not started |
| 3 | Frozen ViT feature extraction and caching | Not started |
| 4 | Baselines, cross-validation, metrics, test guard | Not started |
| 5 | GP, parsimony experiments, complexity analysis | Not started |
| 6 | Orchestration, profiling, result tracking | Not started |
| 7 | Statistical analysis, final test, reports | Not started |

## Planning documents

- [Requirements](docs/requirements.md)
- [Architecture](docs/architecture.md)
- [Experiment protocol](docs/experiment_protocol.md)
- [Technical decisions](docs/technical_decisions.md)
- [Risk analysis](docs/risk_analysis.md)
- [Implementation roadmap](docs/implementation_roadmap.md)

## Methodological commitments

- The official CIFAKE train/test split is kept; stratified 5-fold CV runs only inside the training split.
- The official test set is isolated and used once, for final evaluation of pre-committed configurations.
- All models use the same embedding cache and the same persisted fold assignments.
- No result is reported unless it can be traced to a stored run.
