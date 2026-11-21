# Environment Setup

Status legend: **[tested]** = executed and verified on the reference machine;
**[CI]** = will be verified by GitHub Actions once the workflow runs remotely (not yet executed);
**[unverified]** = documented procedure, not yet executed.

Reference machine: Windows 10 22H2 x64, Intel i5-10300H (4C/8T), 16 GB RAM, NVIDIA GTX 1650 4 GB
(driver 552.44, supports CUDA ≤ 12.4), CPython 3.12.3, Git 2.47.

## 1. Requirements

- CPython **3.12** (64-bit). Other versions are not supported (`requires-python = ">=3.12,<3.13"`).
- Git.
- ~1 GB disk for the PHASE 1 environment. Later phases need several GB for the dataset, weights and caches.
- No GPU is needed for PHASE 1.

## 2. Windows (PowerShell) [tested]

```powershell
cd C:\path\to\evrimsel
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -c requirements/constraints-py312.txt -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
```

Optionally activate the environment so that `vitgp`, `pytest` and `ruff` are on `PATH`:

```powershell
.\.venv\Scripts\Activate.ps1   # may require: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Git Bash equivalents: `.venv/Scripts/python.exe ...`.

## 3. Linux (bash) [CI / unverified locally]

```bash
cd /path/to/evrimsel
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -c requirements/constraints-py312.txt -e ".[dev]"
.venv/bin/python -m pip check
source .venv/bin/activate
```

All pinned packages publish CPython 3.12 wheels for manylinux x86-64, so no compiler is expected
to be needed. This has not yet been executed on Linux.

## 4. Verify the installation [tested on Windows]

```bash
vitgp --help
vitgp config validate
vitgp env
python -m pytest
ruff check .
ruff format --check .
```

Expected: all tests pass, Ruff reports no issues. Coverage is printed with
`python -m pytest --cov --cov-report=term-missing` (fails below 90 %).

Run only the gplearn compatibility gate:

```bash
python -m pytest -m smoke -v
```

## 5. Dependency policy

| File | Purpose |
|---|---|
| `pyproject.toml` | Compatible version ranges (`gplearn==0.4.3` exact) and the `dev` extra. |
| `requirements/constraints-py312.txt` | Exact versions of the tested environment, used with `pip install -c`. |

Updating dependencies:

1. In a fresh venv, install the new versions.
2. Run `pip check`, the full test suite and especially `pytest -m smoke`.
3. Regenerate the constraints file (`pip freeze --exclude-editable`, keeping the header comment).
4. Update `docs/compatibility_report.md`, then commit.

Never install project dependencies globally. Never commit `.venv/`.

## 6. Hardware-specific dependencies (PHASE 3) [CUDA path tested on Windows]

PyTorch is hardware-specific and is installed **before** the package extras:

```powershell
# CUDA (tested: Windows 10, GTX 1650 sm_75, NVIDIA driver 552.44)
.\.venv\Scripts\python.exe -m pip install -r requirements/torch-cu126.txt --index-url https://download.pytorch.org/whl/cu126
# or CPU-only (UNVERIFIED locally; used by CI)
.\.venv\Scripts\python.exe -m pip install -r requirements/torch-cpu.txt --index-url https://download.pytorch.org/whl/cpu
# then
.\.venv\Scripts\python.exe -m pip install -c requirements/constraints-py312.txt -e ".[dev,features]"
.\.venv\Scripts\python.exe -m pip check
vitgp features check
```

Compatibility was decided by **measurement, not by version numbers**. `nvidia-smi` reports that
driver 552.44 supports up to CUDA 12.4, yet the cu126 build (CUDA runtime 12.6, cuDNN 9.10) runs
correctly. It relies on CUDA minor-version compatibility and ships native `sm_75` kernels.
`vitgp features check` reports `native_kernels_for_device: true`. CPU/GPU results agree within
float32 rounding (`docs/features.md`). Check another GPU/driver combination the same way before
use.

`vitgp env` and `vitgp features check` report the driver-supported CUDA version and the PyTorch CUDA
runtime separately; they are different things.

The GTX 1650 (Turing, compute capability 7.5) has no Tensor Cores and no bf16/TF32 support;
the primary experiment uses FP32 only (TF32 is disabled explicitly).

## 7. Dataset acquisition and credentials (PHASE 2) [implemented; real download not yet executed]

Kaggle API credentials (`kaggle.json` or the `KAGGLE_USERNAME`/`KAGGLE_KEY` environment variables)
are needed only for automatic CIFAKE download in PHASE 2. They must stay in the user profile
(e.g. `%USERPROFILE%\.kaggle\kaggle.json` or `~/.kaggle/kaggle.json`) and never be placed in the
repository, configuration files, manifests or logs. `.gitignore` excludes `kaggle.json`, `.kaggle/`
and `.env*`. A manual download is supported as a fallback.

## 8. Resource defaults

`configs/default.yaml` uses `n_jobs: 1` and `blas_threads: 1` as the reproducibility reference, and
`device: cpu`. `vitgp config validate` refuses configurations that exceed the logical core count or
oversubscribe (`n_jobs × blas_threads > cores`), and warns when all cores would be used. Raise the
limits only after measuring actual resource usage (PHASE 5/6 pilots).

Commands (see `docs/dataset.md`):

```bash
vitgp data status
vitgp data acquire --kaggle            # needs kaggle.json and: python -m pip install kaggle
vitgp data acquire --archive PATH.zip  # manual browser download
vitgp data validate && vitgp data index && vitgp data audit
vitgp data integrity && vitgp data folds && vitgp data verify --deep
```

The `kaggle` package is not part of the pinned environment; it is installed by the user only when
the API route is chosen. Its compatibility with the pinned stack has not been verified.

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `vitgp: command not found` | Environment not activated; use `.venv\Scripts\vitgp` or activate it. |
| `error: no project root found` | Run inside the repository or pass `--project-root` / `--config`. |
| Exit code 3 from `vitgp config validate` | Configuration invalid; the message lists each field. |
| Exit code 4 from `vitgp config validate` | Resource limits exceed this machine. |
| `PermissionError` on Windows during atomic writes | Antivirus/indexer briefly locks files; writes retry 5 times before failing. |
