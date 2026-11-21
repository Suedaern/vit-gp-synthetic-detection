"""Read-only hardware/software environment report for provenance.

Two CUDA versions are reported separately and must not be confused:
    * ``gpu.driver_supported_cuda_version``: the highest CUDA version the
      installed NVIDIA *driver* supports (parsed from ``nvidia-smi``).
    * ``torch.cuda_runtime_version``: the CUDA runtime a PyTorch build was
      compiled against (``torch.version.cuda``), only if PyTorch is installed.

Security: only an explicit allow-list of environment variables (thread and
device controls) is reported. Credentials such as ``KAGGLE_KEY`` or tokens are
never read into the report.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import os
import platform
import re
import socket
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from vitgp.utils.git import git_info

ENV_VAR_ALLOWLIST: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "PYTHONHASHSEED",
)

KEY_PACKAGES: tuple[str, ...] = (
    "vitgp",
    "numpy",
    "scipy",
    "scikit-learn",
    "gplearn",
    "joblib",
    "threadpoolctl",
    "pydantic",
    "PyYAML",
    "psutil",
    "pytest",
    "ruff",
    "torch",
    "transformers",
)

Runner = Callable[[Sequence[str]], str]
_TIMEOUT_S = 15


def _default_runner(cmd: Sequence[str]) -> str:
    completed = subprocess.run(
        list(cmd), capture_output=True, text=True, timeout=_TIMEOUT_S, check=True
    )
    return completed.stdout


def cpu_model() -> str | None:
    """Best-effort human-readable CPU model name."""
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            with key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(value).strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return _default_runner(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


def nvidia_gpu_info(runner: Runner = _default_runner) -> dict[str, Any]:
    """Query ``nvidia-smi``; return ``available=False`` with a reason on any failure."""
    info: dict[str, Any] = {
        "available": False,
        "gpus": [],
        "driver_supported_cuda_version": None,
        "error": None,
    }
    try:
        listing = runner(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
    except FileNotFoundError:
        info["error"] = "nvidia-smi not found (no NVIDIA driver or CPU-only system)"
        return info
    except (subprocess.SubprocessError, OSError) as exc:
        info["error"] = f"nvidia-smi failed: {type(exc).__name__}"
        return info
    for line in listing.strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            continue
        name, memory_mib, driver = fields
        try:
            memory_total: int | None = int(float(memory_mib))
        except ValueError:
            memory_total = None
        info["gpus"].append(
            {"name": name, "memory_total_mib": memory_total, "driver_version": driver}
        )
    info["available"] = bool(info["gpus"])
    try:
        header = runner(["nvidia-smi"])
        match = re.search(r"CUDA Version:\s*([0-9.]+)", header)
        if match:
            info["driver_supported_cuda_version"] = match.group(1)
    except (subprocess.SubprocessError, OSError):
        pass
    return info


def torch_info() -> dict[str, Any]:
    """Report PyTorch/CUDA runtime details if PyTorch is installed (never installs it)."""
    if importlib.util.find_spec("torch") is None:
        return {"installed": False}
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - a broken torch install must not crash reporting
        return {"installed": True, "import_error": f"{type(exc).__name__}: {exc}"}
    cuda_available = bool(torch.cuda.is_available())
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
        "cuda_available": cuda_available,
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if cuda_available
        else [],
    }


def package_versions(names: Sequence[str] = KEY_PACKAGES) -> dict[str, str | None]:
    """Installed versions of selected distributions (``None`` if not installed)."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def all_installed_packages() -> dict[str, str]:
    """All installed distributions in the current environment, sorted by name."""
    found: dict[str, str] = {}
    for dist in importlib_metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            found[name] = dist.version
    return dict(sorted(found.items(), key=lambda item: item[0].lower()))


def thread_pools() -> list[dict[str, Any]]:
    """BLAS/OpenMP thread pools as seen by threadpoolctl (paths omitted).

    NumPy is imported first so that its BLAS library is loaded and reported.
    """
    import importlib

    from threadpoolctl import threadpool_info

    importlib.import_module("numpy")

    keep = ("user_api", "internal_api", "num_threads", "version", "prefix")
    return [{k: pool.get(k) for k in keep} for pool in threadpool_info()]


def collect_environment(
    project_root: str | Path | None = None,
    *,
    include_all_packages: bool = True,
    gpu_runner: Runner = _default_runner,
) -> dict[str, Any]:
    """Collect a JSON-serialisable environment report."""
    memory = psutil.virtual_memory()
    report: dict[str, Any] = {
        "collected_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
        },
        "cpu": {
            "model": cpu_model(),
            "logical_cores": os.cpu_count(),
            "physical_cores": psutil.cpu_count(logical=False),
        },
        "memory": {
            "total_bytes": int(memory.total),
            "available_bytes": int(memory.available),
        },
        "gpu": nvidia_gpu_info(gpu_runner),
        "torch": torch_info(),
        "packages": package_versions(),
        "thread_pools": thread_pools(),
        "env_vars": {name: os.environ[name] for name in ENV_VAR_ALLOWLIST if name in os.environ},
        "git": git_info(project_root).to_dict()
        if project_root is not None
        else {"available": False, "error": "no project root"},
    }
    if include_all_packages:
        report["all_packages"] = all_installed_packages()
    return report
