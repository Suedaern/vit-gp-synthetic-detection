"""Explicit resource limits: thread caps, worker validation and a memory guard.

Defaults are conservative (one worker, one BLAS thread). Higher values must be
set explicitly in configuration after measuring actual usage.
"""

from __future__ import annotations

import os
from typing import Any

import psutil

from vitgp.config.schema import ResourcesConfig
from vitgp.errors import ResourceError

THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

_GIB = 1024**3


def apply_thread_limits(blas_threads: int) -> list[dict[str, Any]]:
    """Cap BLAS/OpenMP threads for this process and (via env vars) its children.

    Environment variables only affect libraries loaded *after* they are set
    (e.g. joblib worker processes); already-loaded libraries in this process are
    limited through threadpoolctl.

    Returns:
        The thread-pool state after limiting.
    """
    if blas_threads < 1:
        raise ResourceError(f"blas_threads must be >= 1, got {blas_threads}")
    from threadpoolctl import threadpool_info, threadpool_limits

    for name in THREAD_ENV_VARS:
        os.environ[name] = str(blas_threads)
    threadpool_limits(limits=blas_threads)
    return [
        {"user_api": p.get("user_api"), "num_threads": p.get("num_threads")}
        for p in threadpool_info()
    ]


def check_resources(resources: ResourcesConfig, logical_cores: int | None = None) -> list[str]:
    """Validate configured limits against this machine.

    Returns:
        Non-fatal warnings.

    Raises:
        ResourceError: if the configuration requests more workers than exist.
    """
    cores = logical_cores if logical_cores is not None else os.cpu_count()
    warnings: list[str] = []
    if cores is None:
        warnings.append("logical core count unavailable; n_jobs could not be checked")
        return warnings
    if resources.n_jobs > cores:
        raise ResourceError(
            f"n_jobs={resources.n_jobs} exceeds the {cores} logical cores available"
        )
    total_threads = resources.n_jobs * resources.blas_threads
    if total_threads > cores:
        raise ResourceError(
            f"n_jobs x blas_threads = {total_threads} exceeds {cores} logical cores "
            "(nested oversubscription)"
        )
    if total_threads == cores:
        warnings.append(
            f"configuration uses all {cores} logical cores; the machine may be unusable"
        )
    if resources.device == "cuda":
        warnings.append("device=cuda: CUDA availability is not verified by configuration checks")
    return warnings


def check_memory_guard(min_available_gb: float) -> float:
    """Raise if available system RAM is below ``min_available_gb`` (0 disables).

    Returns:
        Currently available RAM in GiB.
    """
    available_gb = psutil.virtual_memory().available / _GIB
    if min_available_gb > 0 and available_gb < min_available_gb:
        raise ResourceError(
            f"only {available_gb:.2f} GiB RAM available, memory guard requires "
            f"{min_available_gb:.2f} GiB; close other programs or lower memory_guard_gb"
        )
    return available_gb
