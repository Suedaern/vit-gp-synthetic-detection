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


def process_peak_rss_bytes() -> int | None:
    """Lifetime peak resident memory of *this* process (OS counter), if available.

    Windows: peak working set (``psutil`` ``peak_wset``). Linux/macOS:
    ``getrusage(RUSAGE_SELF).ru_maxrss``. Child processes are not included.
    """
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is not None:
        return int(peak)
    try:
        import resource
        import sys

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(maxrss if sys.platform == "darwin" else maxrss * 1024)
    except (ImportError, OSError):  # pragma: no cover - platform dependent
        return None


class ResourceMonitor:
    """Measure wall time, CPU time and memory of a code block.

    Reported quantities (precise definitions, used in run manifests):
        * ``wall_time_s``: ``time.perf_counter`` difference.
        * ``cpu_time_s``: CPU time of this process (``time.process_time``); excludes children.
        * ``rss_start_bytes``: resident memory of this process at start.
        * ``process_peak_rss_bytes``: OS lifetime peak of this process (includes
          anything before the block; each CLI command is a fresh process).
        * ``sampled_peak_total_rss_bytes``: highest sampled sum of RSS of this
          process and all its children (sampling interval ``interval_s``; short
          spikes between samples can be missed).
    System-wide memory is not reported as process memory.
    """

    def __init__(self, interval_s: float = 0.25) -> None:
        self._interval = interval_s
        self._stop = None
        self._thread = None
        self._peak_total = 0
        self.result: dict[str, float | int | None] = {}

    def _sample(self) -> None:
        proc = psutil.Process()
        total = 0
        try:
            total = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except psutil.Error:  # pragma: no cover - defensive
            return
        self._peak_total = max(self._peak_total, total)

    def _run(self) -> None:
        assert self._stop is not None
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> ResourceMonitor:
        import threading
        import time

        self._t0 = time.perf_counter()
        self._c0 = time.process_time()
        self._rss0 = psutil.Process().memory_info().rss
        self._sample()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="vitgp-resource-monitor", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        import time

        assert self._stop is not None
        assert self._thread is not None
        self._stop.set()
        self._thread.join()
        self._sample()
        self.result = {
            "wall_time_s": time.perf_counter() - self._t0,
            "cpu_time_s": time.process_time() - self._c0,
            "rss_start_bytes": int(self._rss0),
            "process_peak_rss_bytes": process_peak_rss_bytes(),
            "sampled_peak_total_rss_bytes": int(self._peak_total),
        }
