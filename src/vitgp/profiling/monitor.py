"""Process-tree memory sampling and thread configuration capture.

``ProcessTreeMonitor(pid)`` samples, every ``interval_s`` seconds, the resident set size
(RSS) of process ``pid`` plus all its descendants and keeps the maximum. Limitations:
spikes shorter than the interval can be missed, shared pages are counted once per
process (sums may overestimate), and the first sample is taken shortly after start.
The worker process additionally reports its own OS-level lifetime peak (exact, but
excluding descendants), so both views are recorded.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import psutil

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class ProcessTreeMonitor:
    def __init__(self, pid: int, interval_s: float = 0.2) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_bytes = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="vitgp-tree-monitor", daemon=True)

    def sample(self) -> None:
        try:
            root = psutil.Process(self.pid)
            procs = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            return
        total = 0
        for proc in procs:
            try:
                total += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self.samples += 1
        self.peak_bytes = max(self.peak_bytes, total)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> ProcessTreeMonitor:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def result(self) -> dict[str, Any]:
        return {
            "sampled_peak_tree_rss_bytes": int(self.peak_bytes),
            "sampling_interval_s": self.interval_s,
            "n_samples": self.samples,
        }


def thread_configuration() -> dict[str, Any]:
    from threadpoolctl import threadpool_info

    return {
        "logical_cores": os.cpu_count(),
        "env": {name: os.environ.get(name) for name in THREAD_ENV},
        "pools": [
            {
                "user_api": p.get("user_api"),
                "internal_api": p.get("internal_api"),
                "num_threads": p.get("num_threads"),
            }
            for p in threadpool_info()
        ],
    }
