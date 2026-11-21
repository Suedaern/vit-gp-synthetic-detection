"""Resource limit checks."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from vitgp.config.schema import ResourcesConfig
from vitgp.errors import ResourceError
from vitgp.utils import resources
from vitgp.utils.resources import (
    THREAD_ENV_VARS,
    apply_thread_limits,
    check_memory_guard,
    check_resources,
)


def make(n_jobs=1, blas_threads=1, device="cpu", memory_guard_gb=0.0) -> ResourcesConfig:
    return ResourcesConfig(
        n_jobs=n_jobs, blas_threads=blas_threads, device=device, memory_guard_gb=memory_guard_gb
    )


def test_conservative_defaults_pass() -> None:
    assert check_resources(make(), logical_cores=8) == []


def test_too_many_jobs() -> None:
    with pytest.raises(ResourceError, match="exceeds the 8 logical cores"):
        check_resources(make(n_jobs=9), logical_cores=8)


def test_nested_oversubscription() -> None:
    with pytest.raises(ResourceError, match="oversubscription"):
        check_resources(make(n_jobs=4, blas_threads=4), logical_cores=8)


def test_all_cores_warning() -> None:
    warnings = check_resources(make(n_jobs=4, blas_threads=2), logical_cores=8)
    assert any("all 8 logical cores" in w for w in warnings)


def test_cuda_warning() -> None:
    assert any("CUDA" in w for w in check_resources(make(device="cuda"), logical_cores=8))


def test_unknown_core_count(monkeypatch) -> None:
    monkeypatch.setattr(resources.os, "cpu_count", lambda: None)
    assert "unavailable" in check_resources(make())[0]


def test_apply_thread_limits(monkeypatch) -> None:
    for name in THREAD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    pools = apply_thread_limits(1)
    assert all(os.environ[name] == "1" for name in THREAD_ENV_VARS)
    assert all(pool["num_threads"] == 1 for pool in pools)


def test_apply_thread_limits_rejects_zero() -> None:
    with pytest.raises(ResourceError):
        apply_thread_limits(0)


def test_memory_guard(monkeypatch) -> None:
    monkeypatch.setattr(
        resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=1 * 1024**3)
    )
    assert check_memory_guard(0) == pytest.approx(1.0)
    assert check_memory_guard(0.5) == pytest.approx(1.0)
    with pytest.raises(ResourceError, match="memory guard"):
        check_memory_guard(2.0)
