"""Environment reporting and Git provenance (must fail gracefully, never leak secrets)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from vitgp.utils import environment, git
from vitgp.utils.environment import collect_environment, nvidia_gpu_info, package_versions
from vitgp.utils.git import git_info

NVIDIA_LIST = "NVIDIA GeForce GTX 1650, 4096, 552.44\n"
NVIDIA_HEADER = "| NVIDIA-SMI 552.44   Driver Version: 552.44   CUDA Version: 12.4 |\n"


def fake_runner(cmd):
    return NVIDIA_LIST if len(cmd) > 1 else NVIDIA_HEADER


def test_report_is_json_serialisable(tmp_path: Path) -> None:
    report = collect_environment(tmp_path, gpu_runner=fake_runner)
    json.dumps(report)
    for key in ("python", "os", "cpu", "memory", "gpu", "torch", "packages", "git", "env_vars"):
        assert key in report
    assert report["python"]["version"].startswith("3.12")
    assert report["memory"]["total_bytes"] > 0
    assert report["cpu"]["logical_cores"] >= 1
    assert "all_packages" in report


def test_package_versions() -> None:
    versions = package_versions(("numpy", "definitely-not-installed-pkg"))
    assert versions["numpy"]
    assert versions["definitely-not-installed-pkg"] is None


def test_gpu_parsing_separates_driver_cuda_version() -> None:
    info = nvidia_gpu_info(fake_runner)
    assert info["available"] is True
    assert info["gpus"] == [
        {"name": "NVIDIA GeForce GTX 1650", "memory_total_mib": 4096, "driver_version": "552.44"}
    ]
    assert info["driver_supported_cuda_version"] == "12.4"
    assert "cuda_runtime_version" not in info  # runtime belongs to the torch section


def test_gpu_missing_nvidia_smi_is_graceful() -> None:
    def missing(cmd):
        raise FileNotFoundError("nvidia-smi")

    info = nvidia_gpu_info(missing)
    assert info["available"] is False
    assert "not found" in info["error"]


def test_gpu_failing_nvidia_smi_is_graceful() -> None:
    def failing(cmd):
        raise subprocess.CalledProcessError(9, cmd)

    info = nvidia_gpu_info(failing)
    assert info["available"] is False
    assert "CalledProcessError" in info["error"]


def test_gpu_header_failure_keeps_listing() -> None:
    def partial(cmd):
        if len(cmd) == 1:
            raise subprocess.TimeoutExpired(cmd, 1)
        return NVIDIA_LIST + "malformed line\n"

    info = nvidia_gpu_info(partial)
    assert info["available"] is True
    assert len(info["gpus"]) == 1
    assert info["driver_supported_cuda_version"] is None


def test_torch_not_installed_reported(monkeypatch) -> None:
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: None)
    assert environment.torch_info() == {"installed": False}


def _fake_torch(cuda_available: bool):
    from types import SimpleNamespace

    return SimpleNamespace(
        __version__="9.9.9+fake",
        version=SimpleNamespace(cuda="12.1"),
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            device_count=lambda: 1,
            get_device_name=lambda i: "Fake GPU",
        ),
        backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 90100)),
    )


@pytest.mark.parametrize("cuda_available", [True, False])
def test_torch_runtime_reported_separately(monkeypatch, cuda_available) -> None:
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(environment.sys.modules, "torch", _fake_torch(cuda_available))
    info = environment.torch_info()
    assert info["installed"] is True
    assert info["cuda_runtime_version"] == "12.1"  # torch build runtime, not the driver's
    assert info["cuda_available"] is cuda_available
    assert info["devices"] == (["Fake GPU"] if cuda_available else [])


def test_broken_torch_install_does_not_crash(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "torch":
            raise OSError("DLL load failed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: object())
    monkeypatch.delitem(environment.sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", failing_import)
    info = environment.torch_info()
    assert info["installed"] is True
    assert "DLL load failed" in info["import_error"]


def test_secrets_never_reported(monkeypatch, tmp_path: Path) -> None:
    # Isolate from the host: CI sets allow-listed variables such as PYTHONHASHSEED.
    for name in environment.ENV_VAR_ALLOWLIST:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_KEY", "super-secret-value")
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    report = collect_environment(tmp_path, gpu_runner=fake_runner)
    serialised = json.dumps(report)
    assert "super-secret-value" not in serialised
    assert "hf_secret" not in serialised
    assert "KAGGLE" not in serialised
    assert report["env_vars"] == {"OMP_NUM_THREADS": "1"}


def test_cpu_model_fallback(monkeypatch) -> None:
    monkeypatch.setattr(environment.sys, "platform", "unknown-os")
    monkeypatch.setattr(environment.platform, "processor", lambda: "generic")
    assert environment.cpu_model() == "generic"


# ------------------------------------------------------------------------- git
def test_git_unavailable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(git.shutil, "which", lambda name: None)
    info = git_info(tmp_path)
    assert info.available is False
    assert "not found" in info.error


def test_not_a_repository(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    info = git_info(tmp_path)
    assert info.available is False


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_commit_and_dirty_state(tmp_path: Path) -> None:
    def run(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    run("init", "-q")
    empty = git_info(tmp_path)
    assert empty.available is True
    assert empty.commit is None  # no commits yet

    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    run("add", "a.txt")
    run("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "init")
    clean = git_info(tmp_path)
    assert clean.dirty is False
    assert clean.commit is not None
    assert len(clean.commit) == 40

    (tmp_path / "untracked.txt").write_text("u", encoding="utf-8")
    assert git_info(tmp_path).dirty is True
