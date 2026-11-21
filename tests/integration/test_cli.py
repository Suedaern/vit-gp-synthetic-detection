"""CLI integration tests (in-process via main() and as a real subprocess)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from vitgp import __version__
from vitgp.cli import EXIT_CONFIG, EXIT_INTERNAL, EXIT_OK, EXIT_USAGE, EXIT_VITGP, main


def test_help(capsys) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code == EXIT_OK
    out = " ".join(capsys.readouterr().out.split())  # argparse wraps lines
    assert "env" in out
    assert "config" in out
    assert "data" in out
    assert "only by the explicit 'vitgp data acquire'" in out
    assert "No command downloads model weights" in out


def test_version(capsys) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == EXIT_OK
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["unknown"], ["config"], ["config", "validate", "--bogus"]])
def test_usage_errors(argv, capsys) -> None:
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code == EXIT_USAGE
    assert "usage:" in capsys.readouterr().err


def test_config_validate_default(project_dir: Path, capsys) -> None:
    code = main(["--project-root", str(project_dir), "config", "validate"])
    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert "Configuration OK" in out
    assert "config_hash    : " in out
    assert str(project_dir.resolve() / "artifacts" / "runs") in out


def test_config_validate_explicit_path(project_dir: Path, valid_config_dict, write_yaml, capsys):
    path = write_yaml(valid_config_dict, "custom.yaml")
    assert (
        main(["--project-root", str(project_dir), "config", "validate", "--config", str(path)]) == 0
    )
    assert str(path) in capsys.readouterr().out


def test_config_validate_invalid(project_dir: Path, valid_config_dict, write_yaml, capsys) -> None:
    valid_config_dict["resources"]["n_jobs"] = -1
    valid_config_dict["resources"]["typo_field"] = 1
    path = write_yaml(valid_config_dict, "bad.yaml")
    code = main(["--project-root", str(project_dir), "config", "validate", "--config", str(path)])
    err = capsys.readouterr().err
    assert code == EXIT_CONFIG
    assert "resources.n_jobs" in err
    assert "resources.typo_field: unknown field" in err


def test_config_validate_missing_file(project_dir: Path, capsys) -> None:
    code = main(["--project-root", str(project_dir), "config", "validate", "--config", "nope.yaml"])
    assert code == EXIT_CONFIG
    assert "not found" in capsys.readouterr().err


def test_config_validate_without_project_root(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["config", "validate"]) == EXIT_CONFIG
    assert "no project root found" in capsys.readouterr().err


def test_config_validate_outside_project_with_config(
    tmp_path: Path, monkeypatch, valid_config_dict, write_yaml, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    path = write_yaml(valid_config_dict)
    assert main(["config", "validate", "--config", str(path)]) == EXIT_OK
    assert "paths not resolved" in capsys.readouterr().out


def test_bad_project_root(tmp_path: Path, capsys) -> None:
    code = main(["--project-root", str(tmp_path / "missing"), "config", "validate"])
    assert code == EXIT_CONFIG


def test_resource_error_exit_code(project_dir: Path, valid_config_dict, write_yaml, capsys) -> None:
    valid_config_dict["resources"]["n_jobs"] = 64
    path = write_yaml(valid_config_dict)
    code = main(["--project-root", str(project_dir), "config", "validate", "--config", str(path)])
    assert code == EXIT_VITGP
    assert "logical cores" in capsys.readouterr().err


def test_internal_error_exit_code(project_dir: Path, monkeypatch, capsys) -> None:
    import vitgp.config

    def boom(path):
        raise RuntimeError("bug")

    monkeypatch.setattr(vitgp.config, "load_config", boom)
    code = main(["--project-root", str(project_dir), "config", "validate"])
    assert code == EXIT_INTERNAL
    assert "unexpected internal error" in capsys.readouterr().err


def test_env_human(project_dir: Path, capsys) -> None:
    assert main(["--project-root", str(project_dir), "env"]) == EXIT_OK
    out = capsys.readouterr().out
    for label in ("Python", "CPU", "RAM", "GPU", "PyTorch", "Packages", "Git"):
        assert label in out


def test_env_json_and_output_file(project_dir: Path, tmp_path: Path, capsys) -> None:
    out_file = tmp_path / "env.json"
    code = main(["--project-root", str(project_dir), "env", "--json", "--output", str(out_file)])
    assert code == EXIT_OK
    stdout = capsys.readouterr().out
    report = json.loads(stdout[stdout.index("{") :])
    assert report["python"]["version"].startswith("3.12")
    assert json.loads(out_file.read_text(encoding="utf-8"))["packages"] == report["packages"]


def test_cli_creates_no_data_or_artifacts(project_dir: Path, capsys) -> None:
    before = sorted(p.relative_to(project_dir) for p in project_dir.rglob("*"))
    main(["--project-root", str(project_dir), "env"])
    main(["--project-root", str(project_dir), "config", "validate"])
    after = sorted(p.relative_to(project_dir) for p in project_dir.rglob("*"))
    assert before == after


# --------------------------------------------------------------- real subprocess
def _run(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vitgp", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_subprocess_help(project_dir: Path) -> None:
    result = _run("--help", cwd=project_dir)
    assert result.returncode == 0
    assert "usage: vitgp" in result.stdout


def test_subprocess_config_validate_discovers_root(project_dir: Path) -> None:
    result = _run("config", "validate", cwd=project_dir)
    assert result.returncode == 0, result.stderr
    assert "Configuration OK" in result.stdout


def test_subprocess_invalid_config_exit_code(project_dir: Path) -> None:
    cfg = project_dir / "configs" / "default.yaml"
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    data["seeds"]["master_seed"] = "not-an-int"
    cfg.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = _run("config", "validate", cwd=project_dir)
    assert result.returncode == EXIT_CONFIG
    assert "seeds.master_seed" in result.stderr


def test_subprocess_env(project_dir: Path) -> None:
    result = _run("env", "--json", cwd=project_dir)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["cpu"]["logical_cores"] >= 1
