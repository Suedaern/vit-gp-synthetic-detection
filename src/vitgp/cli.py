"""Command-line interface.

Commands (none downloads model weights or trains models):
    vitgp env                  report hardware/software environment
    vitgp config validate      validate a configuration file and print its hash
    vitgp data acquire         EXPLICITLY acquire CIFAKE (--kaggle | --archive PATH)
    vitgp data status|validate|index|audit|integrity|folds|verify

Exit codes:
    0  success
    1  unexpected internal error (bug)
    2  command-line usage error (argparse)
    3  configuration error
    4  other vitgp error (integrity, resources, data artifacts, test-access refusal)
    5  dataset validation failed (fatal findings)
    6  acquisition cannot proceed (credentials/tool/disk/conflict; see message)
    7  cross-split integrity check found overlap (review required)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vitgp import __version__
from vitgp.errors import AcquisitionError, ConfigError, ValidationFailedError, VitgpError

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_CONFIG = 3
EXIT_VITGP = 4
EXIT_VALIDATION = 5
EXIT_ACQUISITION = 6
EXIT_REVIEW_REQUIRED = 7

logger = logging.getLogger("vitgp.cli")


def _gib(n_bytes: int | None) -> str:
    return "unknown" if n_bytes is None else f"{n_bytes / 1024**3:.2f} GiB"


def _project_root(args: argparse.Namespace) -> Path | None:
    from vitgp.config import find_project_root

    if args.project_root is not None:
        root = Path(args.project_root)
        if not root.is_dir():
            raise ConfigError(f"--project-root {root} is not a directory")
        return root.resolve()
    return find_project_root()


# ----------------------------------------------------------------------------- env
def _format_env(report: dict[str, Any]) -> str:
    gpu = report["gpu"]
    torch = report["torch"]
    git = report["git"]
    lines = [
        f"vitgp {report['packages'].get('vitgp')}",
        f"Python      {report['python']['version']} ({report['python']['implementation']})",
        f"OS          {report['os']['platform']}",
        f"CPU         {report['cpu']['model']} | logical cores: {report['cpu']['logical_cores']}"
        f" | physical cores: {report['cpu']['physical_cores']}",
        f"RAM         total {_gib(report['memory']['total_bytes'])}"
        f" | available {_gib(report['memory']['available_bytes'])}",
    ]
    if gpu["available"]:
        for device in gpu["gpus"]:
            lines.append(
                f"GPU         {device['name']} | {device['memory_total_mib']} MiB"
                f" | driver {device['driver_version']}"
            )
        lines.append(
            f"CUDA        driver supports up to {gpu['driver_supported_cuda_version']}"
            " (this is NOT the PyTorch CUDA runtime)"
        )
    else:
        lines.append(f"GPU         none detected ({gpu['error']})")
    if torch.get("installed"):
        lines.append(
            f"PyTorch     {torch.get('version')} | CUDA runtime {torch.get('cuda_runtime_version')}"
            f" | cuda_available={torch.get('cuda_available')}"
        )
    else:
        lines.append("PyTorch     not installed (introduced in PHASE 3)")
    lines.append("Packages    " + ", ".join(f"{k}={v}" for k, v in report["packages"].items() if v))
    if git.get("available"):
        lines.append(
            f"Git         {git.get('commit')} on {git.get('branch')} | dirty={git.get('dirty')}"
        )
    else:
        lines.append(f"Git         unavailable ({git.get('error')})")
    threads = ", ".join(f"{p['internal_api']}:{p['num_threads']}" for p in report["thread_pools"])
    lines.append(f"Threads     {threads or 'no BLAS/OpenMP pools loaded'}")
    return "\n".join(lines)


def _cmd_env(args: argparse.Namespace) -> int:
    from vitgp.utils.environment import collect_environment
    from vitgp.utils.fileio import atomic_write_json

    root = _project_root(args)
    report = collect_environment(root, include_all_packages=args.json or args.output is not None)
    if args.output is not None:
        atomic_write_json(args.output, report)
        print(f"Environment report written to {args.output}")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.output is None:
        print(_format_env(report))
    return EXIT_OK


# -------------------------------------------------------------------------- config
def _cmd_config_validate(args: argparse.Namespace) -> int:
    from vitgp.config import DEFAULT_CONFIG_RELPATH, config_hash, load_config, resolve_paths
    from vitgp.utils.resources import check_resources

    root = _project_root(args)
    if args.config is not None:
        config_path = Path(args.config)
    elif root is not None:
        config_path = root / DEFAULT_CONFIG_RELPATH
    else:
        raise ConfigError(
            "no --config given and no project root found (looked for pyproject.toml and "
            f"{DEFAULT_CONFIG_RELPATH.as_posix()} in the current directory and its parents); "
            "pass --config PATH or --project-root DIR"
        )
    config = load_config(config_path)
    warnings = check_resources(config.resources)
    res = config.resources
    lines = [
        f"Configuration OK: {config_path}",
        f"  schema_version : {config.schema_version}",
        f"  config_hash    : {config_hash(config)}",
        f"  master_seed    : {config.seeds.master_seed}",
        f"  resources      : n_jobs={res.n_jobs} blas_threads={res.blas_threads} "
        f"memory_guard_gb={res.memory_guard_gb} device={res.device}",
    ]
    if root is not None:
        paths = resolve_paths(config, root)
        lines += [
            f"  project_root   : {paths.project_root}",
            f"  data_dir       : {paths.data_dir}",
            f"  artifacts_dir  : {paths.artifacts_dir}",
            f"  runs_dir       : {paths.runs_dir}",
        ]
    else:
        lines.append("  (paths not resolved: project root unknown)")
    lines += [f"  warning        : {w}" for w in warnings]
    print("\n".join(lines))
    return EXIT_OK


# -------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vitgp",
        description=(
            "Research tooling for evolutionary symbolic classification of ViT embeddings. "
            "Data is acquired only by the explicit 'vitgp data acquire' command. "
            "No command downloads model weights or trains models."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="console log verbosity (default: WARNING)",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="project root directory (default: nearest parent containing pyproject.toml "
        "and configs/default.yaml)",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    env = commands.add_parser(
        "env",
        help="report hardware/software environment (read-only)",
        description="Report Python, OS, CPU, RAM, GPU/driver, PyTorch/CUDA runtime (if "
        "installed), package versions and Git state. Never prints credentials.",
    )
    env.add_argument("--json", action="store_true", help="print the full report as JSON")
    env.add_argument("--output", type=Path, default=None, help="write the JSON report to a file")
    env.set_defaults(handler=_cmd_env)

    config = commands.add_parser("config", help="configuration utilities")
    config_commands = config.add_subparsers(
        dest="config_command", metavar="SUBCOMMAND", required=True
    )
    validate = config_commands.add_parser(
        "validate",
        help="validate a configuration file and print its hash",
        description="Load a YAML configuration with safe parsing, validate it against the "
        "schema (unknown fields rejected), check resource limits against this machine, and "
        "print the deterministic configuration hash.",
    )
    validate.add_argument(
        "--config",
        type=Path,
        default=None,
        help="configuration file (default: <project-root>/configs/default.yaml)",
    )
    validate.set_defaults(handler=_cmd_config_validate)

    from vitgp.data.commands import add_data_parser

    add_data_parser(commands, _dispatch_data)

    from vitgp.features.commands import add_features_parser

    add_features_parser(commands, _dispatch_data)

    from vitgp.evaluation.commands import add_eval_parser

    add_eval_parser(commands, _dispatch_data)

    from vitgp.final.commands import add_final_parser

    add_final_parser(commands, _dispatch_data)

    from vitgp.pubfig.commands import add_figures_parser

    add_figures_parser(commands, _dispatch_data)
    return parser


def _dispatch_data(handler: Any, args: argparse.Namespace) -> int:
    from vitgp.data.commands import _context

    return handler(_context(args, _project_root(args)), args)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)  # exits with code 2 on usage errors
    from vitgp.utils.log import configure_logging

    configure_logging(args.log_level)
    try:
        return int(args.handler(args))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except ValidationFailedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_VALIDATION
    except AcquisitionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ACQUISITION
    except VitgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_VITGP
    except Exception:
        logger.exception("unexpected internal error")
        print("error: unexpected internal error (see traceback above)", file=sys.stderr)
        return EXIT_INTERNAL
