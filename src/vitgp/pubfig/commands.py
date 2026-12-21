"""``vitgp figures build | verify | package``: publication figures from stored results."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from vitgp.data.commands import EXIT_OK, Context
from vitgp.errors import IntegrityError


def cmd_build(ctx: Context, args: argparse.Namespace) -> int:
    from vitgp.pubfig import build

    m = build.build(ctx.paths.project_root, ctx.config.seeds.master_seed, args.workers)
    print(f"{len(m['figures'])} figures written to {build.OUT}")
    print(f"reference checks passed: {m['reference_checks_passed']}")
    return EXIT_OK


def cmd_verify(ctx: Context, args: argparse.Namespace) -> int:
    from vitgp.pubfig import build

    r = build.verify(ctx.paths.project_root, ctx.config.seeds.master_seed, args.workers)
    print(json.dumps(r, indent=1))
    if r["not_reproduced"] or r["changed_on_disk"]:
        raise IntegrityError("publication figures differ from their provenance manifest")
    if not (r["sources_unchanged"] and r["protected_state_unchanged"]):
        raise IntegrityError("sources or protected artifacts changed since the figures were built")
    return EXIT_OK


def cmd_package(ctx: Context, args: argparse.Namespace) -> int:
    from vitgp.pubfig import build

    print(json.dumps(build.package(ctx.paths.project_root), indent=1))
    return EXIT_OK


def add_figures_parser(commands: argparse._SubParsersAction, dispatch: Callable) -> None:
    figures = commands.add_parser("figures", help="publication figures from stored results")
    sub = figures.add_subparsers(dest="figures_command", metavar="SUBCOMMAND", required=True)
    for name, text, handler in (
        ("build", "generate all figures, captions, LaTeX snippets and provenance", cmd_build),
        ("verify", "re-render in memory and compare with the provenance manifest", cmd_verify),
        ("package", "write the publication-safe ZIP archive", cmd_package),
    ):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--config", type=Path, default=None, help="project configuration")
        p.add_argument("--workers", type=int, default=3, help="figures rendered at the same time")
        p.set_defaults(handler=lambda args, root=None, h=handler: dispatch(h, args))
