"""Git provenance (commit hash, dirty flag, branch). Fails gracefully without Git."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_TIMEOUT_S = 15


@dataclass(frozen=True)
class GitInfo:
    """Git state of a working tree.

    ``dirty`` counts modified, staged *and untracked* (non-ignored) files, which
    is the conservative choice for provenance.
    """

    available: bool
    commit: str | None = None
    branch: str | None = None
    dirty: bool | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git(args: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        check=True,
    )
    return completed.stdout.strip()


def git_info(repo_dir: str | Path) -> GitInfo:
    """Return Git provenance for ``repo_dir`` without ever raising."""
    if shutil.which("git") is None:
        return GitInfo(available=False, error="git executable not found on PATH")
    cwd = Path(repo_dir)
    try:
        if _git(["rev-parse", "--is-inside-work-tree"], cwd) != "true":
            return GitInfo(available=False, error="not inside a git work tree")
    except (subprocess.SubprocessError, OSError) as exc:
        return GitInfo(available=False, error=f"not a git repository ({type(exc).__name__})")
    try:
        commit: str | None = _git(["rev-parse", "HEAD"], cwd)
    except subprocess.SubprocessError:
        commit = None  # repository without commits
    try:
        branch: str | None = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    except subprocess.SubprocessError:
        branch = None
    try:
        dirty: bool | None = bool(_git(["status", "--porcelain", "--untracked-files=normal"], cwd))
    except subprocess.SubprocessError as exc:
        return GitInfo(True, commit, branch, None, f"git status failed: {exc}")
    return GitInfo(available=True, commit=commit, branch=branch, dirty=dirty)
