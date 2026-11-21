"""Dataset-root discovery and file enumeration (no image decoding).

The expected layout is ``<root>/<split_dir>/<CLASS>/<file>``. The dataset root
is searched (breadth-first, at most three levels deep) inside the extraction
directory so that a wrapping top-level folder in the archive is tolerated, but
an ambiguous layout is a fatal error rather than a guess.

``image_id`` = ``"<split>/<CLASS>/<filename>"`` with the *canonical* split key
(``train``/``test``), independent of the directory spelling. Entries are sorted
by ``image_id`` (Unicode code-point order), which is platform-independent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from vitgp.config.schema import DatasetConfig
from vitgp.errors import DataError

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
SPLITS = ("train", "test")
FATAL = "fatal"
WARNING = "warning"


@dataclass(frozen=True)
class ImageEntry:
    image_id: str
    split: str
    class_name: str
    label: int
    relpath: str  # POSIX, relative to the dataset root


@dataclass(frozen=True)
class Issue:
    severity: str  # "fatal" | "warning"
    code: str
    message: str
    relpath: str | None = None


@dataclass
class Discovery:
    root: Path
    entries: list[ImageEntry] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    def entries_for(self, split: str) -> list[ImageEntry]:
        return [e for e in self.entries if e.split == split]


def find_dataset_root(base: Path, dataset: DatasetConfig, max_depth: int = 3) -> Path:
    """Locate the single directory that contains both split directories."""
    wanted = {dataset.split_dirs.train, dataset.split_dirs.test}
    candidates: list[Path] = []
    frontier = [base]
    for _ in range(max_depth + 1):
        next_frontier: list[Path] = []
        for directory in frontier:
            try:
                children = sorted(
                    p for p in directory.iterdir() if p.is_dir() and not p.is_symlink()
                )
            except OSError as exc:
                raise DataError(f"cannot list {directory}: {exc}") from exc
            if wanted <= {c.name for c in children}:
                candidates.append(directory)
            else:
                next_frontier.extend(children)
        frontier = next_frontier
    if not candidates:
        raise DataError(
            f"no directory containing both {sorted(wanted)} found within "
            f"{max_depth} levels of {base}"
        )
    if len(candidates) > 1:
        raise DataError(f"ambiguous dataset layout; several candidate roots: {candidates[:5]}")
    return candidates[0]


def discover(base: Path, dataset: DatasetConfig) -> Discovery:
    """Enumerate image files and record structural issues (fatal vs. warning)."""
    root = find_dataset_root(base, dataset)
    found = Discovery(root=root)
    split_dir_names = {"train": dataset.split_dirs.train, "test": dataset.split_dirs.test}
    ignored = set(dataset.ignored_names)
    seen_ids: dict[str, str] = {}

    def issue(severity: str, code: str, message: str, relpath: str | None = None) -> None:
        found.issues.append(Issue(severity, code, message, relpath))

    for entry in sorted(os.scandir(root), key=lambda e: e.name):
        if entry.name not in split_dir_names.values():
            sev = WARNING
            issue(
                sev,
                "UNEXPECTED_ROOT_ENTRY",
                "entry at dataset root is not a split directory",
                entry.name,
            )

    for split in SPLITS:
        split_dir = root / split_dir_names[split]
        present_classes = set()
        for entry in sorted(os.scandir(split_dir), key=lambda e: e.name):
            rel = f"{split_dir_names[split]}/{entry.name}"
            if entry.is_symlink():
                issue(FATAL, "SYMLINK", "symbolic links are not allowed in the dataset", rel)
            elif entry.is_dir():
                if entry.name not in dataset.label_map:
                    issue(
                        FATAL,
                        "UNEXPECTED_CLASS_DIR",
                        f"class directory not in label_map {sorted(dataset.label_map)}",
                        rel,
                    )
                else:
                    present_classes.add(entry.name)
            elif entry.name in ignored:
                issue(WARNING, "IGNORED_SYSTEM_FILE", "OS metadata file ignored", rel)
            else:
                issue(
                    WARNING,
                    "UNEXPECTED_FILE_IN_SPLIT",
                    "file directly inside a split directory ignored",
                    rel,
                )
        for class_name in sorted(set(dataset.label_map) - present_classes):
            issue(
                FATAL,
                "MISSING_CLASS_DIR",
                f"class directory {class_name!r} missing in split {split!r}",
                f"{split_dir_names[split]}/{class_name}",
            )
        for class_name in sorted(present_classes):
            class_dir = split_dir / class_name
            for entry in sorted(os.scandir(class_dir), key=lambda e: e.name):
                rel = f"{split_dir_names[split]}/{class_name}/{entry.name}"
                if entry.is_symlink():
                    issue(FATAL, "SYMLINK", "symbolic links are not allowed in the dataset", rel)
                    continue
                if entry.is_dir():
                    issue(
                        FATAL,
                        "NESTED_DIRECTORY",
                        "unexpected subdirectory inside a class directory",
                        rel,
                    )
                    continue
                if entry.name in ignored:
                    issue(WARNING, "IGNORED_SYSTEM_FILE", "OS metadata file ignored", rel)
                    continue
                if Path(entry.name).suffix.lower() not in IMAGE_EXTENSIONS:
                    issue(FATAL, "UNEXPECTED_FILE", "non-image file inside a class directory", rel)
                    continue
                image_id = f"{split}/{class_name}/{entry.name}"
                key = image_id.casefold()
                if key in seen_ids:
                    issue(
                        FATAL,
                        "DUPLICATE_IMAGE_ID",
                        f"identifier collides (case-insensitively) with {seen_ids[key]!r}",
                        rel,
                    )
                    continue
                seen_ids[key] = image_id
                found.entries.append(
                    ImageEntry(image_id, split, class_name, dataset.label_map[class_name], rel)
                )
    found.entries.sort(key=lambda e: e.image_id)
    return found
