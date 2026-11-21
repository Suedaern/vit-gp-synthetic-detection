"""Mechanical split-integrity validation of the acquired dataset.

Fatal findings make the report ``FAIL`` (indexing is then refused); warnings
are reported but do not block. Nothing is repaired, removed or replaced.

Fatal: missing/unexpected class directories, symlinks, nested directories,
non-image files in class directories, duplicate identifiers, unreadable or
truncated images, disallowed formats, unexpected image dimensions, and class
counts that differ from the configured official counts.

Warnings: unexpected entries at the dataset root or directly inside a split
directory, ignored OS metadata files, non-RGB colour modes, and file
extensions that disagree with the decoded format.

For the official test split only mechanical, split-level information is
reported (per-class *counts*, which the validation requires, and split-level
format/size/mode tallies); no per-class test statistics are produced.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from vitgp.config.schema import DatasetConfig
from vitgp.data.discovery import FATAL, SPLITS, WARNING, Discovery, Issue, discover
from vitgp.data.images import probe_image
from vitgp.utils.parallel import bounded_map

VALIDATION_SCHEMA_VERSION = 1
_MAX_EXAMPLES = 10
_EXTENSION_FORMATS = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP",
    ".webp": "WEBP", ".tif": "TIFF", ".tiff": "TIFF",
}  # fmt: skip


def _summarise(issues: list[Issue], severity: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[Issue]] = {}
    for item in issues:
        if item.severity == severity:
            grouped.setdefault(item.code, []).append(item)
    return [
        {
            "code": code,
            "count": len(items),
            "message": items[0].message,
            "examples": [i.relpath for i in items[:_MAX_EXAMPLES] if i.relpath],
        }
        for code, items in sorted(grouped.items())
    ]


def validate_dataset(base: Path, dataset: DatasetConfig, *, n_jobs: int = 1) -> dict[str, Any]:
    """Validate the extracted dataset under ``base``; return a JSON-serialisable report."""
    found: Discovery = discover(base, dataset)
    issues = list(found.issues)
    probes = list(
        bounded_map(
            probe_image, [str(found.root / e.relpath) for e in found.entries], n_jobs=n_jobs
        )
    )

    counts = {s: dict.fromkeys(sorted(dataset.label_map), 0) for s in SPLITS}
    formats = {s: Counter() for s in SPLITS}
    sizes = {s: Counter() for s in SPLITS}
    modes = {s: Counter() for s in SPLITS}
    train_formats_by_class: dict[str, Counter] = {c: Counter() for c in sorted(dataset.label_map)}
    expected_size = tuple(dataset.expected_image_size)
    allowed = set(dataset.allowed_formats)
    readable = dict.fromkeys(SPLITS, 0)

    for entry, probe in zip(found.entries, probes, strict=True):
        counts[entry.split][entry.class_name] += 1
        if not probe["ok"]:
            issues.append(
                Issue(
                    FATAL,
                    "CORRUPT_IMAGE",
                    "image cannot be fully decoded (corrupt or truncated)",
                    entry.relpath,
                )
            )
            continue
        readable[entry.split] += 1
        fmt, size, mode = probe["format"], (probe["width"], probe["height"]), probe["mode"]
        formats[entry.split][fmt] += 1
        sizes[entry.split][f"{size[0]}x{size[1]}"] += 1
        modes[entry.split][mode] += 1
        if entry.split == "train":
            train_formats_by_class[entry.class_name][fmt] += 1
        if fmt not in allowed:
            issues.append(
                Issue(
                    FATAL,
                    "FORMAT_NOT_ALLOWED",
                    f"decoded format not in {sorted(allowed)}",
                    entry.relpath,
                )
            )
        if size != expected_size:
            issues.append(
                Issue(
                    FATAL,
                    "UNEXPECTED_IMAGE_SIZE",
                    f"size differs from expected {expected_size}",
                    entry.relpath,
                )
            )
        if mode != "RGB":
            issues.append(
                Issue(
                    WARNING,
                    "NON_RGB_MODE",
                    "colour mode is not RGB (will be converted to RGB downstream)",
                    entry.relpath,
                )
            )
        expected_fmt = _EXTENSION_FORMATS.get(Path(entry.relpath).suffix.lower())
        if expected_fmt and fmt != expected_fmt:
            issues.append(
                Issue(
                    WARNING,
                    "EXTENSION_FORMAT_MISMATCH",
                    "file extension disagrees with decoded format",
                    entry.relpath,
                )
            )

    expected_counts = dataset.expected_counts.model_dump()
    for split in SPLITS:
        for class_name, expected in expected_counts[split].items():
            actual = counts[split][class_name]
            if actual != expected:
                issues.append(
                    Issue(
                        FATAL,
                        "COUNT_MISMATCH",
                        f"{split}/{class_name}: expected {expected} images, found {actual}",
                        f"{split}/{class_name}",
                    )
                )

    fatal = _summarise(issues, FATAL)
    warnings = _summarise(issues, WARNING)
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "status": "FAIL" if fatal else "PASS",
        "dataset_root_relative_to_extraction": found.root.relative_to(base).as_posix() or ".",
        "label_map": dict(dataset.label_map),
        "counts": counts,
        "expected_counts": expected_counts,
        "n_images": len(found.entries),
        "n_readable": readable,
        "formats": {s: dict(sorted(formats[s].items())) for s in SPLITS},
        "train_formats_by_class": {
            c: dict(sorted(v.items())) for c, v in train_formats_by_class.items()
        },
        "image_sizes": {s: dict(sorted(sizes[s].items())) for s in SPLITS},
        "modes": {s: dict(sorted(modes[s].items())) for s in SPLITS},
        "fatal": fatal,
        "warnings": warnings,
        "n_fatal": sum(item["count"] for item in fatal),
        "n_warnings": sum(item["count"] for item in warnings),
    }
