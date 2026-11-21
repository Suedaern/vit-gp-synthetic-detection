"""Deterministic dataset index.

One CSV per official partition, sorted by ``image_id``, UTF-8 with ``\\n`` line
endings, containing only project-independent relative paths:

    image_id, split, relpath, label, class_name, sha256, pixel_sha256,
    width, height, format, mode, file_size

``relpath`` is relative to the dataset root, which is recorded (project-
relative) in the index manifest together with the validation report and
acquisition identities. The training index lives in ``index/train_index.csv``.
The test index lives in ``index/restricted/test_index.csv`` and can be read
only through :mod:`vitgp.data.restricted`; :func:`load_train_index` never
returns test records.
"""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from vitgp.config.schema import DatasetConfig
from vitgp.data.discovery import discover
from vitgp.data.images import index_record
from vitgp.data.manifest import verify_artifact
from vitgp.errors import DataError, IntegrityError
from vitgp.utils.fileio import atomic_write_text
from vitgp.utils.parallel import bounded_map

INDEX_SCHEMA_VERSION = 1
TRAIN_INDEX_NAME = "train_index.csv"
TEST_INDEX_RELPATH = "restricted/test_index.csv"


@dataclass(frozen=True)
class IndexRecord:
    image_id: str
    split: str
    relpath: str
    label: int
    class_name: str
    sha256: str
    pixel_sha256: str
    width: int
    height: int
    format: str
    mode: str
    file_size: int


INDEX_FIELDS = tuple(f.name for f in fields(IndexRecord))
_INT_FIELDS = {"label", "width", "height", "file_size"}


def build_index_records(
    base: Path, dataset: DatasetConfig, *, n_jobs: int = 1
) -> tuple[Path, list[IndexRecord]]:
    """Hash and describe every image; returns the dataset root and sorted records."""
    found = discover(base, dataset)
    fatal = [i for i in found.issues if i.severity == "fatal"]
    if fatal:
        raise DataError(
            f"dataset layout has {len(fatal)} fatal issue(s); run 'vitgp data validate'"
        )
    infos = bounded_map(
        index_record, [str(found.root / e.relpath) for e in found.entries], n_jobs=n_jobs
    )
    records = [
        IndexRecord(
            image_id=e.image_id, split=e.split, relpath=e.relpath, label=e.label,
            class_name=e.class_name, **info,
        )
        for e, info in zip(found.entries, infos, strict=True)
    ]  # fmt: skip
    return found.root, records


def index_to_csv(records: list[IndexRecord]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=INDEX_FIELDS, lineterminator="\n")
    writer.writeheader()
    for record in sorted(records, key=lambda r: r.image_id):
        writer.writerow(asdict(record))
    return buffer.getvalue()


def write_index(path: Path, records: list[IndexRecord]) -> None:
    atomic_write_text(path, index_to_csv(records), overwrite=False)


def read_index_csv(path: Path) -> list[IndexRecord]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != INDEX_FIELDS:
            raise IntegrityError(f"{path}: unexpected index columns {reader.fieldnames}")
        records = [
            IndexRecord(**{k: int(v) if k in _INT_FIELDS else v for k, v in row.items()})
            for row in reader
        ]
    ids = [r.image_id for r in records]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise IntegrityError(f"{path}: index is not sorted by unique image_id")
    return records


def load_train_index(index_dir: Path, dataset_id: str) -> list[IndexRecord]:
    """Verify the index artifact and return training records only."""
    verify_artifact(index_dir, kind="index", dataset_id=dataset_id)
    records = read_index_csv(index_dir / TRAIN_INDEX_NAME)
    if any(r.split != "train" for r in records):
        raise IntegrityError("training index contains non-training records; refusing to load")
    return records
