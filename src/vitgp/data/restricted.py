"""Guarded access to the official test index.

The official test partition must stay isolated until final evaluation. This is
the only module that reads ``index/restricted/test_index.csv``. Every access
requires a purpose from :data:`ALLOWED_PURPOSES` and is appended to the
test-access ledger (``artifacts/ledger/test_access.jsonl``). New purposes
(e.g. feature extraction in PHASE 3, final evaluation in PHASE 7) are added
only when the corresponding phase is approved.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from vitgp.data.index import TEST_INDEX_RELPATH, IndexRecord, read_index_csv
from vitgp.data.manifest import verify_artifact
from vitgp.errors import IntegrityError, TestDataAccessError
from vitgp.utils.git import git_info
from vitgp.utils.hashing import sha256_file

#: purpose -> justification. Model development is deliberately absent.
ALLOWED_PURPOSES: dict[str, str] = {
    "cross_split_integrity": "PHASE 2 predefined, count-only train/test overlap check",
}


def _append_ledger(ledger: Path, entry: dict) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True) + "\n"
    with ledger.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def load_test_index(
    index_dir: Path, dataset_id: str, *, purpose: str, ledger: Path, project_root: Path
) -> list[IndexRecord]:
    """Return official test records for an approved purpose, recording the access.

    Raises:
        TestDataAccessError: if ``purpose`` is not approved.
        IntegrityError: if the index artifact fails verification.
    """
    if purpose not in ALLOWED_PURPOSES:
        raise TestDataAccessError(
            f"access to the official test index for purpose {purpose!r} is not approved; "
            f"approved purposes: {sorted(ALLOWED_PURPOSES)}"
        )
    verify_artifact(index_dir, kind="index", dataset_id=dataset_id)
    path = index_dir / TEST_INDEX_RELPATH
    git = git_info(project_root)
    _append_ledger(
        ledger,
        {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "purpose": purpose,
            "dataset_id": dataset_id,
            "file_sha256": sha256_file(path),
            "git_commit": git.commit,
            "git_dirty": git.dirty,
            "pid": os.getpid(),
        },
    )
    records = read_index_csv(path)
    if any(r.split != "test" for r in records):
        raise IntegrityError("test index contains non-test records")
    return records


def read_ledger(ledger: Path) -> list[dict]:
    if not ledger.exists():
        return []
    return [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
