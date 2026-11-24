"""Guarded access to restricted resources derived from the official test split.

The official test partition must stay isolated until final evaluation. This
module is the only reader of:

* ``test_index``      ``index/restricted/test_index.csv``
* ``test_embeddings`` ``features/<cache_id>/restricted/test/`` (PHASE 3)
* ``protocol_b_mask`` the Protocol B exclusion mask (PHASE 3; readable from PHASE 7)

Every access requires a purpose approved *for that resource* and is appended to
the access ledger (``artifacts/ledger/test_access.jsonl``). New purposes are
added only when the corresponding phase is approved. Model development
(training, tuning, scaling, PCA, feature selection) is never an approved purpose.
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

#: resource -> {purpose: justification}
RESOURCE_PURPOSES: dict[str, dict[str, str]] = {
    "test_index": {
        "cross_split_integrity": "PHASE 2 predefined, count-only train/test overlap check",
        "feature_extraction": "PHASE 3 deterministic frozen-ViT feature extraction (approved)",
        "protocol_b_exclusion_mask": "PHASE 3 predefined exact-overlap exclusion mask (approved)",
        "final_evaluation": "PHASE 7 frozen final evaluation: test labels and ids (approved)",
    },
    "test_embeddings": {
        "feature_extraction": "PHASE 3 test cache integrity validation (approved)",
        "final_evaluation": "PHASE 7 frozen final evaluation: inference only (approved)",
    },
    "protocol_b_mask": {
        "final_evaluation": "PHASE 7 frozen Protocol B sensitivity re-scoring (approved)",
    },
}

#: Backwards-compatible view of the test-index purposes.
ALLOWED_PURPOSES = RESOURCE_PURPOSES["test_index"]


def authorize(
    resource: str, purpose: str, *, ledger: Path, project_root: Path, detail: dict
) -> None:
    """Check ``purpose`` for ``resource`` and append a ledger entry (raises if not approved)."""
    allowed = RESOURCE_PURPOSES.get(resource)
    if allowed is None:
        raise TestDataAccessError(f"unknown restricted resource {resource!r}")
    if purpose not in allowed:
        raise TestDataAccessError(
            f"access to restricted resource {resource!r} for purpose {purpose!r} is not approved; "
            f"approved purposes: {sorted(allowed)}"
        )
    git = git_info(project_root)
    entry = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "resource": resource,
        "purpose": purpose,
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "pid": os.getpid(),
        **detail,
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_test_index(
    index_dir: Path, dataset_id: str, *, purpose: str, ledger: Path, project_root: Path
) -> list[IndexRecord]:
    """Return official test records for an approved purpose, recording the access.

    Raises:
        TestDataAccessError: if ``purpose`` is not approved for the test index.
        IntegrityError: if the index artifact fails verification.
    """
    if purpose not in RESOURCE_PURPOSES["test_index"]:
        raise TestDataAccessError(
            f"access to the official test index for purpose {purpose!r} is not approved; "
            f"approved purposes: {sorted(RESOURCE_PURPOSES['test_index'])}"
        )
    verify_artifact(index_dir, kind="index", dataset_id=dataset_id)
    path = index_dir / TEST_INDEX_RELPATH
    authorize(
        "test_index",
        purpose,
        ledger=ledger,
        project_root=project_root,
        detail={"dataset_id": dataset_id, "file_sha256": sha256_file(path)},
    )
    records = read_index_csv(path)
    if any(r.split != "test" for r in records):
        raise IntegrityError("test index contains non-test records")
    return records


def read_ledger(ledger: Path) -> list[dict]:
    if not ledger.exists():
        return []
    return [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
