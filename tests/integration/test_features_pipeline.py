"""End-to-end PHASE 3 CLI on synthetic data with a tiny local ViT (no download, CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cifake_fixture import make_archive, make_project
from vitgp.cli import EXIT_OK, EXIT_REVIEW_REQUIRED, EXIT_VITGP, main
from vitgp.data.acquire import CREDENTIAL_ENV_VARS
from vitgp.data.restricted import read_ledger
from vitgp.utils.hashing import file_digest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path: Path):
    for name in CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    import vitgp.features.commands as commands

    monkeypatch.setattr(commands, "EMBED_DIM", 32)  # tiny model hidden size


def install_tiny_checkpoint(root: Path) -> Path:
    """Write a tiny 224x224 ViT where the pinned checkpoint would live, with a manifest."""
    from transformers import ViTConfig, ViTImageProcessorPil, ViTModel

    target = root / "data/models/huggingface/google--vit-base-patch16-224" / REVISION
    torch.manual_seed(0)
    config = ViTConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        image_size=224,
        patch_size=16,
    )
    ViTModel(config, add_pooling_layer=False).save_pretrained(target)
    ViTImageProcessorPil(size={"height": 224, "width": 224}, resample=2).save_pretrained(target)
    files = {}
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        digest = file_digest(target / name)
        files[name] = {"sha256": digest.sha256, "size_bytes": digest.size_bytes}
    (target / "checkpoint_manifest.json").write_text(
        json.dumps(
            {"repo_id": "google/vit-base-patch16-224", "revision": REVISION, "files": files}
        ),
        encoding="utf-8",
    )
    return target


def run(root: Path, *args: str) -> int:
    return main(["--project-root", str(root), *args])


def test_phase3_pipeline(tmp_path: Path, capsys) -> None:
    root = make_project(
        tmp_path, features__device="cpu", features__batch_size=4, features__shard_size=8
    )
    archive = make_archive(tmp_path, cross_split_overlap=True)
    assert run(root, "data", "acquire", "--archive", str(archive)) == EXIT_OK
    for step in ("validate", "index", "audit"):
        assert run(root, "data", step) == EXIT_OK
    assert run(root, "data", "integrity") == EXIT_REVIEW_REQUIRED
    assert run(root, "data", "folds") == EXIT_OK

    # Protocol C and Protocol B
    assert run(root, "data", "group-folds") == EXIT_OK
    assert run(root, "data", "protocol-b-mask") == EXIT_OK
    out = capsys.readouterr().out
    assert "1 of 10 test images excluded" in out
    assert run(root, "data", "group-folds") == EXIT_OK  # verified, not regenerated
    assert run(root, "data", "protocol-b-mask") == EXIT_OK
    assert run(root, "data", "verify") == EXIT_OK

    # Feature extraction (tiny model standing in for the pinned checkpoint)
    install_tiny_checkpoint(root)
    assert run(root, "features", "extract", "--split", "train") == EXIT_OK
    assert run(root, "features", "extract", "--split", "test") == EXIT_OK
    capsys.readouterr()
    assert run(root, "features", "extract", "--split", "train") == EXIT_OK
    assert "already complete and verified" in capsys.readouterr().out
    assert run(root, "features", "verify") == EXIT_OK

    acq = json.loads((root / "data" / "cifake_acquisition.json").read_text(encoding="utf-8"))
    caches = list((root / "artifacts" / "features" / acq["dataset_id"]).iterdir())
    assert len(caches) == 1
    train = np.load(caches[0] / "train" / "embeddings.npy", mmap_mode="r")
    test = np.load(caches[0] / "restricted" / "test" / "embeddings.npy", mmap_mode="r")
    assert train.shape == (30, 32)
    assert test.shape == (10, 32)
    assert train.dtype == np.float32
    manifest = json.loads((caches[0] / "train" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameters"]["revision"] == REVISION
    assert manifest["parameters"]["representation"] == "cls_final_layernorm"
    assert manifest["summary"]["shards_computed"] == 4  # 30 images / shard 8
    del train, test  # release memory maps (Windows locks memory-mapped files)

    ledger = read_ledger(root / "artifacts" / "ledger" / "test_access.jsonl")
    purposes = [(e.get("resource", "test_index"), e["purpose"]) for e in ledger]
    assert ("test_index", "cross_split_integrity") in purposes
    assert ("test_index", "protocol_b_exclusion_mask") in purposes
    assert ("test_index", "feature_extraction") in purposes
    assert ("test_embeddings", "feature_extraction") in purposes
    assert all(
        p in {"cross_split_integrity", "protocol_b_exclusion_mask", "feature_extraction"}
        for _, p in purposes
    )

    # tampering with the embeddings is detected by verification
    path = caches[0] / "train" / "embeddings.npy"
    data = bytearray(path.read_bytes())
    data[-3] ^= 0xFF
    path.write_bytes(bytes(data))
    assert run(root, "features", "verify") == EXIT_VITGP


def test_missing_checkpoint_is_reported(tmp_path: Path, capsys) -> None:
    root = make_project(tmp_path, features__device="cpu")
    assert run(root, "data", "acquire", "--archive", str(make_archive(tmp_path))) == EXIT_OK
    for step in ("validate", "index"):
        assert run(root, "data", step) == EXIT_OK
    assert run(root, "features", "extract", "--split", "train") == EXIT_VITGP
    assert "vitgp features download" in capsys.readouterr().err
