"""Real pinned checkpoint tests (excluded by default; run with ``pytest -m checkpoint``).

Require the pinned files from ``vitgp features download``. Never download anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from PIL import Image  # noqa: E402

from vitgp.features import model as fm  # noqa: E402
from vitgp.features.checkpoint import checkpoint_dir, verify_checkpoint  # noqa: E402

pytestmark = pytest.mark.checkpoint

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = checkpoint_dir(
    ROOT / "data/models/huggingface",
    "google/vit-base-patch16-224",
    "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
)
if not (MODEL_DIR / "checkpoint_manifest.json").is_file():
    pytest.skip("pinned checkpoint not downloaded", allow_module_level=True)


@pytest.fixture(scope="module")
def cpu_model():
    return fm.load_encoder(MODEL_DIR, torch.device("cpu"))


def images(n: int) -> list[Image.Image]:
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in range(n)]


def test_checkpoint_files_match_provenance() -> None:
    manifest = verify_checkpoint(MODEL_DIR)
    assert manifest["revision"] == "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
    expected = {"config.json", "preprocessor_config.json", "model.safetensors"}
    assert set(manifest["files"]) == expected
    assert manifest["config"]["hidden_size"] == 768
    assert manifest["config"]["patch_size"] == 16
    assert manifest["config"]["image_size"] == 224


def test_processor_is_checkpoint_specific() -> None:
    settings = fm.check_processor(fm.load_processor(MODEL_DIR))
    assert settings["size"] == {"height": 224, "width": 224}


def test_cls_after_layernorm_768(cpu_model) -> None:
    processor = fm.load_processor(MODEL_DIR)
    pixel_values = processor(images=images(2), return_tensors="pt")["pixel_values"]
    report = fm.verify_cls_representation(cpu_model, pixel_values)
    assert report["shape"] == [2, 768]
    assert report["equals_layernorm_hook_output"]
    assert report["max_abs_diff_vs_manual_layernorm"] == 0.0
    assert report["max_abs_diff_vs_pre_layernorm"] > 0.0
    assert not report["pooler_present"]


def test_frozen_and_deterministic_on_cpu(cpu_model) -> None:
    before = fm.parameter_checksum(cpu_model)
    embedder = fm.ViTEmbedder(cpu_model, fm.load_processor(MODEL_DIR), torch.device("cpu"))
    batch = images(3)
    np.testing.assert_array_equal(embedder(batch), embedder(batch))
    assert fm.parameter_checksum(cpu_model) == before
    assert not cpu_model.training


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_numerically_consistent_with_cpu(cpu_model) -> None:
    processor = fm.load_processor(MODEL_DIR)
    batch = images(4)
    cpu = fm.ViTEmbedder(cpu_model, processor, torch.device("cpu"))(batch)
    device = fm.resolve_device("cuda")
    gpu = fm.ViTEmbedder(fm.load_encoder(MODEL_DIR, device), processor, device)(batch)
    assert np.abs(cpu - gpu).max() < 1e-3
