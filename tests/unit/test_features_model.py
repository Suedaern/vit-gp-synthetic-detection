"""Frozen encoder, preprocessing and CLS representation with a tiny local ViT (no download)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from PIL import Image  # noqa: E402

from vitgp.errors import ResourceError  # noqa: E402
from vitgp.features import model as fm  # noqa: E402

TINY_PROCESSOR = {**fm.EXPECTED_PROCESSOR, "size": {"height": 32, "width": 32}}


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> Path:
    """A tiny ViT + PIL processor saved like a real checkpoint directory."""
    from transformers import ViTConfig, ViTImageProcessorPil, ViTModel

    directory = tmp_path_factory.mktemp("tiny_vit")
    torch.manual_seed(0)
    config = ViTConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        image_size=32,
        patch_size=16,
    )
    ViTModel(config, add_pooling_layer=False).save_pretrained(directory)
    ViTImageProcessorPil(size={"height": 32, "width": 32}, resample=2).save_pretrained(directory)
    return directory


def images(n: int, seed: int = 0) -> list[Image.Image]:
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in range(n)]


def test_processor_matches_checkpoint_settings(tiny_checkpoint: Path) -> None:
    processor = fm.load_processor(tiny_checkpoint)
    assert type(processor).__name__ == "ViTImageProcessorPil"
    settings = fm.check_processor(processor, TINY_PROCESSOR)
    assert settings["image_mean"] == [0.5, 0.5, 0.5]
    with pytest.raises(fm.ExtractionError, match="size"):
        fm.check_processor(processor)  # real checkpoint expects 224x224


def test_processor_equals_manual_preprocessing(tiny_checkpoint: Path) -> None:
    processor = fm.load_processor(tiny_checkpoint)
    img = images(1)[0]
    pixel_values = processor(images=[img], return_tensors="pt")["pixel_values"]
    manual = np.asarray(img.resize((32, 32), Image.Resampling.BILINEAR), np.float32) / 255.0
    manual = (manual - 0.5) / 0.5
    np.testing.assert_allclose(pixel_values[0].numpy(), manual.transpose(2, 0, 1), atol=1e-6)


def test_encoder_is_frozen_without_pooler(tiny_checkpoint: Path) -> None:
    model = fm.load_encoder(tiny_checkpoint, torch.device("cpu"))
    assert model.pooler is None
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert model.config._attn_implementation == "eager"


def test_cls_representation_is_post_layernorm(tiny_checkpoint: Path) -> None:
    model = fm.load_encoder(tiny_checkpoint, torch.device("cpu"))
    processor = fm.load_processor(tiny_checkpoint)
    pixel_values = processor(images=images(3), return_tensors="pt")["pixel_values"]
    report = fm.verify_cls_representation(model, pixel_values)
    assert report["shape"] == [3, 32]
    assert report["dtype"] == "torch.float32"
    assert report["equals_layernorm_hook_output"] is True
    assert report["max_abs_diff_vs_manual_layernorm"] == 0.0
    assert report["max_abs_diff_vs_pre_layernorm"] > 0.0
    assert report["pooler_present"] is False
    assert report["pooler_output_is_none"] is True


def test_embedder_shape_dtype_determinism(tiny_checkpoint: Path) -> None:
    model = fm.load_encoder(tiny_checkpoint, torch.device("cpu"))
    embedder = fm.ViTEmbedder(model, fm.load_processor(tiny_checkpoint), torch.device("cpu"))
    batch = images(5)
    first = embedder(batch)
    assert first.shape == (5, 32)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, embedder(batch))  # repeat, same device, same batch
    singles = np.concatenate([embedder([img]) for img in batch])
    np.testing.assert_allclose(
        first, singles, atol=1e-5
    )  # numerical consistency across batch sizes


def test_parameters_unchanged_by_inference(tiny_checkpoint: Path) -> None:
    model = fm.load_encoder(tiny_checkpoint, torch.device("cpu"))
    before = fm.parameter_checksum(model)
    fm.ViTEmbedder(model, fm.load_processor(tiny_checkpoint), torch.device("cpu"))(images(2))
    assert fm.parameter_checksum(model) == before


def test_no_silent_cpu_fallback(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ResourceError, match="refusing to fall back"):
        fm.resolve_device("cuda")
    assert fm.resolve_device("cpu").type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_matches_cpu_numerically(tiny_checkpoint: Path) -> None:
    processor = fm.load_processor(tiny_checkpoint)
    batch = images(4)
    cpu = fm.ViTEmbedder(
        fm.load_encoder(tiny_checkpoint, torch.device("cpu")), processor, torch.device("cpu")
    )(batch)
    gpu_device = fm.resolve_device("cuda")
    gpu = fm.ViTEmbedder(fm.load_encoder(tiny_checkpoint, gpu_device), processor, gpu_device)(batch)
    np.testing.assert_allclose(cpu, gpu, atol=1e-4)
