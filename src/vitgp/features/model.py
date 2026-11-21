"""Frozen ViT encoder, checkpoint-specific preprocessing and the CLS representation.

Representation (verified in PHASE 3 with Transformers 5.24): ``ViTModel`` applies
its final LayerNorm to the sequence output, so ``last_hidden_state[:, 0, :]`` is the
CLS token *after* the final LayerNorm. The pooler is disabled
(``add_pooling_layer=False``) and the classification head is never loaded into
the model. Attention uses the reference ``eager`` implementation, FP32, eval mode,
``torch.inference_mode`` and frozen parameters.

Preprocessing uses the checkpoint's ``preprocessor_config.json`` through
``ViTImageProcessorPil`` (PIL backend; equals bilinear resize to 224, rescale 1/255,
normalise with mean = std = 0.5, verified exactly against a manual implementation).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vitgp.errors import ResourceError, VitgpError

#: Expected checkpoint preprocessing for google/vit-base-patch16-224.
EXPECTED_PROCESSOR = {
    "do_resize": True,
    "size": {"height": 224, "width": 224},
    "resample": 2,  # PIL.Image.BILINEAR
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}
ATTN_IMPLEMENTATION = "eager"


class ExtractionError(VitgpError):
    """An image could not be embedded or produced an invalid embedding."""


def describe_processor(processor: Any) -> dict[str, Any]:
    size = processor.size
    return {
        "class": type(processor).__name__,
        "do_resize": bool(processor.do_resize),
        "size": {"height": int(size["height"]), "width": int(size["width"])},
        "resample": int(processor.resample),
        "do_rescale": bool(processor.do_rescale),
        "rescale_factor": float(processor.rescale_factor),
        "do_normalize": bool(processor.do_normalize),
        "image_mean": [float(v) for v in processor.image_mean],
        "image_std": [float(v) for v in processor.image_std],
    }


def check_processor(
    processor: Any, expected: dict[str, Any] = EXPECTED_PROCESSOR
) -> dict[str, Any]:
    """Raise if the processor deviates from the expected checkpoint preprocessing."""
    actual = describe_processor(processor)
    for key, value in expected.items():
        got = actual[key]
        same = abs(got - value) < 1e-12 if isinstance(value, float) else got == value
        if not same:
            raise ExtractionError(f"processor {key}={got!r} differs from expected {value!r}")
    return actual


def load_processor(model_dir: Path) -> Any:
    from transformers import ViTImageProcessorPil

    return ViTImageProcessorPil.from_pretrained(str(model_dir), local_files_only=True)


def resolve_device(device: str) -> Any:
    """Return a torch device; never falls back silently from CUDA to CPU."""
    import torch

    if device == "cuda":
        if not torch.cuda.is_available():
            raise ResourceError(
                "configured device is 'cuda' but CUDA is not available; refusing to fall back to "
                "CPU (change features.device explicitly after approval)"
            )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    return torch.device(device)


def load_encoder(model_dir: Path, device: Any) -> Any:
    """Load the frozen ViT encoder (no pooler, no head) from local pinned files."""
    import torch
    from transformers import ViTModel

    model = ViTModel.from_pretrained(
        str(model_dir),
        add_pooling_layer=False,
        attn_implementation=ATTN_IMPLEMENTATION,
        dtype=torch.float32,
        local_files_only=True,
    )
    return freeze(model).to(device)


def freeze(model: Any) -> Any:
    model.eval()
    model.requires_grad_(False)
    return model


def parameter_checksum(model: Any) -> str:
    """SHA-256 over all parameters (detects any weight change during extraction)."""
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def cls_embeddings(model: Any, pixel_values: Any) -> Any:
    """CLS token after the final LayerNorm: ``last_hidden_state[:, 0, :]``."""
    import torch

    with torch.inference_mode():
        return model(pixel_values=pixel_values).last_hidden_state[:, 0, :]


def verify_cls_representation(model: Any, pixel_values: Any) -> dict[str, Any]:
    """Controlled check that the extracted vector is LayerNorm(pre-LN sequence)[CLS]."""
    import torch

    captured: dict[str, Any] = {}
    handle = model.layernorm.register_forward_hook(
        lambda module, inputs, output: captured.update(pre=inputs[0], post=output)
    )
    try:
        with torch.inference_mode():
            outputs = model(pixel_values=pixel_values)
            rep = outputs.last_hidden_state[:, 0, :]
            manual = model.layernorm(captured["pre"])[:, 0, :]
    finally:
        handle.remove()
    return {
        "shape": list(rep.shape),
        "dtype": str(rep.dtype),
        "equals_layernorm_hook_output": bool(torch.equal(rep, captured["post"][:, 0, :])),
        "max_abs_diff_vs_manual_layernorm": float((rep - manual).abs().max()),
        "max_abs_diff_vs_pre_layernorm": float((rep - captured["pre"][:, 0, :]).abs().max()),
        "pooler_present": getattr(model, "pooler", None) is not None,
        "pooler_output_is_none": outputs.pooler_output is None,
        "hidden_size": int(model.config.hidden_size),
    }


class ViTEmbedder:
    """Callable mapping a list of PIL images to an ``(n, hidden_size)`` float32 array."""

    def __init__(self, model: Any, processor: Any, device: Any) -> None:
        self.model = model
        self.processor = processor
        self.device = device
        self.dim = int(model.config.hidden_size)

    def __call__(self, images: Sequence[Any]) -> np.ndarray:
        import torch

        inputs = self.processor(images=list(images), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=torch.float32)
        embeddings = cls_embeddings(self.model, pixel_values)
        array = embeddings.detach().to("cpu").numpy().astype(np.float32, copy=False)
        if array.shape != (len(images), self.dim):
            raise ExtractionError(f"unexpected embedding shape {array.shape}")
        return array
