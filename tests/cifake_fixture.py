"""Synthetic CIFAKE-like fixtures (tiny, deterministic; no real data).

Layout: ``[wrapper/]{train,test}/{REAL,FAKE}/<n>.jpg``. Planted, known defects:
    * an exact duplicate pair inside train/REAL (identical bytes),
    * a near-duplicate inside train/FAKE (one pixel changed, re-encoded),
    * optionally, one train image copied into test (cross-split overlap).
"""

from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

DEFAULT_COUNTS = {"train": {"REAL": 15, "FAKE": 15}, "test": {"REAL": 5, "FAKE": 5}}
REPO_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _image(rng: np.random.Generator, kind: str, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    h, w = size[1], size[0]
    if kind == "REAL":  # smooth gradients
        base = rng.integers(0, 256, 3)
        yy, xx = np.mgrid[0:h, 0:w]
        img = (
            base + (xx[..., None] * rng.integers(1, 6, 3)) + (yy[..., None] * rng.integers(1, 6, 3))
        ) % 256
    else:  # textures
        img = rng.integers(0, 256, (h, w, 3))
    return img.astype(np.uint8)


def jpeg_bytes(array: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def make_tree(
    base: Path,
    counts: dict | None = None,
    *,
    seed: int = 0,
    wrapper: str | None = "cifake",
    cross_split_overlap: bool = False,
    plant_duplicates: bool = True,
) -> Path:
    """Create the image tree; returns the dataset root."""
    counts = counts or DEFAULT_COUNTS
    rng = np.random.default_rng(seed)
    root = base / wrapper if wrapper else base
    quality = {"REAL": 95, "FAKE": 75}
    for split in ("train", "test"):
        for cls in ("REAL", "FAKE"):
            directory = root / split / cls
            directory.mkdir(parents=True, exist_ok=True)
            for i in range(counts[split][cls]):
                arr = _image(rng, cls)
                (directory / f"{i:04d}.jpg").write_bytes(jpeg_bytes(arr, quality[cls]))
    if plant_duplicates:
        real = root / "train" / "REAL"
        shutil.copyfile(real / "0000.jpg", real / "0001.jpg")  # exact duplicate
        fake = root / "train" / "FAKE"
        with Image.open(fake / "0000.jpg") as img:
            arr = np.asarray(img.convert("RGB")).copy()
        arr[0, 0] = (arr[0, 0].astype(int) + 7) % 256  # near duplicate
        (fake / "0001.jpg").write_bytes(jpeg_bytes(arr, 75))
    if cross_split_overlap:
        shutil.copyfile(root / "train" / "FAKE" / "0005.jpg", root / "test" / "FAKE" / "0000.jpg")
    return root


def make_zip(directory: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())
    return zip_path


def make_project(base: Path, counts: dict | None = None, **overrides) -> Path:
    """A project root whose configuration expects the fixture counts."""
    root = base / "project"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "fixture"\n', encoding="utf-8")
    config = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    config["dataset"]["expected_counts"] = counts or DEFAULT_COUNTS
    config["dataset"]["required_free_disk_gb"] = 0.01
    config["audit"]["preview_pairs"] = 4
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        config[section][key] = value
    (root / "configs" / "default.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return root


def make_archive(base: Path, name: str = "archive.zip", **tree_kwargs) -> Path:
    """Build a tree in ``base/src`` and zip it to ``base/name``."""
    src = base / f"src-{name}"
    make_tree(src, **tree_kwargs)
    return make_zip(src, base / name)


TINY_REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"


def install_tiny_checkpoint(root: Path) -> Path:
    """Write a tiny 224x224 ViT where the pinned checkpoint would live (no download)."""
    import json

    import torch
    from transformers import ViTConfig, ViTImageProcessorPil, ViTModel

    from vitgp.utils.hashing import file_digest

    target = root / "data/models/huggingface/google--vit-base-patch16-224" / TINY_REVISION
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
    manifest = {"repo_id": "google/vit-base-patch16-224", "revision": TINY_REVISION, "files": files}
    (target / "checkpoint_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target
