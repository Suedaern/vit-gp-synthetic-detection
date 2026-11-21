"""Per-image processing: decoding checks, hashes, perceptual hash, statistics.

All functions take a single path string and are top-level (picklable), so they
can run in worker processes. Each reads one small file at a time (bounded
memory). Truncated files are detected because ``ImageFile.LOAD_TRUNCATED_IMAGES``
stays ``False`` and every image is fully decoded with ``load()``.

Perceptual hash (``phash``): 64-bit DCT hash following the widely used
``imagehash.phash`` definition: greyscale (Pillow "L", ITU-R 601-2 luma) ->
resize to 32x32 (Lanczos; a no-op for 32x32 CIFAKE images) -> 2-D DCT-II ->
top-left 8x8 low-frequency block -> bit = coefficient > median of the block.
Bits are packed row-major, the first coefficient in the most significant bit.
Near-uniform images give degenerate hashes; perceptual similarity is a
screening signal, never proof of duplication.

JPEG quality is *estimated* from the luminance quantisation table relative to
the IJG standard table (order-independent sum ratio); it is an approximation.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, JpegImagePlugin, UnidentifiedImageError
from scipy.fft import dctn

#: IJG (JPEG Annex K) standard luminance quantisation table, sum = 3688.
_IJG_LUMA_SUM = 3688

DECODE_ERRORS = (
    OSError,
    UnidentifiedImageError,
    ValueError,
    SyntaxError,
    Image.DecompressionBombError,
)


def _decode(data: bytes) -> Image.Image:
    if ImageFile.LOAD_TRUNCATED_IMAGES:  # pragma: no cover - defensive; never enabled here
        raise RuntimeError("LOAD_TRUNCATED_IMAGES must remain False for validation")
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def probe_image(path: str) -> dict[str, Any]:
    """Decode fully and report format, size, mode and file size (validation)."""
    data = Path(path).read_bytes()
    result: dict[str, Any] = {"file_size": len(data)}
    try:
        image = _decode(data)
    except DECODE_ERRORS as exc:
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        return result
    result.update(
        ok=True, format=image.format, width=image.width, height=image.height, mode=image.mode
    )
    return result


def _pixel_sha256(rgb: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(f"{rgb.shape}|{rgb.dtype}|".encode())
    digest.update(np.ascontiguousarray(rgb).tobytes())
    return digest.hexdigest()


def index_record(path: str) -> dict[str, Any]:
    """Decode and hash one image for the dataset index."""
    data = Path(path).read_bytes()
    image = _decode(data)  # validation already passed; a failure here is a hard error
    rgb = np.asarray(image.convert("RGB"))
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "pixel_sha256": _pixel_sha256(rgb),
        "width": image.width,
        "height": image.height,
        "format": image.format,
        "mode": image.mode,
        "file_size": len(data),
    }


def phash_from_image(image: Image.Image) -> int:
    grey = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(grey, dtype=np.float64)
    low = dctn(pixels, type=2)[:8, :8]
    bits = (low > np.median(low)).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def estimate_jpeg_quality(luma_table: list[int] | tuple[int, ...]) -> float:
    """Approximate IJG quality (1-100) from a luminance quantisation table."""
    scale = 100.0 * float(sum(luma_table)) / _IJG_LUMA_SUM
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return float(min(100.0, max(1.0, quality)))


def jpeg_info(image: Image.Image) -> dict[str, Any]:
    tables = getattr(image, "quantization", None) or {}
    canonical = repr(sorted((k, list(v)) for k, v in tables.items())).encode()
    luma = tables.get(0)
    return {
        "jpeg_quality_est": estimate_jpeg_quality(luma) if luma else None,
        "jpeg_subsampling": int(JpegImagePlugin.get_sampling(image)),
        "jpeg_progressive": bool(image.info.get("progressive") or image.info.get("progression")),
        "jpeg_qtables_sha": hashlib.sha256(canonical).hexdigest()[:16] if tables else None,
        "jpeg_n_qtables": len(tables),
    }


def audit_features(path: str) -> dict[str, Any]:
    """Features for the training-only audit (pHash, colour/intensity, compression)."""
    data = Path(path).read_bytes()
    image = _decode(data)
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    luma = np.asarray(image.convert("L"), dtype=np.float64)
    features: dict[str, Any] = {
        "phash": phash_from_image(image),
        "file_size": len(data),
        "format": image.format,
        "mode": image.mode,
        "width": image.width,
        "height": image.height,
        "mean_r": float(rgb[..., 0].mean()),
        "mean_g": float(rgb[..., 1].mean()),
        "mean_b": float(rgb[..., 2].mean()),
        "std_r": float(rgb[..., 0].std()),
        "std_g": float(rgb[..., 1].std()),
        "std_b": float(rgb[..., 2].std()),
        "luma_mean": float(luma.mean()),
        "luma_std": float(luma.std()),
        "bytes_per_pixel": len(data) / float(image.width * image.height),
    }
    if image.format == "JPEG":
        features.update(jpeg_info(image))
    else:
        features.update(
            jpeg_quality_est=None,
            jpeg_subsampling=None,
            jpeg_progressive=None,
            jpeg_qtables_sha=None,
            jpeg_n_qtables=0,
        )
    return features


def phash_of_file(path: str) -> int:
    """Perceptual hash only (used by the cross-split integrity check)."""
    return phash_from_image(_decode(Path(path).read_bytes()))
