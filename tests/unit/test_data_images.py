"""Per-image hashing, perceptual hash, JPEG quality estimation, near-duplicate search."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.fft import dct

from cifake_fixture import jpeg_bytes
from vitgp.data import images
from vitgp.data.neardup import components, hamming, min_distance_to_reference, near_pairs


def write(tmp_path: Path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def smooth(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:32, 0:32]
    base = rng.integers(0, 256, 3)
    return (
        (base + xx[..., None] * rng.integers(1, 7, 3) + yy[..., None] * rng.integers(1, 7, 3)) % 256
    ).astype(np.uint8)


def reference_phash(array: np.ndarray) -> int:
    """Independent re-implementation of the imagehash-style pHash definition."""
    grey = np.asarray(
        Image.fromarray(array).convert("L").resize((32, 32), Image.Resampling.LANCZOS), float
    )
    coeffs = dct(dct(grey, axis=0), axis=1)[:8, :8]
    bits = (coeffs > np.median(coeffs)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def test_probe_ok_and_truncated(tmp_path: Path) -> None:
    good = write(tmp_path, "a.jpg", jpeg_bytes(smooth(0), 90))
    probe = images.probe_image(good)
    assert probe["ok"] is True
    assert (probe["format"], probe["width"], probe["height"], probe["mode"]) == (
        "JPEG",
        32,
        32,
        "RGB",
    )
    bad = write(tmp_path, "b.jpg", jpeg_bytes(smooth(0), 90)[:150])
    result = images.probe_image(bad)
    assert result["ok"] is False
    assert "Error" in result["error"] or "error" in result["error"].lower()


def test_index_record_hashes(tmp_path: Path) -> None:
    arr = smooth(1)
    png_a = io.BytesIO()
    Image.fromarray(arr).save(png_a, "PNG")
    png_b = io.BytesIO()
    Image.fromarray(arr).save(png_b, "PNG", compress_level=1)
    a = images.index_record(write(tmp_path, "a.png", png_a.getvalue()))
    b = images.index_record(write(tmp_path, "b.png", png_b.getvalue()))
    assert a["sha256"] != b["sha256"]  # different bytes
    assert a["pixel_sha256"] == b["pixel_sha256"]  # identical pixels
    assert a["file_size"] == len(png_a.getvalue())


def test_phash_matches_reference_definition() -> None:
    for seed in range(5):
        arr = smooth(seed)
        assert images.phash_from_image(Image.fromarray(arr)) == reference_phash(arr)


def test_phash_similarity_properties() -> None:
    a = smooth(3)
    b = a.copy()
    b[0, 0] = (b[0, 0].astype(int) + 9) % 256
    ha = images.phash_from_image(Image.fromarray(a))
    hb = images.phash_from_image(Image.fromarray(b))
    hc = images.phash_from_image(Image.fromarray(smooth(99)))
    assert int(hamming(ha, ha)) == 0
    assert int(hamming(ha, hb)) <= 4
    assert int(hamming(ha, hc)) > 4


@pytest.mark.parametrize("quality", [50, 75, 90, 95])
def test_jpeg_quality_estimate(tmp_path: Path, quality: int) -> None:
    features = images.audit_features(write(tmp_path, "q.jpg", jpeg_bytes(smooth(4), quality)))
    assert abs(features["jpeg_quality_est"] - quality) <= 2
    assert features["jpeg_subsampling"] in (0, 1, 2)
    assert features["jpeg_n_qtables"] >= 1


def test_audit_features_png(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    Image.fromarray(np.full((32, 32, 3), 100, np.uint8)).save(buffer, "PNG")
    f = images.audit_features(write(tmp_path, "p.png", buffer.getvalue()))
    assert f["format"] == "PNG"
    assert f["jpeg_quality_est"] is None
    assert f["mean_r"] == pytest.approx(100.0)
    assert f["luma_std"] == pytest.approx(0.0)


def test_quality_estimate_bounds() -> None:
    assert images.estimate_jpeg_quality([1] * 64) > 99.0  # finest possible table
    assert images.estimate_jpeg_quality([255] * 64) >= 1.0  # clamped at the lower bound
    assert images.estimate_jpeg_quality([255] * 64) == pytest.approx(5000 * 3688 / (100 * 255 * 64))


# ----------------------------------------------------------------- neardup
def brute_pairs(hashes: np.ndarray, t: int) -> set[tuple[int, int, int]]:
    out = set()
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = int(hamming(hashes[i], hashes[j]))
            if d <= t:
                out.add((i, j, d))
    return out


@pytest.mark.parametrize("threshold", [0, 1, 3, 4, 6])
def test_near_pairs_exact_vs_brute_force(threshold: int) -> None:
    rng = np.random.default_rng(threshold)
    base = rng.integers(0, 2**63, 60, dtype=np.uint64)
    planted = []
    for k in range(20):  # plant near variants with 0..7 flipped bits
        h = int(base[k])
        for bit in rng.choice(64, size=k % 8, replace=False):
            h ^= 1 << int(bit)
        planted.append(h)
    hashes = np.concatenate([base, np.asarray(planted, dtype=np.uint64), base[:3]])  # + exact dups
    found = {tuple(map(int, row)) for row in near_pairs(hashes, threshold)}
    assert found == brute_pairs(hashes, threshold)


def test_near_pairs_empty_and_invalid() -> None:
    assert near_pairs(np.asarray([1, 2**40], dtype=np.uint64), 0).shape == (0, 3)
    with pytest.raises(ValueError, match="threshold"):
        near_pairs(np.asarray([1], dtype=np.uint64), 64)


def test_min_distance_to_reference_vs_brute() -> None:
    rng = np.random.default_rng(7)
    ref = rng.integers(0, 2**63, 200, dtype=np.uint64)
    query = np.concatenate(
        [rng.integers(0, 2**63, 50, dtype=np.uint64), ref[:5] ^ np.uint64(0b101)]
    )
    got = min_distance_to_reference(query, ref, 4)
    for qi, q in enumerate(query):
        d = int(hamming(q, ref).min())
        assert got[qi] == (d if d <= 4 else 5)


def test_components() -> None:
    pairs = np.asarray([[0, 1, 0], [1, 2, 3], [5, 6, 1]])
    assert components(8, pairs) == [[0, 1, 2], [5, 6]]
    assert components(3, np.empty((0, 3), dtype=np.int64)) == []
