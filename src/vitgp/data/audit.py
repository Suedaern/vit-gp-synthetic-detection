"""Training-only exploratory dataset audit (descriptive; never modifies data).

Inputs: the verified *training* index only. The official test split is never
read here.

Outputs (written into the audit artifact directory):
    audit_report.json            aggregate findings (machine-readable)
    audit_summary.md             human-readable summary generated from the report
    train_audit_features.csv     per-image features (pHash, colour, compression)
    train_duplicate_groups.json  exact-duplicate groups and near-duplicate candidates
    figures/feature_histograms.png
    figures/near_duplicate_candidates.png

Definitions:
    * Exact duplicates: identical file SHA-256, and (separately) identical
      decoded-pixel SHA-256.
    * Candidate near-duplicates: 64-bit DCT pHash Hamming distance <= T, with T
      pre-registered in configuration (``audit.phash_hamming_threshold``) before
      the audit was run. Candidates are *screening results*, not confirmed
      duplicates. Identical pHashes are collapsed before the pairwise search so
      memory stays bounded; pair counts are computed exactly from group sizes.
    * Class differences are descriptive: standardised mean difference (Cohen's d,
      pooled SD), two-sample Kolmogorov-Smirnov statistic, and univariate ROC-AUC
      of the raw feature for FAKE vs REAL (0.5 = no separation; values far from
      0.5 flag potential shortcut features). No p-values are reported.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from vitgp.data.images import audit_features
from vitgp.data.index import IndexRecord
from vitgp.data.neardup import components, near_pairs
from vitgp.utils.fileio import atomic_write_json, atomic_write_text, ensure_dir
from vitgp.utils.parallel import bounded_map

AUDIT_SCHEMA_VERSION = 1
NUMERIC_FEATURES = (
    "file_size", "bytes_per_pixel", "mean_r", "mean_g", "mean_b",
    "std_r", "std_g", "std_b", "luma_mean", "luma_std", "jpeg_quality_est",
)  # fmt: skip
FEATURE_COLUMNS = (
    "image_id", "label", "phash", "format", "mode", "width", "height", *NUMERIC_FEATURES,
    "jpeg_subsampling", "jpeg_progressive", "jpeg_qtables_sha", "jpeg_n_qtables",
)  # fmt: skip
CLASS_COLORS = {"REAL": "#2a78d6", "FAKE": "#eb6834"}  # reference palette slots 1-2
_MAX_STORED_PAIRS = 200_000


# ------------------------------------------------------------------ statistics
def summarise(values: np.ndarray) -> dict[str, float | int | None]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"n": 0}
    names = ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max")
    q = np.quantile(values, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "std": std,
        **{name: float(v) for name, v in zip(names, q, strict=True)},
    }


def class_difference(real: np.ndarray, fake: np.ndarray) -> dict[str, float | None]:
    real, fake = real[np.isfinite(real)], fake[np.isfinite(fake)]
    if len(real) < 2 or len(fake) < 2:
        return {"cohens_d": None, "ks_statistic": None, "auc_fake_vs_real": None}
    pooled = np.sqrt(
        ((len(real) - 1) * real.var(ddof=1) + (len(fake) - 1) * fake.var(ddof=1))
        / (len(real) + len(fake) - 2)
    )
    d = float((fake.mean() - real.mean()) / pooled) if pooled > 0 else 0.0
    ks = float(ks_2samp(real, fake).statistic)
    y = np.concatenate([np.zeros(len(real)), np.ones(len(fake))])
    x = np.concatenate([real, fake])
    auc = float(roc_auc_score(y, x)) if np.ptp(x) > 0 else 0.5
    return {"cohens_d": d, "ks_statistic": ks, "auc_fake_vs_real": auc}


def _groups_by(values: list[str]) -> list[list[int]]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, v in enumerate(values):
        buckets[v].append(i)
    return sorted((g for g in buckets.values() if len(g) > 1), key=lambda g: g[0])


def _exact_summary(groups: list[list[int]], labels: np.ndarray) -> dict[str, int]:
    cross = [g for g in groups if len(set(labels[g].tolist())) > 1]
    return {
        "n_groups": len(groups),
        "n_images_in_groups": int(sum(len(g) for g in groups)),
        "n_redundant_copies": int(sum(len(g) - 1 for g in groups)),
        "n_pairs": int(sum(len(g) * (len(g) - 1) // 2 for g in groups)),
        "max_group_size": int(max((len(g) for g in groups), default=0)),
        "n_cross_class_groups": len(cross),
        "n_images_in_cross_class_groups": int(sum(len(g) for g in cross)),
    }


# --------------------------------------------------------------- near-duplicates
def near_duplicate_analysis(
    phashes: np.ndarray, labels: np.ndarray, threshold: int
) -> dict[str, Any]:
    """Exact candidate-pair statistics with identical hashes collapsed first."""
    unique, inverse, counts = np.unique(phashes, return_inverse=True, return_counts=True)
    fake_per_hash = np.bincount(inverse, weights=labels, minlength=len(unique)).astype(np.int64)
    real_per_hash = counts - fake_per_hash
    hash_pairs = near_pairs(unique, threshold)  # pairs of DISTINCT hash values
    # image-level pair counts
    same = counts * (counts - 1) // 2
    pairs_d0 = int(same.sum())
    cross_d0 = int((real_per_hash * fake_per_hash).sum())
    if len(hash_pairs):
        u, v, d = hash_pairs[:, 0], hash_pairs[:, 1], hash_pairs[:, 2]
        between = counts[u] * counts[v]
        cross_between = real_per_hash[u] * fake_per_hash[v] + fake_per_hash[u] * real_per_hash[v]
        by_distance = {int(k): int(between[d == k].sum()) for k in range(1, threshold + 1)}
        pairs_between = int(between.sum())
        cross_pairs = int(cross_between.sum())
    else:
        by_distance = dict.fromkeys(range(1, threshold + 1), 0)
        pairs_between = cross_pairs = 0
    # image-level components: chain identical-hash members, link distinct-hash pairs
    members_of: dict[int, list[int]] = defaultdict(list)
    for image, h in enumerate(inverse):
        members_of[int(h)].append(image)
    edges = [(m[0], other) for m in members_of.values() for other in m[1:]]
    edges += [(members_of[int(a)][0], members_of[int(b)][0]) for a, b, _ in hash_pairs]
    groups = components(len(phashes), np.asarray(edges, dtype=np.int64).reshape(-1, 2))
    sizes = [len(g) for g in groups]
    cross_groups = [g for g in groups if len(set(labels[g].tolist())) > 1]
    return {
        "threshold": threshold,
        "n_distinct_phash": len(unique),
        "n_candidate_pairs": pairs_d0 + pairs_between,
        "n_pairs_by_distance": {0: pairs_d0, **by_distance},
        "n_cross_class_pairs": cross_d0 + cross_pairs,
        "n_components": len(groups),
        "n_images_in_components": int(sum(sizes)),
        "max_component_size": int(max(sizes, default=0)),
        "component_size_histogram": {str(k): v for k, v in sorted(Counter(sizes).items())},
        "n_cross_class_components": len(cross_groups),
        "_groups": groups,
        "_hash_pairs": hash_pairs,
        "_members_of": members_of,
    }


# ------------------------------------------------------------------- figures
def _feature_figure(path: Path, features: dict[str, np.ndarray], labels: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [
        ("file_size", "File size (bytes)"),
        ("jpeg_quality_est", "Estimated JPEG quality"),
        ("luma_mean", "Mean luminance"),
        ("luma_std", "Luminance std. dev."),
        ("mean_r", "Mean red"),
        ("mean_b", "Mean blue"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), facecolor="#fcfcfb")
    for ax, (name, title) in zip(axes.flat, shown, strict=True):
        values = features[name]
        finite = values[np.isfinite(values)]
        ax.set_facecolor("#fcfcfb")
        ax.set_title(title, fontsize=10, color="#1a1a19", loc="left")
        if len(finite) == 0:
            ax.text(
                0.5,
                0.5,
                "not available",
                ha="center",
                va="center",
                color="#6b6a63",
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        bins = np.histogram_bin_edges(finite, bins=50)
        for label, name_cls in ((0, "REAL"), (1, "FAKE")):
            subset = values[(labels == label) & np.isfinite(values)]
            if len(subset):
                ax.hist(
                    subset,
                    bins=bins,
                    density=True,
                    histtype="step",
                    linewidth=2,
                    color=CLASS_COLORS[name_cls],
                    label=f"{name_cls} (n={len(subset):,})",
                )
        ax.grid(True, color="#e6e5df", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors="#55544f", labelsize=8)
        ax.set_ylabel("density", fontsize=8, color="#55544f")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(
        "Training split: per-class feature distributions (descriptive)",
        x=0.01,
        ha="left",
        fontsize=12,
        color="#1a1a19",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def _preview_figure(
    path: Path, root: Path, records: list[IndexRecord], pairs: list[tuple[int, int, int]]
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    if not pairs:
        fig, ax = plt.subplots(figsize=(6, 1.5), facecolor="#fcfcfb")
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No candidate near-duplicate pairs at the pre-registered threshold.",
            ha="center",
            va="center",
            color="#1a1a19",
        )
        fig.savefig(path, dpi=120, metadata={"Software": None})
        plt.close(fig)
        return
    cols = 4
    rows = -(-len(pairs) // cols)
    fig, axes = plt.subplots(
        rows, cols * 2, figsize=(cols * 3.2, rows * 1.9), facecolor="#fcfcfb", squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for k, (i, j, d) in enumerate(pairs):
        r, c = divmod(k, cols)
        for offset, idx in enumerate((i, j)):
            ax = axes[r][c * 2 + offset]
            with Image.open(root / records[idx].relpath) as img:
                ax.imshow(np.asarray(img.convert("RGB")), interpolation="nearest")
            ax.set_title(f"{records[idx].class_name}", fontsize=7, color="#1a1a19")
        axes[r][c * 2].text(
            1.05,
            -0.12,
            f"d={d}",
            transform=axes[r][c * 2].transAxes,
            ha="center",
            fontsize=7,
            color="#55544f",
        )
    fig.suptitle(
        "Training split: candidate near-duplicate pairs "
        "(pHash screening; not confirmed duplicates)",
        x=0.01,
        ha="left",
        fontsize=10,
        color="#1a1a19",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def _select_preview_pairs(analysis: dict[str, Any], n: int) -> list[tuple[int, int, int]]:
    """Deterministic, distance-stratified sample of candidate pairs."""
    if n == 0:
        return []
    by_d: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for members in sorted(analysis["_members_of"].values(), key=lambda m: m[0]):
        if len(members) > 1:
            by_d[0].append((members[0], members[1], 0))
    for a, b, d in analysis["_hash_pairs"]:
        ma, mb = analysis["_members_of"][int(a)][0], analysis["_members_of"][int(b)][0]
        by_d[int(d)].append((min(ma, mb), max(ma, mb), int(d)))
    selected: list[tuple[int, int, int]] = []
    distances = sorted(by_d)
    while len(selected) < n and any(by_d[d] for d in distances):
        for d in distances:
            if by_d[d] and len(selected) < n:
                selected.append(by_d[d].pop(0))
    return selected


# ------------------------------------------------------------------- main entry
def run_audit(
    root: Path,
    records: list[IndexRecord],
    *,
    threshold: int,
    preview_pairs: int,
    out_dir: Path,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run the training-only audit and write its files into ``out_dir``."""
    if any(r.split != "train" for r in records):
        raise ValueError("the audit accepts training records only")
    feats = list(
        bounded_map(audit_features, [str(root / r.relpath) for r in records], n_jobs=n_jobs)
    )
    labels = np.asarray([r.label for r in records], dtype=np.int64)
    class_names = {0: "REAL", 1: "FAKE"}
    numeric = {
        name: np.asarray([np.nan if f[name] is None else float(f[name]) for f in feats])
        for name in NUMERIC_FEATURES
    }
    phashes = np.asarray([f["phash"] for f in feats], dtype=np.uint64)

    exact_file = _groups_by([r.sha256 for r in records])
    exact_pixel = _groups_by([r.pixel_sha256 for r in records])
    near = near_duplicate_analysis(phashes, labels, threshold)
    exact_pixel_pairs = sum(len(g) * (len(g) - 1) // 2 for g in exact_pixel)

    def per_class_counter(key: str) -> dict[str, dict[str, int]]:
        out: dict[str, Counter] = {"REAL": Counter(), "FAKE": Counter()}
        for f, lab in zip(feats, labels, strict=True):
            out[class_names[int(lab)]][str(f[key])] += 1
        return {c: dict(sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))) for c, v in out.items()}

    quality_rounded: dict[str, Counter] = {"REAL": Counter(), "FAKE": Counter()}
    qtables: dict[str, Counter] = {"REAL": Counter(), "FAKE": Counter()}
    for f, lab in zip(feats, labels, strict=True):
        name = class_names[int(lab)]
        if f["jpeg_quality_est"] is not None:
            quality_rounded[name][str(round(f["jpeg_quality_est"]))] += 1
        if f["jpeg_qtables_sha"]:
            qtables[name][f["jpeg_qtables_sha"]] += 1
    shared_tables = set(qtables["REAL"]) & set(qtables["FAKE"])

    report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "scope": "official training split only",
        "n_images": len(records),
        "class_counts": {class_names[k]: int((labels == k).sum()) for k in (0, 1)},
        "formats": per_class_counter("format"),
        "modes": per_class_counter("mode"),
        "dimensions": {
            c: dict(
                Counter(
                    f"{f['width']}x{f['height']}"
                    for f, lab in zip(feats, labels, strict=True)
                    if class_names[int(lab)] == c
                )
            )
            for c in ("REAL", "FAKE")
        },
        "exact_duplicates": {
            "by_file_sha256": _exact_summary(exact_file, labels),
            "by_pixel_sha256": _exact_summary(exact_pixel, labels),
        },
        "near_duplicates": {
            "method": "64-bit DCT pHash (imagehash-compatible definition), Hamming distance",
            "pre_registered_threshold": threshold,
            "interpretation": "candidates for review, not confirmed duplicates",
            **{k: v for k, v in near.items() if not k.startswith("_")},
            "n_candidate_pairs_that_are_exact_pixel_duplicates": int(exact_pixel_pairs),
        },
        "compression": {
            "jpeg_quality_est_rounded_top10": {
                c: dict(v.most_common(10)) for c, v in quality_rounded.items()
            },
            "jpeg_subsampling": per_class_counter("jpeg_subsampling"),
            "jpeg_progressive": per_class_counter("jpeg_progressive"),
            "jpeg_qtables": {
                c: {"n_distinct": len(v), "top5": dict(v.most_common(5))}
                for c, v in qtables.items()
            },
            "n_qtables_shared_by_both_classes": len(shared_tables),
        },
        "numeric_features": {
            name: {
                "REAL": summarise(numeric[name][labels == 0]),
                "FAKE": summarise(numeric[name][labels == 1]),
                "difference": class_difference(
                    numeric[name][labels == 0], numeric[name][labels == 1]
                ),
            }
            for name in NUMERIC_FEATURES
        },
    }

    ensure_dir(out_dir / "figures")
    _write_features_csv(out_dir / "train_audit_features.csv", records, feats)
    _write_groups(out_dir / "train_duplicate_groups.json", records, exact_file, exact_pixel, near)
    _feature_figure(out_dir / "figures" / "feature_histograms.png", numeric, labels)
    preview = _select_preview_pairs(near, preview_pairs)
    _preview_figure(out_dir / "figures" / "near_duplicate_candidates.png", root, records, preview)
    report["preview_pairs_rendered"] = len(preview)
    atomic_write_json(out_dir / "audit_report.json", report)
    atomic_write_text(out_dir / "audit_summary.md", render_summary(report))
    return report


def _write_features_csv(
    path: Path, records: list[IndexRecord], feats: list[dict[str, Any]]
) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FEATURE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for record, f in zip(records, feats, strict=True):
        row = {k: f.get(k) for k in FEATURE_COLUMNS if k in f}
        row.update(image_id=record.image_id, label=record.label, phash=f"{f['phash']:016x}")
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = f"{v:.6g}"
        writer.writerow(row)
    atomic_write_text(path, buffer.getvalue())


def _write_groups(path: Path, records: list[IndexRecord], exact_file, exact_pixel, near) -> None:
    ids = [r.image_id for r in records]
    members_of = near["_members_of"]
    stored_pairs = [
        [ids[members_of[int(a)][0]], ids[members_of[int(b)][0]], int(d)]
        for a, b, d in near["_hash_pairs"][:_MAX_STORED_PAIRS]
    ]
    payload = {
        "scope": "official training split only",
        "exact_file_sha256_groups": [[ids[i] for i in g] for g in exact_file],
        "exact_pixel_sha256_groups": [[ids[i] for i in g] for g in exact_pixel],
        "near_duplicate_candidates": {
            "threshold": near["threshold"],
            "identical_phash_groups": [
                [ids[i] for i in m] for m in members_of.values() if len(m) > 1
            ],
            "distinct_phash_pairs_representatives": stored_pairs,
            "distinct_phash_pairs_truncated": len(near["_hash_pairs"]) > _MAX_STORED_PAIRS,
            "components": [[ids[i] for i in g] for g in near["_groups"]],
        },
    }
    atomic_write_text(path, json.dumps(payload, indent=1, sort_keys=True) + "\n")


def render_summary(report: dict[str, Any]) -> str:
    """Markdown summary generated from the report (no hand-written numbers)."""
    ex = report["exact_duplicates"]
    nd = report["near_duplicates"]
    comp = report["compression"]
    counts = report["class_counts"]
    lines = [
        "# Training-only dataset audit",
        "",
        f"Scope: {report['scope']}. Images: {report['n_images']:,} "
        f"(REAL {counts['REAL']:,}, FAKE {counts['FAKE']:,}).",
        "All statistics are descriptive. Candidate near-duplicates are screening results, "
        "not confirmed duplicates.",
        "",
        "## Formats and dimensions",
        "",
        f"- Formats: {json.dumps(report['formats'])}",
        f"- Modes: {json.dumps(report['modes'])}",
        f"- Dimensions: {json.dumps(report['dimensions'])}",
        "",
        "## Exact duplicates",
        "",
        "| criterion | groups | images in groups | redundant copies | cross-class groups |",
        "|---|---|---|---|---|",
    ]
    for name, s in ex.items():
        keys = ("n_groups", "n_images_in_groups", "n_redundant_copies", "n_cross_class_groups")
        cells = [s[k] for k in keys]
        lines.append(f"| {name} | " + " | ".join(str(c) for c in cells) + " |")
    exact_pairs = nd["n_candidate_pairs_that_are_exact_pixel_duplicates"]
    tables = comp["jpeg_qtables"]
    lines += [
        "",
        f"## Candidate near-duplicates (pHash Hamming <= {nd['pre_registered_threshold']}, "
        "pre-registered)",
        "",
        f"- Candidate pairs: {nd['n_candidate_pairs']:,} "
        f"(by distance: {json.dumps(nd['n_pairs_by_distance'])})",
        f"- Of which exact pixel duplicates: {exact_pairs:,}",
        f"- Cross-class candidate pairs: {nd['n_cross_class_pairs']:,}",
        f"- Components: {nd['n_components']:,} covering {nd['n_images_in_components']:,} images; "
        f"largest {nd['max_component_size']}; "
        f"cross-class components {nd['n_cross_class_components']}",
        "",
        "## Compression",
        "",
        "- Estimated JPEG quality (top 10 per class): "
        f"{json.dumps(comp['jpeg_quality_est_rounded_top10'])}",
        f"- Chroma subsampling (0=4:4:4, 1=4:2:2, 2=4:2:0): {json.dumps(comp['jpeg_subsampling'])}",
        f"- Distinct quantisation tables: REAL {tables['REAL']['n_distinct']}, "
        f"FAKE {tables['FAKE']['n_distinct']}, "
        f"shared {comp['n_qtables_shared_by_both_classes']}",
        "",
        "## Class differences (descriptive)",
        "",
        "| feature | REAL median | FAKE median | Cohen's d | KS | univariate AUC (FAKE vs REAL) |",
        "|---|---|---|---|---|---|",
    ]
    for name, block in report["numeric_features"].items():
        d = block["difference"]

        def fmt(v: Any) -> str:
            return "n/a" if v is None else f"{v:.3f}"

        lines.append(
            f"| {name} | {fmt(block['REAL'].get('median'))} | {fmt(block['FAKE'].get('median'))} | "
            f"{fmt(d['cohens_d'])} | {fmt(d['ks_statistic'])} | {fmt(d['auc_fake_vs_real'])} |"
        )
    lines += [
        "",
        "Figures: `figures/feature_histograms.png`, `figures/near_duplicate_candidates.png`.",
        "",
    ]
    return "\n".join(lines)
