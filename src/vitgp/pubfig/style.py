"""Shared visual style, deterministic export and automated layout checks."""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text

SINGLE, DOUBLE = 3.5, 7.16  # IEEE column widths (inches)
MIN_FONT_PT = 6.0
PNG_DPI = 600

FAMILIES = ("mlp", "linear_svm", "rf", "gp")
LABEL = {"mlp": "MLP", "linear_svm": "LinearSVC", "rf": "RF", "gp": "GP"}
# Distinct in normal/protan/deutan vision and in grayscale (L* 22/59/72/47); always with a marker.
COLOR = {"mlp": "#332288", "linear_svm": "#2A9D8F", "rf": "#E3A72F", "gp": "#C4451C"}
MARKER = {"mlp": "^", "linear_svm": "s", "rf": "D", "gp": "o"}
LINE = {"mlp": "-", "linear_svm": (0, (5, 1.5)), "rf": (0, (3, 1, 1, 1)), "gp": "-"}
PARSIMONY_COLOR = ("#86b6ef", "#3987e5", "#1c5cab", "#0d2b55")  # light to dark = weak to strong
PARSIMONY_MARKER = ("o", "s", "^", "D")
INK, INK2, MUTED, GRID = "#111111", "#4a4a4a", "#8a8a8a", "#e4e4e4"

RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "axes.titlelocation": "left",
    "axes.titlepad": 4,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,  # embed TrueType fonts
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "svg.hashsalt": "vitgp-pubfig",  # deterministic SVG ids
}


@contextmanager
def styled() -> Iterator[None]:
    with matplotlib.rc_context(RC):
        yield


def panel(ax: Any, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", color=INK)


def export(fig: Figure, fmt: str) -> bytes:
    """Render at the exact physical size, without timestamps (byte-reproducible)."""
    meta: dict[str, Any] = {
        "pdf": {"Creator": "vitgp", "Producer": "matplotlib", "CreationDate": None},
        "svg": {"Creator": "vitgp", "Date": None},
        "png": {"Software": None},
    }[fmt]
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=PNG_DPI, metadata=meta)
    return buffer.getvalue()


# ------------------------------------------------------------- layout checks
def _drawn_texts(fig: Figure) -> list[Text]:
    """Every text that is really drawn (tick labels outside the view limits are not)."""
    ticks: set[int] = set()
    keep: list[Text] = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            tol = 1e-9 * max(abs(low), abs(high), 1.0)
            for minor in (False, True):
                locs = axis.get_minorticklocs() if minor else axis.get_majorticklocs()
                items = axis.get_minor_ticks() if minor else axis.get_major_ticks()
                for tick in items:
                    ticks.update((id(tick.label1), id(tick.label2)))
                if not ax.axison:
                    continue
                for loc, tick in zip(locs, items, strict=False):
                    if low - tol <= loc <= high + tol:
                        keep += [t for t in (tick.label1, tick.label2) if t.get_visible()]
    keep += [t for t in fig.findobj(Text) if id(t) not in ticks and t.get_visible()]
    return [t for t in keep if t.get_text().strip()]


def layout_issues(fig: Figure) -> list[str]:
    """Clipped, overlapping, undersized or box-overflowing text at the final physical size."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = _drawn_texts(fig)
    boxes = [t.get_window_extent(renderer) for t in texts]
    issues = []
    width, height = fig.bbox.width, fig.bbox.height
    for t, b in zip(texts, boxes, strict=True):
        name = t.get_text().replace("\n", " / ")[:45]
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > width + 0.5 or b.y1 > height + 0.5:
            issues.append(f"clipped: {name!r}")
        if t.get_fontsize() < MIN_FONT_PT:
            issues.append(f"font {t.get_fontsize():.1f} pt < {MIN_FONT_PT}: {name!r}")
        host = getattr(t, "vitgp_box", None)
        if host is not None:
            h = host.get_window_extent(renderer)
            if b.x0 < h.x0 or b.x1 > h.x1 or b.y0 < h.y0 or b.y1 > h.y1:
                issues.append(f"text exceeds its box: {name!r}")
    tol = fig.dpi / 72 * 0.6  # 0.6 pt
    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > tol and dy > tol:
                issues.append(
                    f"overlap: {texts[i].get_text()[:30]!r} / {texts[j].get_text()[:30]!r}"
                )
    return issues


def close(fig: Figure) -> None:
    plt.close(fig)
