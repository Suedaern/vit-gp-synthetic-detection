# ruff: noqa: RUF001 - Turkish figure text
"""Figures 01-05: methodology diagrams, training examples and a real evolved program.

Coordinates are inches on a page-sized canvas, so text sizes are the printed sizes. Every number
shown is read from the verified sources or checked against them.
"""

from __future__ import annotations

import statistics as st
from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from vitgp.final.structure import Tree, linear_form, parse
from vitgp.pubfig.quantitative import SWEEP, FigureResult
from vitgp.pubfig.sources import Sources
from vitgp.pubfig.style import COLOR, DOUBLE, INK, INK2, MUTED, SINGLE

SHARED, NEUTRAL, TRAIN, TEST = "#dfe8f1", "#f4f4f4", "#f7faf7", "#fbf1ec"
TINT = {"mlp": "#dad6ec", "linear_svm": "#d3ebe7", "rf": "#faedd0", "gp": "#f6d9cf"}


class Canvas:
    """Page-sized drawing surface with boxes, elbow arrows and labels."""

    def __init__(self, width: float, height: float) -> None:
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, width), ylim=(0, height))
        self.ax.set_axis_off()

    def text(self, x: float, y: float, s: str, size: float = 7.2, **kw: Any) -> Any:
        kw = {"ha": "center", "va": "center", "color": INK, "linespacing": 1.15, **kw}
        return self.ax.text(x, y, s, fontsize=size, **kw)

    def box(
        self, x: float, y: float, w: float, h: float, s: str, fc: str = NEUTRAL, **kw: Any
    ) -> tuple[float, float, float, float]:
        """Rounded box with centred text; the text is later checked to fit inside."""
        size, bold = kw.pop("size", 7.2), kw.pop("bold", False)
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.05",
            fc=fc,
            ec=kw.pop("ec", INK2),
            lw=kw.pop("lw", 0.7),
            **kw,
        )
        self.ax.add_patch(patch)
        label = self.text(x + w / 2, y + h / 2, s, size, weight="bold" if bold else "normal")
        label.vitgp_box = patch
        return (x, y, w, h)

    def zone(self, x: float, y: float, w: float, h: float, fc: str, **kw: Any) -> None:
        kw = {"ec": MUTED, "lw": 0.7, "ls": "-", **kw}
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, zorder=0, **kw))

    def path(self, points: Sequence[tuple[float, float]], arrow: bool = True, **kw: Any) -> None:
        """Polyline through ``points`` whose last segment ends in an arrow head."""
        style = {"color": INK2, "lw": 0.9, **kw}
        if len(points) > 2 or not arrow:
            end = len(points) - 1 if arrow else len(points)
            xs, ys = zip(*points[:end], strict=True)
            self.ax.plot(xs, ys, solid_joinstyle="miter", zorder=1.5, **style)
        if arrow:
            self.ax.add_patch(
                FancyArrowPatch(
                    points[-2],
                    points[-1],
                    arrowstyle="-|>",
                    mutation_scale=7,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=1.5,
                    **style,
                )
            )


def right(b: tuple[float, float, float, float]) -> tuple[float, float]:
    return b[0] + b[2], b[1] + b[3] / 2


def left(b: tuple[float, float, float, float]) -> tuple[float, float]:
    return b[0], b[1] + b[3] / 2


def top(b: tuple[float, float, float, float]) -> tuple[float, float]:
    return b[0] + b[2] / 2, b[1] + b[3]


def bottom(b: tuple[float, float, float, float]) -> tuple[float, float]:
    return b[0] + b[2] / 2, b[1]


def _n(value: float) -> str:
    """Thousands separated by a thin gap: 100000 -> 100 000."""
    return f"{value:,.0f}".replace(",", " ")


# ------------------------------------------------------------------ figure 01
def fig01(src: Sources) -> FigureResult:
    d, test = src.duplicates, src.final["data"]
    total = d["n_train"] + d["n_test"]
    c = Canvas(DOUBLE, 4.55)
    # shared feature extraction (top row)
    c.zone(0.05, 3.47, 7.06, 1.03, "white", ls=(0, (4, 2)))
    c.text(0.13, 4.37, "Paylaşılan öznitelik çıkarımı (tüm sınıflandırıcılar için ortak)", 7.4,
           ha="left", weight="bold")  # fmt: skip
    y, h = 3.57, 0.66
    stages = [
        (0.92, f"CIFAKE\n{_n(total)} görüntü\n32×32, 2 sınıf"),
        (0.92, "Bütünlük\ndoğrulaması\n(SHA-256)"),
        (0.92, f"Tam kopya\nanalizi ({d['groups']}\neğitim çifti)"),
        (0.92, "Ön işleme\n224×224,\nnormalleştirme"),
        (0.94, "Dondurulmuş\nViT-B/16\n(eğitilmez)"),
        (0.86, "[CLS]\ngömmesi\n768 boyut"),
        (0.92, "Önbellek\nmatrisleri\n(FP32)"),
    ]
    x, boxes = 0.13, []
    for i, (w, s) in enumerate(stages):
        fc = SHARED if i != 4 else "#c3d3e4"
        boxes.append(c.box(x, y, w, h, s, fc, size=6.9))
        x += w + 0.09
    for a, b in pairwise(boxes):
        c.path([right(a), left(b)])
    # training zone and locked test zone
    c.zone(0.05, 0.92, 4.98, 2.36, TRAIN)
    c.text(0.34, 3.16, f"Yalnız resmî eğitim bölümü ({_n(d['n_train'])} görüntü)", 7.4, ha="left",
           weight="bold")  # fmt: skip
    c.zone(5.25, 0.92, 1.86, 2.36, TEST)
    c.text(5.33, 3.16, f"Kilitli resmî test ({_n(d['n_test'])})", 7.4, ha="left", weight="bold")
    c.path([(5.14, 0.86), (5.14, 3.40)], arrow=False, color=COLOR["gp"], lw=1.5, ls=(0, (4, 2)))
    # classifier branches
    names = {
        "mlp": "MLP",
        "linear_svm": "LinearSVC",
        "rf": "Rastgele Orman (RF)",
        "gp": "Genetik Programlama (GP)",
    }
    bus_in, bus_out, branches = 0.24, 1.96, []
    for i, (f, name) in enumerate(names.items()):
        b = c.box(0.36, 2.62 - i * 0.44, 1.48, 0.34, name, TINT[f], ec=COLOR[f], lw=1.0)
        branches.append(b)
        c.path([(bus_in, left(b)[1]), left(b)])
        c.path([right(b), (bus_out, right(b)[1])], arrow=False)
    c.path([bottom(boxes[6]), (bottom(boxes[6])[0], 3.38), (bus_in, 3.38),
            (bus_in, left(branches[-1])[1])], arrow=False)  # fmt: skip
    c.path([(bus_out, right(branches[0])[1]), (bus_out, right(branches[-1])[1])], arrow=False)
    nested = c.box(2.14, 1.94, 1.24, 0.92, "İç içe çapraz\ndoğrulama\n5 dış × 3 iç kat\n"
                   "Protokol A ve C", "white")  # fmt: skip
    study = c.box(2.14, 1.10, 1.24, 0.62, "Parsimoni taraması\nve tohum\ntekrarları", "white")
    c.path([(bus_out, left(nested)[1]), left(nested)])
    c.path([bottom(nested), top(study)])
    choose = c.box(3.62, 1.94, 1.28, 0.92, "Son seçim\n(3 katlı CV) ve\n"
                   f"{_n(d['n_train'])} örnekle\nson eğitim", "white")  # fmt: skip
    c.path([right(nested), left(choose)])
    lock = c.box(3.62, 1.10, 1.28, 0.62, "Model, tohum ve\neşiklerin\ndondurulması", "white",
                 lw=1.2)  # fmt: skip
    c.path([bottom(choose), top(lock)])
    # test zone
    once = c.box(5.40, 2.22, 1.42, 0.72, "Tek seferlik\ndeğerlendirme\n(kayıtlı erişim)", "white")
    a = c.box(5.40, 1.62, 1.42, 0.40, f"Protokol A: {_n(test['n_test'])}", "white")
    b = c.box(5.40, 1.04, 1.42, 0.46, f"Protokol B: {_n(test['protocol_b_retained'])}\n"
              f"({test['protocol_b_excluded']} örtüşme hariç)", "white", size=6.9)  # fmt: skip
    c.path([bottom(once), top(a)])
    c.path([bottom(a), top(b)])
    c.path([right(lock), (5.02, right(lock)[1]), (5.02, 2.58), left(once)])
    c.path([(6.99, 3.57), (6.99, 2.58), right(once)], ls=":")
    # analyses
    c.box(0.62, 0.12, 2.62, 0.50, "Yapısal analiz (yalnız eğitim koşuları):\n"
          "program boyutu, doğrusallık, koordinatlar", NEUTRAL)  # fmt: skip
    c.box(3.62, 0.12, 3.12, 0.50, "İstatistiksel analiz: güven aralıkları,\neşli farklar ve "
          "tohum değişkenliği", NEUTRAL)  # fmt: skip
    c.path([bottom(study), (bottom(study)[0], 0.62)])
    c.path([(bottom(study)[0], 0.77), (4.30, 0.77), (4.30, 0.62)])
    c.path([bottom(b), (bottom(b)[0], 0.62)])
    return FigureResult(
        c.fig,
        {"parameters": [
            {"quantity": k, "value": v}
            for k, v in {"total_images": total, "train_images": d["n_train"],
                         "test_images": d["n_test"], "duplicate_pairs": d["groups"],
                         "protocol_b_retained": test["protocol_b_retained"]}.items()
        ]},
        {"total": total, "n_train": d["n_train"], "n_test": d["n_test"]},
        ["data:train_index", "data:integrity", "final:results", "frozen:manifests"],
        ["schematic; every number is read from the verified sources"],
    )  # fmt: skip


# ------------------------------------------------------------------ figure 02
def fig02(src: Sources) -> FigureResult:
    classes = ("REAL", "FAKE")
    title = {"REAL": "REAL (gerçek fotoğraf)", "FAKE": "FAKE (yapay üretilmiş)"}
    fig = plt.figure(figsize=(SINGLE, 3.95))
    cell, gap, x0 = 0.80, 0.045, 0.085
    rows = []
    for block, cls in enumerate(classes):
        items = [e for e in src.examples if e["class_name"] == cls]
        y_top = 3.95 - 0.22 - block * 1.95
        fig.text(x0 / SINGLE, (y_top + 0.05) / 3.95, f"({'ab'[block]}) {title[cls]}", fontsize=8,
                 ha="left", va="bottom", color=INK)  # fmt: skip
        for i, e in enumerate(items):
            if e["pixels"].shape != (32, 32, 3):
                raise ValueError(f"{e['image_id']}: unexpected image shape")
            r, k = divmod(i, 4)
            left_, low = x0 + k * (cell + gap), y_top - (r + 1) * cell - r * gap
            ax = fig.add_axes((left_ / SINGLE, low / 3.95, cell / SINGLE, cell / 3.95))
            ax.imshow(e["pixels"], interpolation="nearest")
            ax.set_axis_off()
            rows.append({"panel": cls, "row": r, "column": k, "image_id": e["image_id"]})
    return FigureResult(
        fig,
        {"selected_images": rows},
        {"n": len(rows)},
        ["data:train_index", "data:examples"],
        [
            "8 images per class, uniform sampling without replacement from the training index",
            'seed: derive_seed(master, "publication_figures", "fig02", class); sorted by image id',
            "nearest-neighbour enlargement of the original 32x32 pixels; no enhancement",
        ],
        ["A random sample is illustrative and not a statistical description of the classes."],
    )


# ------------------------------------------------------------------ figure 03
def _mini_tree(c: Canvas, x: float, y: float) -> None:
    nodes = {"+": (x, y), "−": (x - 0.24, y - 0.27), "$x_7$": (x + 0.24, y - 0.27),
             "$x_2$": (x - 0.42, y - 0.54), "$x_5$": (x - 0.06, y - 0.54)}  # fmt: skip
    for a, b in (("+", "−"), ("+", "$x_7$"), ("−", "$x_2$"), ("−", "$x_5$")):
        c.path([nodes[a], nodes[b]], arrow=False, lw=0.8)
    for s, (px, py) in nodes.items():
        leaf = s.startswith("$")
        c.ax.add_patch(Circle((px, py), 0.105, fc="white" if leaf else "#cccccc", ec=INK, lw=0.6,
                              zorder=2))  # fmt: skip
        c.text(px, py - 0.005, s, 6.6, zorder=3)


def fig03(src: Sources) -> FigureResult:
    p = src.models["gp__r0"]["params"]
    from vitgp.gp.estimator import MonitoredSymbolicClassifier

    gp = MonitoredSymbolicClassifier()  # default operator probabilities used by every run
    for unit in src.R["sweep"].values():
        if any(k.startswith("p_") for k in unit["selected_params"]):
            raise ValueError("operator probabilities were overridden in a stored run")
    ops = {
        "Çaprazlama": gp.p_crossover,
        "Alt ağaç mutasyonu": gp.p_subtree_mutation,
        "Kaldırma (hoist) mutasyonu": gp.p_hoist_mutation,
        "Nokta mutasyonu": gp.p_point_mutation,
    }
    ops["Kopyalama (yeniden üretim)"] = 1 - sum(ops.values())
    low, high = p["init_depth"]
    c = Canvas(DOUBLE, 4.42)
    y1, h1 = 3.28, 0.92
    data = c.box(0.08, y1, 1.22, h1, "ViT gömmeleri\n768 boyut\nstandartlaştırma\n"
                 f"ve ×{p['input_scale']:g} ölçekleme", SHARED)  # fmt: skip
    init = c.box(1.52, y1, 1.22, h1, f"Başlangıç\npopülasyonu\n{p['population_size']} program\n"
                 f"derinlik {low}–{high}", NEUTRAL)  # fmt: skip
    c.zone(2.96, y1, 1.24, h1, "white", ec=INK2)
    _mini_tree(c, 3.62, y1 + 0.70)
    c.text(3.58, y1 + 1.03, "İfade ağacı gösterimi T", 7.0)
    run = c.box(4.42, y1, 1.22, h1, "Program yürütme\nskor f(x)\n+, −, ×, ÷, |·|, −(·)\n"
                "(korumalı bölme)", NEUTRAL)  # fmt: skip
    prob = c.box(5.86, y1, 1.22, h1, "Sigmoid\np = σ(f(x))\nve ikili\nlog-kayıp", NEUTRAL)
    for a, b in ((right(data), left(init)), (right(init), (2.96, y1 + h1 / 2)),
                 ((4.20, y1 + h1 / 2), left(run)), (right(run), left(prob))):  # fmt: skip
        c.path([a, b])
    # evaluation of the generation (second row, right to left)
    y2, h2 = 1.86, 0.86
    fit = c.box(5.48, y2, 1.60, h2, "Cezalı uygunluk\nJ(T) = LogKayıp(T) + c·L(T)\n"
                "L(T): düğüm sayısı", "#f6d9cf", ec=COLOR["gp"], lw=1.0, size=6.9)  # fmt: skip
    check = c.box(3.86, y2, 1.38, h2, "Sayısal geçerlilik\ndenetimi: tüm\nuygunluklar sonlu mu?",
                  NEUTRAL)  # fmt: skip
    c.path([(6.47, y1), (6.47, y2 + h2)])
    c.path([left(fit), right(check)])
    fail = c.box(3.86, 1.22, 1.38, 0.38, "Hayır: koşu geçersiz", "white", ls="--", size=6.9)
    c.path([bottom(check), top(fail)], ls="-")
    cx, cy, rx, ry = 2.92, y2 + h2 / 2, 0.50, 0.43
    c.ax.add_patch(Polygon([(cx - rx, cy), (cx, cy + ry), (cx + rx, cy), (cx, cy - ry)],
                           fc="white", ec=INK2, lw=0.8))  # fmt: skip
    c.text(cx, cy, f"Nesil\n{p['generations']}?", 7.2)
    c.path([left(check), (cx + rx, cy)])
    c.text(3.64, cy + 0.10, "evet", 6.8)
    # selection by penalised fitness, variation, next generation (left loop)
    select = c.box(0.42, y2, 1.56, h2, f"Turnuva seçimi (k = {p['tournament_size']})\nen düşük "
                   "cezalı\nuygunluk J kazanır", "#f6d9cf", ec=COLOR["gp"], lw=1.0)  # fmt: skip
    c.path([(cx - rx, cy), right(select)])
    c.text(2.20, cy + 0.10, "hayır", 6.8)
    c.zone(1.06, 0.10, 1.74, 1.46, "white", ec=INK2)
    c.text(1.13, 1.42, "Genetik operatörler (olasılık)", 7.2, ha="left", weight="bold")
    for i, (name, value) in enumerate(ops.items()):
        c.text(1.13, 1.20 - i * 0.225, name, 7.0, ha="left")
        c.text(2.74, 1.20 - i * 0.225, f"{value:.2f}", 7.0, ha="right")
    c.path([(1.50, y2), (1.50, 1.56)])
    new = c.box(0.08, 0.10, 0.76, 0.72, f"Yeni nesil\n{p['population_size']}\nprogram", NEUTRAL)
    c.path([(1.06, right(new)[1]), right(new)])
    # loop back to execution, routed between the rows
    c.path([(0.24, 0.82), (0.24, 3.03), (5.03, 3.03), (5.03, y1)], color=COLOR["gp"], lw=1.2)
    c.text(1.10, 3.12, "sonraki nesil", 6.8, color=COLOR["gp"])
    c.box(4.10, 0.10, 2.98, 0.72, f"Son program: {p['generations']}. nesilde en düşük HAM "
                  "log-kayıp\n(parsimoni cezası bu adımda kullanılmaz)", "#e3e3e3", lw=1.2,
                  size=7.0)  # fmt: skip
    c.path([(cx, cy - ry), (cx, 1.12), (3.86 + 1.52, 1.12), (5.38, 0.82)])
    c.text(3.00, 1.27, "evet", 6.8, ha="left")
    return FigureResult(
        c.fig,
        {"parameters": [
            {"quantity": k, "value": v}
            for k, v in {**{q: p[q] for q in ("population_size", "generations", "tournament_size",
                                              "input_scale")},
                         "init_depth": f"{low}-{high}", "embedding_dimensions": 768,
                         **{f"p({k})": round(v, 10) for k, v in ops.items()}}.items()
        ]},
        {"p_reproduction": ops["Kopyalama (yeniden üretim)"], "pop": p["population_size"],
         "gen": p["generations"], "k": p["tournament_size"]},
        ["final:models", SWEEP, "frozen:manifests"],
        ["schematic; parameters from the stored final GP configuration",
         "operator probabilities: estimator defaults (hashed in the final manifest)"],
    )  # fmt: skip


# ------------------------------------------------------------------ figure 04
def select_program(units: dict[str, dict[str, Any]], parsimony: float) -> tuple[str, float]:
    """Program closest to its group's median length; ties: lowest fold, then lowest seed.

    The rule uses program length only, never a performance value.
    """
    group = {
        k: u for k, u in units.items() if u["selected_params"]["parsimony_coefficient"] == parsimony
    }
    length = {k: u["outer"]["diagnostics"]["node_count"] for k, u in group.items()}
    median = float(st.median(length.values()))
    key = min(
        group,
        key=lambda k: (abs(length[k] - median), group[k]["outer_fold"], group[k]["repetition"]),
    )
    return key, median


def tree_layout(tree: Tree) -> list[dict[str, Any]]:
    """Nodes in pre-order with leaf-ordered x, depth and parent index (parents are centred)."""
    nodes: list[dict[str, Any]] = []
    leaves = 0

    def visit(node: Tree, depth: int, parent: int | None) -> float:
        nonlocal leaves
        index = len(nodes)
        kind, payload = node
        nodes.append({"kind": kind, "value": payload, "depth": depth, "parent": parent})
        if kind in ("x", "c"):
            x = float(leaves)
            leaves += 1
        else:
            xs = [visit(child, depth + 1, index) for child in payload]
            x = sum(xs) / len(xs)
            nodes[index]["value"] = None
        nodes[index]["x"] = x
        return x

    visit(tree, 0, None)
    return nodes


def linear_text(form: dict[int | None, Fraction]) -> str:
    """Mathtext of an exact linear form, by decreasing |coefficient| then coordinate."""
    terms = sorted(
        ((k, v) for k, v in form.items() if k is not None and v), key=lambda t: (-abs(t[1]), t[0])
    )
    out = ""
    for i, (k, v) in enumerate(terms):
        sign = "-" if v < 0 else ("" if i == 0 else "+")
        size = "" if abs(v) == 1 else f"{abs(v)}\\,"
        out += f"{sign}{size}x_{{{k}}}"
    constant = form.get(None, Fraction(0))
    if constant:
        out += f"{'-' if constant < 0 else '+'}{abs(constant)}"
    return f"$f(x) = {out or '0'}$"


TREE_PARSIMONY = 0.003  # the group with the smallest programs: the complete tree is legible
SYMBOL = {"add": "+", "sub": "−", "mul": "×", "div": "÷", "abs": "|·|", "neg": "−(·)"}


def fig04(src: Sources) -> FigureResult:
    uid, median = select_program(src.R["sweep"], TREE_PARSIMONY)
    unit = src.R["sweep"][uid]
    d = unit["outer"]["diagnostics"]
    tree = parse(d["expression"])
    nodes = tree_layout(tree)
    form = linear_form(tree)
    depth = max(n["depth"] for n in nodes)
    if (len(nodes), depth) != (d["node_count"], d["depth"]):
        raise ValueError("parsed tree disagrees with the stored node count or depth")
    height = 4.4
    c = Canvas(DOUBLE, height)
    n_leaves = 1 + max(n["x"] for n in nodes)
    dx, dy = min(6.7 / n_leaves, 0.42), 3.55 / max(depth, 1)
    x0 = 0.35
    spots = [(x0 + n["x"] * dx, height - 0.24 - n["depth"] * dy) for n in nodes]
    for n, spot in zip(nodes, spots, strict=True):
        if n["parent"] is not None:
            c.path([spots[n["parent"]], spot], arrow=False, lw=0.8)
    for n, (x, y) in zip(nodes, spots, strict=True):
        if n["kind"] == "x":
            c.ax.add_patch(Rectangle((x - 0.175, y - 0.095), 0.35, 0.19, fc="white", ec=INK,
                                     lw=0.7, zorder=2))  # fmt: skip
            c.text(x, y, f"$x_{{{n['value']}}}$", 7.2, zorder=3)
        elif n["kind"] == "c":
            c.ax.add_patch(Rectangle((x - 0.175, y - 0.095), 0.35, 0.19, fc="#fdf3d6", ec=INK,
                                     lw=0.7, zorder=2))  # fmt: skip
            c.text(x, y, f"{float(n['value']):g}", 7.0, zorder=3)
        else:
            c.ax.add_patch(Circle((x, y), 0.115, fc="#f6d9cf", ec=COLOR["gp"], lw=0.9, zorder=2))
            c.text(x, y, SYMBOL[n["kind"]], 8.0, zorder=3)
    info = [
        ("Protokol / dış kat / tohum", f"A / {unit['outer_fold']} / T{unit['repetition']}"),
        ("Parsimoni katsayısı c", f"{TREE_PARSIMONY:g}"),
        ("Program uzunluğu", f"{d['node_count']} düğüm (medyan {median:g})"),
        ("Ağaç derinliği", str(d["depth"])),
        ("Farklı koordinat", f"{d['n_distinct_features']} / 768"),
        ("Sabit terminal", str(d["n_constants"])),
    ]
    bx, by = 4.62, 0.34
    for i, (k, v) in enumerate(info):
        y = by + (len(info) - 1 - i) * 0.17
        c.text(bx, y, k, 7.0, ha="left", va="baseline", color=INK2)
        c.text(bx + 1.30, y, v, 7.0, ha="left", va="baseline")
    if form is not None:
        c.text(1.75, 0.95, "Kesin sadeleştirme (doğrusal skor):", 7.2, ha="center", color=INK2)
        c.text(1.75, 0.66, linear_text(form), 8.6)
    return FigureResult(
        c.fig,
        {"nodes": [
            {"index": i, "parent": n["parent"], "depth": n["depth"], "kind": n["kind"],
             "value": None if n["value"] is None else str(n["value"])}
            for i, n in enumerate(nodes)
        ], "program": [{"unit_id": uid, "expression": d["expression"]}]},
        {"uid": uid, "nodes": d["node_count"], "depth": d["depth"], "fold": unit["outer_fold"],
         "rep": unit["repetition"], "features": d["n_distinct_features"], "median": median,
         "c": TREE_PARSIMONY, "simplified": None if form is None else linear_text(form)},
        [SWEEP],
        [
            "selection: smallest |length - group median| for c = 0.003; ties by fold, then seed",
            "complete tree parsed from the stored expression; node count and depth re-checked",
            "exact simplification with rational arithmetic and gplearn's protected division",
        ],
        ["One program illustrates the representation; it does not characterise all programs."],
    )  # fmt: skip


# ------------------------------------------------------------------ figure 05
def fig05(src: Sources) -> FigureResult:
    d, test = src.duplicates, src.final["data"]
    c = Canvas(DOUBLE, 4.65)
    valid, inner, train = "#1c5cab", "#6da7ec", "#d6e2f0"
    # (a) nested cross-validation
    c.text(0.08, 4.50, "(a) İç içe çapraz doğrulama (Protokol A)", 8, ha="left")
    x0, y0, w, h = 0.72, 3.98, 0.42, 0.17
    c.text(x0 + 2.5 * w, 4.29, f"Resmî eğitim bölümü: {_n(d['n_train'])} görüntü", 7.2)
    for r in range(5):
        for k in range(5):
            c.ax.add_patch(Rectangle((x0 + k * w, y0 - r * 0.21), w - 0.03, h,
                                     fc=valid if k == r else train, ec=INK2, lw=0.4))  # fmt: skip
        c.text(x0 - 0.06, y0 - r * 0.21 + h / 2, f"Dış kat {r}", 6.9, ha="right")
    c.path([(x0 + 3 * w, y0 - 4 * 0.21 - 0.03), (x0 + 3 * w, 2.84)])
    c.text(x0 + 3 * w + 0.09, 2.98, "her dış eğitim kümesi (80 000)", 6.9, ha="left")
    iw, iy = 0.56, 2.62
    for r in range(3):
        for k in range(3):
            c.ax.add_patch(Rectangle((x0 + 0.42 + k * iw, iy - r * 0.21), iw - 0.03, h,
                                     fc=inner if k == r else train, ec=INK2, lw=0.4))  # fmt: skip
        c.text(x0 + 0.36, iy - r * 0.21 + h / 2, f"İç kat {r}", 6.9, ha="right")
    c.text(0.10, 1.95, "İç katlar: hiperparametre seçimi (ort. ROC-AUC).\nDış kat: seçilen "
           "model yeniden eğitilir, bir kez ölçülür.\nÖn işleme yalnız eğitim katlarına uyarlanır.",
           6.9, ha="left", va="center", linespacing=1.3)  # fmt: skip
    for i, (fc, s) in enumerate(
        ((train, "eğitim"), (valid, "dış doğrulama"), ("#6da7ec", "iç doğrulama"))
    ):
        lx = 0.12 + (0, 0.62, 1.60)[i]
        c.ax.add_patch(Rectangle((lx, 1.60), 0.13, 0.11, fc=fc, ec=INK2, lw=0.4))
        c.text(lx + 0.18, 1.655, s, 6.9, ha="left")
    c.path([(3.50, 1.52), (3.50, 4.58)], arrow=False, color=MUTED, lw=0.6)
    # (b) duplicate-group-aware folds
    c.text(3.62, 4.50, "(b) Tam kopya grubu farkındalıklı CV (Protokol C)", 8, ha="left")
    pairs = {"o": COLOR["gp"], "s": "#2A9D8F", "^": "#332288"}
    layouts = (
        ("Protokol A: çiftler\nayrılabilir", 3.62,
         {"o": ((0, 0.30), (3, 0.30)), "s": ((1, 0.55), (1, 0.18)), "^": ((2, 0.55), (4, 0.55))}),
        ("Protokol C: çiftler\naynı katta kalır", 5.42,
         {"o": ((0, 0.50), (0, 0.18)), "s": ((1, 0.50), (1, 0.18)), "^": ((4, 0.50), (4, 0.18))}),
    )  # fmt: skip
    for title, bx, marks in layouts:
        c.text(bx + 0.80, 4.20, title, 7.2)
        for k in range(5):
            c.ax.add_patch(Rectangle((bx + k * 0.32, 3.22), 0.29, 0.76,
                                     fc=valid if k == 0 else train, ec=INK2, lw=0.4,
                                     alpha=0.45 if k == 0 else 1))  # fmt: skip
            c.text(bx + k * 0.32 + 0.145, 3.13, str(k), 6.8, color=INK2)
        for m, ((ka, ya), (kb, yb)) in marks.items():
            xa, xb = bx + ka * 0.32 + 0.145, bx + kb * 0.32 + 0.145
            c.ax.plot([xa, xb], [3.22 + ya, 3.22 + yb], color=pairs[m], lw=1.0, ls=(0, (2, 1)))
            c.ax.plot(
                [xa, xb], [3.22 + ya, 3.22 + yb], m, color=pairs[m], ms=5, mec="white", mew=0.5
            )
    c.text(3.62, 2.63, f"Eğitim bölümündeki {d['groups']} tam kopya çiftinden "
           f"{d['groups_spanning_A_folds']} tanesi Protokol A'da farklı\ndış katlara düşer. "
           "Protokol C'de grup kimliği (piksel özeti) dış ve iç\nkatlarda korunur; hiçbir çift "
           "eğitim ile doğrulama arasında bölünmez.\nProtokol C yalnız eğitim verisi üzerinde bir "
           "duyarlılık analizidir.", 6.9, ha="left", linespacing=1.3)  # fmt: skip
    c.text(3.62, 2.02, "Aynı renk ve biçimdeki iki işaret bir tam kopya çiftini gösterir (şematik);"
           "\n0–4: dış katlar, koyu sütun: doğrulama katı (kat 0).", 6.9, ha="left", color=INK2,
           linespacing=1.3)  # fmt: skip
    c.path([(0.06, 1.46), (7.10, 1.46)], arrow=False, color=MUTED, lw=0.6)
    # (c) final evaluation
    c.text(0.08, 1.33, "(c) Son değerlendirme", 8, ha="left")
    full = c.box(0.10, 0.42, 1.40, 0.68, f"{_n(d['n_train'])} eğitim\ngörüntüsü: 3 katlı\nseçim",
                 train)  # fmt: skip
    fit = c.box(1.70, 0.42, 1.24, 0.68, "Son eğitim\n(GP: 5 tohum)\nve dondurma", train)
    c.path([right(full), left(fit)])
    predict = c.box(3.42, 0.42, 1.36, 0.68, f"{_n(test['n_test'])} test görüntüsü\ntek seferlik\n"
                    "tahmin", TEST, ec=COLOR["gp"], lw=1.0)  # fmt: skip
    c.path([right(fit), left(predict)])
    c.path([(3.18, 0.30), (3.18, 1.17)], arrow=False, color=COLOR["gp"], lw=1.4, ls=(0, (4, 2)))
    c.text(3.26, 1.25, "kilitli test sınırı", 6.9, ha="left", color=COLOR["gp"])
    a = c.box(5.16, 0.82, 1.92, 0.42, f"Protokol A (birincil):\ntüm {_n(test['n_test'])} görüntü",
              "white", size=6.9)  # fmt: skip
    b = c.box(5.16, 0.28, 1.92, 0.42, f"Protokol B (duyarlılık): {_n(test['protocol_b_retained'])}"
              f"\n({test['protocol_b_excluded']} tam örtüşme hariç)", "white", size=6.9,
              ls="--")  # fmt: skip
    mid = right(predict)
    for target in (a, b):
        c.path([mid, (4.98, mid[1]), (4.98, left(target)[1]), left(target)])
    c.text(0.10, 0.12, "Protokol B aynı kayıtlı tahminlerin alt kümesidir; bağımsız bir "
           "test kümesi değildir ve yeniden eğitim ya da çıkarım içermez.", 6.9, ha="left",
           color=INK2)  # fmt: skip
    return FigureResult(
        c.fig,
        {"parameters": [
            {"quantity": k, "value": v}
            for k, v in {"train_images": d["n_train"], "outer_folds": 5, "inner_folds": 3,
                         "duplicate_pairs": d["groups"],
                         "pairs_split_in_protocol_A": d["groups_spanning_A_folds"],
                         "test_images": test["n_test"],
                         "protocol_b_excluded": test["protocol_b_excluded"],
                         "protocol_b_retained": test["protocol_b_retained"]}.items()
        ]},
        {"groups": d["groups"], "spanning": d["groups_spanning_A_folds"]},
        ["data:train_index", "data:folds", "final:results", "frozen:manifests"],
        ["schematic; the pair symbols in panel b illustrate the rule and are not real images"],
    )  # fmt: skip
