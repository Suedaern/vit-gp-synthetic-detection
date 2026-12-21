# ruff: noqa: RUF001 - Turkish figure text
"""Figures 06-14 and supplementary figures: plots of stored measurements only.

Hierarchy rule used everywhere: seeds are summarised inside their fold first, folds afterwards;
seeds and folds are never pooled as independent observations.
"""

from __future__ import annotations

import statistics as st
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve

from vitgp.final.report import cv_tables, final_tables, seed_table, structure_tables, sweep_table
from vitgp.final.structure import ADDITIVE, jaccard
from vitgp.pubfig.sources import Sources
from vitgp.pubfig.style import (
    COLOR,
    DOUBLE,
    FAMILIES,
    INK,
    INK2,
    LABEL,
    LINE,
    MARKER,
    MUTED,
    PARSIMONY_COLOR,
    PARSIMONY_MARKER,
    panel,
)

GP_KEYS = tuple(f"gp__r{r}" for r in range(5))
BASELINES = FAMILIES[:3]
MIB = 2**20
NESTED_AND_SEEDS = (
    "exp:main_protocol_A_v1",
    "exp:main_protocol_C_v1",
    "exp:main_gp_scenarioC_A_v1",
    "exp:main_gp_scenarioC_C_v1",
    "exp:seed_study_gp_scenarioC_A_v1",
    "exp:seed_study_gp_scenarioC_C_v1",
    "exp:seed_study_baselines_A_v1",
)
SWEEP = "exp:sweep_gp_scenarioC_A_v1"
EDGE = {"edgecolor": INK, "lw": 0.4}
PT = {"mec": INK, "mew": 0.4}


@dataclass
class FigureResult:
    """A drawn figure, the exact plotted data, caption facts and its source groups."""

    fig: Any
    data: dict[str, Any]
    facts: dict[str, Any]
    sources: list[str]
    transformations: list[str]
    limitations: list[str] = field(default_factory=list)


def _key(family: str) -> str:
    return f"{family}__r0"


def _c_labels(cs: Sequence[float]) -> list[str]:
    return ["0" if c == 0 else f"{c:.4f}".rstrip("0") for c in cs]


def _c_axis(ax: Any, cs: Sequence[float]) -> None:
    ax.set_xticks(range(len(cs)), _c_labels(cs))
    ax.set_xlim(-0.5, len(cs) - 0.5)
    ax.set_xlabel("Parsimoni katsayısı c")
    ax.grid(False, axis="x")


def _quartiles(values: Sequence[float]) -> tuple[float, float, float]:
    q = np.percentile(values, [25, 50, 75])
    return float(q[0]), float(q[1]), float(q[2])


def _err(low: float, mid: float, high: float) -> list[list[float]]:
    return [[mid - low], [high - mid]]


def _mark(marker: str, label: str, color: str = INK2, **kw: Any) -> Line2D:
    return Line2D([], [], ls="", marker=marker, color=color, label=label, **kw)


def _auc(unit: dict[str, Any]) -> float:
    return unit["outer"]["metrics"]["roc_auc"]


def _c(unit: dict[str, Any]) -> float:
    return unit["selected_params"]["parsimony_coefficient"]


# ------------------------------------------------------------------ figure 06
def fig06(src: Sources) -> FigureResult:
    a = src.final["protocols"]["A"]
    gp = a["gp_aggregate"]
    roc = {f: a["per_model"][_key(f)]["bootstrap_ci"]["roc_auc"] for f in BASELINES}
    gp_ci = gp["bootstrap_ci_of_seed_mean"]["roc_auc"]
    roc["gp"] = {"point": gp["roc_auc"]["mean"], "low": gp_ci["low"], "high": gp_ci["high"]}
    seeds = {k: a["per_model"][k]["bootstrap_ci"]["roc_auc"] for k in GP_KEYS}

    fig = plt.figure(figsize=(DOUBLE, 4.3), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(grid[0, 0])
    for i, f in enumerate(FAMILIES):
        ax.plot(roc[f]["point"], i, MARKER[f], color=COLOR[f], ms=5.5, **PT)
        ax.annotate(
            f"{roc[f]['point']:.4f}",
            (roc[f]["point"], i),
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=7,
        )
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xlim(0.48, 1.02)
    ax.set_ylim(3.6, -0.6)
    ax.set_yticks(range(4), [*(LABEL[f] for f in BASELINES), "GP (5 model\nortalaması)"])
    ax.set_xlabel("ROC-AUC (0.5 = rastgele)")
    panel(ax, "a", "Tam ölçek")

    ax = fig.add_subplot(grid[0, 1])
    for i, f in enumerate(BASELINES):
        r = roc[f]
        err = _err(r["low"], r["point"], r["high"])
        ax.errorbar(i, r["point"], yerr=err, fmt=MARKER[f], color=COLOR[f], ms=5, capsize=3, **PT)
    ax.set_xticks(range(3), [LABEL[f] for f in BASELINES])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("ROC-AUC")
    panel(ax, "b", "Temel modeller (yakın plan)")

    ax = fig.add_subplot(grid[0, 2])
    for i, r in enumerate(seeds.values()):
        err = _err(r["low"], r["point"], r["high"])
        ax.errorbar(i, r["point"], yerr=err, fmt="o", color=COLOR["gp"], ms=4.5, capsize=3, **PT)
    r = roc["gp"]
    err = _err(r["low"], r["point"], r["high"])
    ax.errorbar(5.4, r["point"], yerr=err, fmt="P", color=INK, ms=6, capsize=3)
    ax.axvline(4.7, color=MUTED, lw=0.6)
    ax.set_xticks([*range(5), 5.4], ["T0", "T1", "T2", "T3", "T4", "Ort."])
    ax.set_xlim(-0.5, 5.9)
    ax.set_ylabel("ROC-AUC")
    panel(ax, "c", "GP tohumları (yakın plan)")

    ax = fig.add_subplot(grid[1, :])
    metrics = {
        "accuracy": "Doğruluk",
        "f1": "F1",
        "precision": "Kesinlik",
        "recall": "Duyarlılık",
        "balanced_accuracy": "Dengeli doğruluk",
    }
    rows = []
    for i, m in enumerate(metrics):
        for j, f in enumerate(FAMILIES):
            is_gp = f == "gp"
            value = gp[m]["mean"] if is_gp else a["per_model"][_key(f)][m]
            sd = gp[m]["sd_over_seeds"] if is_gp else None
            x = i + (j - 1.5) * 0.2
            ax.bar(x, value, 0.18, color=COLOR[f], hatch="///" if is_gp else None, **EDGE)
            if sd is not None:
                ax.errorbar(x, value, yerr=sd, color=INK, capsize=2.5, lw=0.9)
            y = value + (sd or 0) + 0.012
            ax.text(x, y, f"{value:.3f}", ha="center", va="bottom", fontsize=6.3)
            rows.append({"metric": m, "model": f, "value": value, "sd_over_gp_seeds": sd})
    ax.set_xticks(range(5), list(metrics.values()))
    ax.set_ylim(0, 1.09)
    ax.set_xlim(-0.55, 4.55)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Ölçüt değeri")
    ax.grid(False, axis="x")
    panel(ax, "d", "Diğer sınıflandırma ölçütleri")
    handles = [Patch(fc=COLOR[f], ec=INK, lw=0.4, label=LABEL[f]) for f in BASELINES]
    label = "GP (5 model ort. ± SS)"
    handles.append(Patch(fc=COLOR["gp"], ec=INK, lw=0.4, hatch="///", label=label))
    ax.legend(handles=handles, ncols=4, loc="lower right", bbox_to_anchor=(1.0, 0.99))
    bounds = ("point", "low", "high")
    return FigureResult(
        fig,
        {
            "roc_auc": [
                {"model": k, **{q: r[q] for q in bounds}} for k, r in (roc | seeds).items()
            ],
            "metrics": rows,
        },
        {
            **{f"{f}_{q}": roc[f][q] for f in FAMILIES for q in bounds},
            "gp_sd": gp["roc_auc"]["sd_over_seeds"],
            "n_test": src.final["data"]["n_test"],
        },
        ["final:results"],
        ["values and 95% bootstrap intervals copied from results.json", "GP: mean over 5 models"],
        ["Bootstrap intervals cover test sampling only, not training-seed variability."],
    )


# ------------------------------------------------------------------ figure 07
FPR_GRID = np.linspace(0.0, 1.0, 1001)


def mean_roc(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Vertical average of ROC curves on :data:`FPR_GRID` (descriptive; not an ensemble)."""
    tpr = np.mean([np.interp(FPR_GRID, fpr, t) for fpr, t in curves], axis=0)
    tpr[0] = 0.0
    return tpr


def fig07(src: Sources) -> FigureResult:
    a = src.final["protocols"]["A"]
    curves = {k: roc_curve(p["label"], p["score"])[:2] for k, p in src.preds.items()}
    average = mean_roc([curves[k] for k in GP_KEYS])
    auc_of_mean_curve = float(np.trapezoid(average, FPR_GRID))
    auc = {f: a["per_model"][_key(f)]["roc_auc"] for f in BASELINES}
    gp_auc = a["gp_aggregate"]["roc_auc"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.35), layout="constrained")
    for ax in axes:
        for k in GP_KEYS:
            ax.plot(*curves[k], color=COLOR["gp"], lw=0.6, alpha=0.5)
        ax.plot(FPR_GRID, average, color=COLOR["gp"], lw=1.8)
        for f in BASELINES:
            ax.plot(*curves[_key(f)], color=COLOR[f], ls=LINE[f], lw=1.5)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=":")
        ax.set_xlabel("Yanlış pozitif oranı (YPO)")
        ax.set_ylabel("Doğru pozitif oranı (DPO)")
    axes[0].set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    axes[1].set(xlim=(0, 0.1), ylim=(0, 1.01))
    panel(axes[0], "a", "Tam aralık")
    panel(axes[1], "b", "Düşük YPO bölgesi (YPO ≤ 0.1)")
    gp_line = {"color": COLOR["gp"]}
    single = f"GP, 5 ayrı model (AUC ort. = {gp_auc['mean']:.4f})"
    handles = [
        *(
            Line2D(
                [], [], color=COLOR[f], ls=LINE[f], lw=1.5, label=f"{LABEL[f]} (AUC = {auc[f]:.4f})"
            )
            for f in BASELINES
        ),
        Line2D([], [], lw=1.8, label="GP, betimsel ortalama eğri", **gp_line),
        Line2D([], [], lw=0.6, alpha=0.6, label=single, **gp_line),
        Line2D([], [], color=MUTED, lw=0.9, ls=":", label="Rastgele sınıflandırıcı"),
    ]
    axes[0].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    at = {k: float(np.interp(0.01, *curves[k])) for k in curves}
    return FigureResult(
        fig,
        {
            "curve_vertices": [
                {"model": k, "fpr": float(x), "tpr": float(y)}
                for k in sorted(curves)
                for x, y in zip(*curves[k], strict=True)
            ],
            "gp_mean_curve": [
                {"fpr": float(x), "gp_mean_tpr": float(y)}
                for x, y in zip(FPR_GRID, average, strict=True)
            ],
            "auc": [
                *({"model": k, "roc_auc": a["per_model"][k]["roc_auc"]} for k in sorted(curves)),
                {"model": "gp_mean_of_individual_auc", "roc_auc": gp_auc["mean"]},
                {"model": "gp_auc_of_mean_curve", "roc_auc": auc_of_mean_curve},
            ],
        },
        {
            **{f"auc_{f}": auc[f] for f in auc},
            "gp_mean": gp_auc["mean"],
            "gp_min": gp_auc["min"],
            "gp_max": gp_auc["max"],
            "auc_of_mean_curve": auc_of_mean_curve,
            **{f"tpr01_{f}": at[_key(f)] for f in BASELINES},
            "tpr01_gp": st.mean(at[k] for k in GP_KEYS),
        },
        ["final:predictions", "final:results"],
        [
            "ROC vertices from stored scores (sklearn roc_curve); AUC equals results.json",
            "GP mean curve: vertical averaging of TPR on 1001 equally spaced FPR values",
        ],
        ["The GP mean curve is descriptive; it is not the ROC curve of a fitted classifier."],
    )


# ------------------------------------------------------------------ figure 08
def _draw_matrix(ax: Any, norm: np.ndarray, counts: np.ndarray | None, size: float) -> Any:
    image = ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            text = f"%{100 * norm[i, j]:.1f}"
            if counts is not None:
                text = f"{counts[i, j]:.0f}\n({text})"
            color = "white" if norm[i, j] > 0.5 else INK
            ax.text(j, i, text, ha="center", va="center", fontsize=size, color=color)
    ax.set_xticks([0, 1], ["REAL", "FAKE"])
    ax.set_yticks([0, 1], ["REAL", "FAKE"], rotation=90, va="center")
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def fig08(src: Sources) -> FigureResult:
    models = src.final["protocols"]["A"]["per_model"]

    def matrix(k: str) -> np.ndarray:
        m = models[k]["confusion_matrix"]
        return np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)

    fig = plt.figure(figsize=(DOUBLE, 3.75), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.12, 1])
    upper, lower = top.subplots(1, 4), bottom.subplots(1, 5)
    image = None
    for i, f in enumerate(BASELINES):
        counts = matrix(_key(f))
        norm = counts / counts.sum(axis=1, keepdims=True)
        image = _draw_matrix(upper[i], norm, counts, 7.5)
        panel(upper[i], "abc"[i], LABEL[f])
    norms = []
    for r, k in enumerate(GP_KEYS):
        counts = matrix(k)
        norms.append(counts / counts.sum(axis=1, keepdims=True))
        _draw_matrix(lower[r], norms[-1], counts, 7)
        panel(lower[r], "efghi"[r], f"GP, tohum T{r}")
    mean = np.mean(norms, axis=0)
    _draw_matrix(upper[3], mean, None, 7.5)
    panel(upper[3], "d", "GP, 5 model ort. (%)")
    for part, first in ((top, upper[0]), (bottom, lower[0])):
        first.set_ylabel("Gerçek sınıf")
        part.supxlabel("Tahmin edilen sınıf", fontsize=7.5)
    bar = top.colorbar(image, ax=upper, shrink=0.85, pad=0.01)
    bar.set_label("Satır oranı")
    bar.outline.set_visible(False)
    keys = [*(_key(f) for f in BASELINES), *GP_KEYS]
    return FigureResult(
        fig,
        {
            "counts": [{"model": k, **models[k]["confusion_matrix"]} for k in keys],
            "gp_mean_row_normalised": [
                {"true": t, "pred_REAL": float(mean[i, 0]), "pred_FAKE": float(mean[i, 1])}
                for i, t in enumerate(("REAL", "FAKE"))
            ],
        },
        {"gp_tnr": 100 * float(mean[0, 0]), "gp_tpr": 100 * float(mean[1, 1])},
        ["final:results"],
        ["counts from results.json; rows normalised by the true-class total (10,000 each)"],
        ["Panel d averages row-normalised matrices; it is not the matrix of one classifier."],
    )


# ------------------------------------------------------------------ figure 09
def pareto_front(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated (nodes, auc) points: none other is as small and at least as accurate."""
    keep = {
        (n, a)
        for n, a in points
        if not any(n2 <= n and a2 >= a and (n2, a2) != (n, a) for n2, a2 in points)
    }
    return sorted(keep)


def _median_iqr(ax: Any, x: float, values: Sequence[float], **kw: Any) -> dict[str, float]:
    q1, q2, q3 = _quartiles(values)
    ax.errorbar(x, q2, yerr=_err(q1, q2, q3), capsize=2.5, **kw)
    return {"n_programs": len(values), "q1": q1, "median": q2, "q3": q3}


def fig09(src: Sources) -> FigureResult:
    units, rows = sweep_table(src.R)
    programs = [p for p in structure_tables(src.R)[0] if p["group"] == "A-sweep"]
    cs = [r["parsimony"] for r in rows]
    by_c = {c: [u for u in units if u["parsimony"] == c] for c in cs}
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 5.0), layout="constrained")
    run = {"ls": "", "mew": 0, "alpha": 0.8}
    ax = axes[0, 0]
    for i, c in enumerate(cs):
        style = {"marker": PARSIMONY_MARKER[i], "color": PARSIMONY_COLOR[i], **run}
        means = []
        for k in range(5):
            y = [u["roc_auc"] for u in by_c[c] if u["fold"] == k]
            ax.plot([i - 0.28 + 0.12 * k] * len(y), y, ms=2.4, **style)
            means.append(st.mean(y))
        ax.plot(i - 0.28 + 0.12 * np.arange(5), means, "_", color=INK2, ms=6, mew=1.1)
        summary = {"fmt": "o", "color": INK, "ms": 4, "capsize": 2.5}
        ax.errorbar(i + 0.34, st.mean(means), yerr=st.stdev(means), **summary)
    ax.set_ylabel("Dış kat ROC-AUC")
    _c_axis(ax, cs)
    ax.legend(
        handles=[
            _mark("o", "tek koşu (kat × tohum)", PARSIMONY_COLOR[1], ms=2.8),
            _mark("_", "kat ortalaması (5 tohum)", ms=6),
            Line2D([], [], marker="o", ms=4, color=INK, label="5 kat ort. ± SS"),
        ],
        loc="lower left",
    )
    panel(ax, "a", "Parsimoni ve ROC-AUC")

    ax = axes[0, 1]
    for i, c in enumerate(cs):
        nodes = [u["nodes"] for u in by_c[c]]
        x = i - 0.12 + np.linspace(-0.16, 0.16, len(nodes))
        ax.plot(x, nodes, PARSIMONY_MARKER[i], color=PARSIMONY_COLOR[i], ms=2.4, **run)
        q = _median_iqr(ax, i + 0.2, nodes, fmt="o", color=INK, ms=4)
        where = {"xytext": (5, 0), "textcoords": "offset points", "va": "center"}
        ax.annotate(f"{q['median']:.0f}", (i + 0.2, q["median"]), fontsize=7, **where)
    ax.set_ylim(0, None)
    ax.set_ylabel("Program uzunluğu (düğüm)")
    _c_axis(ax, cs)
    panel(ax, "b", "Parsimoni ve program boyutu (medyan, ÇAA)")

    ax = axes[1, 0]
    front = pareto_front([(u["nodes"], u["roc_auc"]) for u in units])
    ax.step([p[0] for p in front], [p[1] for p in front], where="post", color=INK2, lw=0.9)
    handles = []
    for i, c in enumerate(cs):
        style = {"marker": PARSIMONY_MARKER[i], "color": PARSIMONY_COLOR[i]}
        x, y = [u["nodes"] for u in by_c[c]], [u["roc_auc"] for u in by_c[c]]
        ax.plot(x, y, ms=3, **style, **run)
        r = rows[i]
        ax.plot(r["nodes_median"], r["roc_auc_fold_mean"], ms=8, mec=INK, mew=1.1, **style)
        handles.append(Line2D([], [], ls="", ms=4, label=f"c = {_c_labels(cs)[i]}", **style))
    handles.append(_mark("o", "grup özeti", ms=6, mfc="white", mec=INK, mew=1.1))
    front_label = "tek koşuların\nPareto sınırı"
    handles.append(Line2D([], [], color=INK2, lw=0.9, label=front_label))
    ax.legend(handles=handles, loc="lower right")
    ax.set_xlim(0, None)
    ax.set_xlabel("Program uzunluğu (düğüm)")
    ax.set_ylabel("Dış kat ROC-AUC")
    panel(ax, "c", "Doğruluk–karmaşıklık ödünleşimi")

    ax = axes[1, 1]
    series = [
        ("depth", "Ağaç derinliği", "o", INK),
        ("distinct_features", "Farklı koordinat (sözdizimsel)", "s", COLOR["linear_svm"]),
        ("effective_features", "Etkin koordinat (doğrusal programlar)", "^", COLOR["gp"]),
    ]
    detail = []
    for j, (name, label, marker, color) in enumerate(series):
        for i, c in enumerate(cs):
            vals = [p[name] for p in programs if p["parsimony"] == c and p[name] is not None]
            style = {"fmt": marker, "color": color, "ms": 4.5, "label": label if i == 0 else None}
            q = _median_iqr(ax, i + (j - 1) * 0.2, vals, **style)
            detail.append({"parsimony": c, "quantity": name, **q})
    ax.set_ylim(0, 46)
    ax.set_ylabel("Düzey / koordinat sayısı")
    _c_axis(ax, cs)
    ax.legend(loc="upper right")
    panel(ax, "d", "Derinlik ve koordinat kullanımı (medyan, ÇAA)")
    on_front = set(front)
    return FigureResult(
        fig,
        {
            "units": [
                {**u, "non_dominated": (u["nodes"], u["roc_auc"]) in on_front} for u in units
            ],
            "group_summary": rows,
            "depth_and_features": detail,
        },
        {
            "n_front": len(front),
            **{f"auc{i}": r["roc_auc_fold_mean"] for i, r in enumerate(rows)},
            **{f"nodes{i}": r["nodes_median"] for i, r in enumerate(rows)},
            "all_groups_non_dominated": all(r["pareto_non_dominated"] for r in rows),
        },
        [SWEEP],
        [
            "ROC-AUC: mean over 5 seeds within each fold, then mean ± SD of the 5 fold means",
            "nodes, depth, features: median and quartiles (linear interpolation) over 25 runs",
            "effective features: exact symbolic simplification, exactly linear programs only",
        ],
        ["Runs from different folds use different validation sets; the front is descriptive."],
    )


# ------------------------------------------------------------------ figure 10
def fig10(src: Sources) -> FigureResult:
    by_c: dict[float, list[list[dict[str, Any]]]] = defaultdict(list)
    for uid in sorted(src.R["sweep"]):
        unit = src.R["sweep"][uid]
        by_c[_c(unit)].append(unit["outer"]["diagnostics"]["history"])
    cs = sorted(by_c)
    generations = [h["generation"] for h in by_c[cs[0]][0]]
    if any([h["generation"] for h in run] != generations for runs in by_c.values() for run in runs):
        raise ValueError("generation axes differ between runs")
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.5), layout="constrained")
    names = {
        "best_raw_fitness": (axes[0, 0], "a", "En iyi ham uygunluk", "Log-kayıp"),
        "mean_raw_fitness": (axes[0, 1], "b", "Ort. ham uygunluk", "Log-kayıp (log ölçek)"),
        "mean_length": (axes[0, 2], "c", "Ort. program uzunluğu", "Düğüm"),
        "best_length": (axes[1, 0], "d", "En iyi programın uzunluğu", "Düğüm"),
    }
    rows, median = [], {}
    for name, (ax, letter, title, ylabel) in names.items():
        for i, c in enumerate(cs):
            values = np.array([[h[name] for h in run] for run in by_c[c]], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite history values: {name}")
            q1, q2, q3 = np.percentile(values, [25, 50, 75], axis=0)
            median[name, c] = q2
            color, marker = PARSIMONY_COLOR[i], PARSIMONY_MARKER[i]
            ax.fill_between(generations, q1, q3, color=color, alpha=0.18, lw=0)
            ax.plot(generations, q2, color=color, marker=marker, markevery=(i, 6), ms=3.2, lw=1.3)
            rows += [
                {"parsimony": c, "quantity": name, "generation": g, "q1": x, "median": y, "q3": z}
                for g, x, y, z in zip(
                    generations, q1.tolist(), q2.tolist(), q3.tolist(), strict=True
                )
            ]
        ax.set_xlabel("Nesil")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 31)
        panel(ax, letter, title)
    ticks = [0.6, 0.8, 1.0, 1.4, 2.0]
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axes[0, 1].minorticks_off()
    ax = axes[1, 1]
    for i, c in enumerate(cs):
        x, y = median["mean_length", c], median["best_raw_fitness", c]
        color, marker = PARSIMONY_COLOR[i], PARSIMONY_MARKER[i]
        ax.plot(x, y, color=color, lw=1.2)
        for g in (10, 20, 30):
            ax.plot(x[g - 1], y[g - 1], marker, color=color, ms=2 + g / 7, **PT)
    ax.set_xlabel("Ort. program uzunluğu (medyan)")
    ax.set_ylabel("En iyi ham log-kayıp (medyan)")
    panel(ax, "e", "Büyüme–uygunluk yörüngesi")
    ax = axes[1, 2]
    late = []
    for i, c in enumerate(cs):
        drop = [run[24]["best_raw_fitness"] - run[29]["best_raw_fitness"] for run in by_c[c]]
        late += [{"parsimony": c, "improvement_gen25_to_30": d} for d in drop]
        x = i + np.linspace(-0.2, 0.2, len(drop))
        ax.plot(x, drop, PARSIMONY_MARKER[i], color=PARSIMONY_COLOR[i], ms=2.6, mew=0)
        ax.plot([i - 0.28, i + 0.28], [st.median(drop)] * 2, color=INK, lw=1.3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("Log-kayıp azalması")
    _c_axis(ax, cs)
    panel(ax, "f", "25. nesilden 30. nesle iyileşme")
    handles = [
        Line2D(
            [], [], color=PARSIMONY_COLOR[i], marker=PARSIMONY_MARKER[i], ms=3.5, label=f"c = {lab}"
        )
        for i, lab in enumerate(_c_labels(cs))
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    drops = {c: [r["improvement_gen25_to_30"] for r in late if r["parsimony"] == c] for c in cs}
    return FigureResult(
        fig,
        {"history_quartiles": rows, "late_improvement": late},
        {
            "late_positive": sum(d > 0 for v in drops.values() for d in v),
            "late_median0": st.median(drops[cs[0]]),
            **{f"start{i}": float(median["best_raw_fitness", c][0]) for i, c in enumerate(cs)},
            **{f"best{i}": float(median["best_raw_fitness", c][-1]) for i, c in enumerate(cs)},
            **{f"len{i}": float(median["mean_length", c][-1]) for i, c in enumerate(cs)},
        },
        [SWEEP],
        [
            "all 30 recorded generations of all 100 runs; median and quartiles per generation",
            "fitness is raw training log loss (without the parsimony penalty)",
        ],
        ["Bands describe 25 fold x seed runs that are not independent; no smoothing is applied."],
    )


# ------------------------------------------------------------------ figure 11
def _gp_runs(src: Sources, proto: str) -> dict[int, list[dict[str, Any]]]:
    first, rest = src.R[f"{proto}_gp"], src.R[f"seed_{proto}_gp"]
    return {
        k: [first[f"gp__f{k}__r0__nall"], *(rest[f"gp__f{k}__r{r}__nall"] for r in range(1, 5))]
        for k in range(5)
    }


def _baseline_runs(src: Sources, fam: str) -> dict[int, list[dict[str, Any]]]:
    first, rest = src.R["A_base"], src.R["seed_A_base"]
    return {
        k: [first[f"{fam}__f{k}__r0__nall"]]
        + [rest[f"{fam}__f{k}__r{r}__nall"] for r in range(1, 5)]
        for k in range(5)
    }


def fig11(src: Sources) -> FigureResult:
    groups = [
        ("gp", "A", _gp_runs(src, "A")),
        ("gp", "C", _gp_runs(src, "C")),
        ("mlp", "A", _baseline_runs(src, "mlp")),
        ("rf", "A", _baseline_runs(src, "rf")),
    ]
    names = [f"{LABEL[f]}\n({p})" for f, p, _ in groups]
    summary = {(r["family"], r["protocol"]): r for r in seed_table(src.R)}
    fig = plt.figure(figsize=(DOUBLE, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    observations = []
    ax = fig.add_subplot(grid[0, 0])
    for i, (fam, proto, folds) in enumerate(groups):
        dev = [_auc(u) - st.mean(_auc(v) for v in us) for us in folds.values() for u in us]
        x = i + np.linspace(-0.25, 0.25, len(dev))
        ax.plot(x, dev, MARKER[fam], color=COLOR[fam], ms=2.8, mew=0)
        for k, us in folds.items():
            for u in us:
                row = {"family": fam, "protocol": proto, "fold": k}
                observations.append({**row, "repetition": u["repetition"], "roc_auc": _auc(u)})
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks(range(4), names)
    ax.grid(False, axis="x")
    ax.set_ylabel("ROC-AUC − kat ortalaması")
    panel(ax, "a", "Kat içi tohum sapmaları")

    ax = fig.add_subplot(grid[0, 1])
    for i, (fam, proto, _) in enumerate(groups):
        r = summary[fam, proto]
        within, between = r["within_fold_seed_sd_mean"], r["between_fold_sd_of_seed_means"]
        ax.plot(i - 0.12, within, MARKER[fam], color=COLOR[fam], ms=5, **PT)
        ax.plot(i + 0.12, between, MARKER[fam], color="white", ms=5, mec=COLOR[fam], mew=1.2)
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 5e-2)
    ax.set_xticks(range(4), names)
    ax.grid(False, axis="x")
    ax.set_ylabel("ROC-AUC SS (log ölçek)")
    ax.legend(
        handles=[
            _mark("o", "kat içi (tohum)"),
            _mark("o", "katlar arası", mfc="white", mec=INK2, mew=1.2),
        ],
        loc="lower left",
    )
    panel(ax, "b", "Kat içi ve katlar arası SS")

    ax = fig.add_subplot(grid[0, 2])
    a = src.final["protocols"]["A"]
    for i, k in enumerate(GP_KEYS):
        r = a["per_model"][k]["bootstrap_ci"]["roc_auc"]
        err = _err(r["low"], r["point"], r["high"])
        ax.errorbar(i, r["point"], yerr=err, fmt="o", color=COLOR["gp"], ms=4.5, capsize=3, **PT)
        where = {"xytext": (0, 3), "textcoords": "offset points", "ha": "center"}
        ax.annotate(f"{r['point']:.4f}", (i, r["high"]), fontsize=6.5, **where)
    test = a["gp_aggregate"]["roc_auc"]
    ax.axhline(test["mean"], color=INK, lw=0.9, ls="--")
    ax.set_xticks(range(5), [f"T{r}" for r in range(5)])
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(0.782, 0.872)
    ax.set_xlabel("Son eğitim tohumu")
    ax.set_ylabel("Test ROC-AUC")
    panel(ax, "c", "Resmî test: beş GP modeli")

    ax = fig.add_subplot(grid[1, 0])
    look = (("A", "o", COLOR["gp"]), ("C", "D", "#7a7a7a"))
    for j, (_, marker, color) in enumerate(look):
        for k, us in groups[j][2].items():
            x = k + (j - 0.5) * 0.34
            ax.plot([x] * 5, [_auc(u) for u in us], marker, color=color, ms=2.8, mew=0)
            ax.plot([x - 0.12, x + 0.12], [st.mean(_auc(u) for u in us)] * 2, color=INK, lw=1.2)
    ax.set_xticks(range(5), [str(k) for k in range(5)])
    ax.set_xlabel("Dış kat (protokoller arasında eşleşmez)")
    ax.set_ylabel("Dış kat ROC-AUC")
    ax.set_ylim(0.765, 0.875)
    ax.grid(False, axis="x")
    handles = [_mark(m, f"Protokol {p}", col, ms=3.5) for p, m, col in look]
    ax.legend(handles=handles, loc="lower right", ncols=2, columnspacing=1.0)
    panel(ax, "d", "GP: kat ve tohum bazında")

    ax = fig.add_subplot(grid[1, 1])
    sets = [set(u["outer"]["diagnostics"]["feature_indices"]) for u in groups[0][2][0]]
    heat = np.array([[jaccard(x, y) for y in sets] for x in sets])
    shown = np.ma.masked_where(np.eye(5, dtype=bool), heat)
    image = ax.imshow(shown, cmap="Blues", vmin=0, vmax=0.2)
    for i in range(5):
        for j in range(5):
            text = f"n={len(sets[i])}" if i == j else f"{heat[i, j]:.2f}"
            color = "white" if i != j and heat[i, j] > 0.12 else INK
            ax.text(j, i, text, ha="center", va="center", fontsize=6.6, color=color)
    ax.set_xticks(range(5), [f"T{r}" for r in range(5)])
    ax.set_yticks(range(5), [f"T{r}" for r in range(5)])
    ax.grid(False)
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, shrink=0.8, pad=0.02).set_label("Jaccard benzerliği")
    panel(ax, "e", "Koordinat örtüşmesi (kat 0)")

    ax = fig.add_subplot(grid[1, 2])
    units = [src.R["sweep"][k] for k in sorted(src.R["sweep"])]
    cs = sorted({_c(u) for u in units})
    pairs, means = [], []
    for i, c in enumerate(cs):
        values = []
        for k in range(5):
            s = [
                set(u["outer"]["diagnostics"]["feature_indices"])
                for u in units
                if u["outer_fold"] == k and _c(u) == c
            ]
            values += [jaccard(s[x], s[y]) for x in range(len(s)) for y in range(x + 1, len(s))]
        pairs += [{"parsimony": c, "jaccard": v} for v in values]
        means.append(st.mean(values))
        x = i + np.linspace(-0.25, 0.25, len(values))
        style = {"color": PARSIMONY_COLOR[i], "ms": 2.2, "mew": 0, "alpha": 0.8}
        ax.plot(x, sorted(values), PARSIMONY_MARKER[i], **style)
        ax.plot([i - 0.3, i + 0.3], [means[-1]] * 2, color=INK, lw=1.3)
    ax.set_ylabel("Jaccard benzerliği")
    ax.set_ylim(-0.02, None)
    _c_axis(ax, cs)
    panel(ax, "f", "Tohum çiftleri arası örtüşme")
    within = {f"{f}{p}_within": r["within_fold_seed_sd_mean"] for (f, p), r in summary.items()}
    between = {
        f"{f}{p}_between": r["between_fold_sd_of_seed_means"] for (f, p), r in summary.items()
    }
    return FigureResult(
        fig,
        {
            "observations": observations,
            "summary": list(summary.values()),
            "jaccard_pairs": pairs,
            "jaccard_matrix_A_fold0": [
                {"seed": f"T{i}", **{f"T{j}": float(heat[i, j]) for j in range(5)}}
                for i in range(5)
            ],
            "final_seeds": [
                {"seed": f"T{i}", "roc_auc": a["per_model"][k]["roc_auc"]}
                for i, k in enumerate(GP_KEYS)
            ],
        },
        {
            **within,
            **between,
            "test_mean": test["mean"],
            "test_sd": test["sd_over_seeds"],
            "jac_lo": min(means),
            "jac_hi": max(means),
        },
        [
            "exp:main_protocol_A_v1",
            "exp:main_gp_scenarioC_A_v1",
            "exp:main_gp_scenarioC_C_v1",
            "exp:seed_study_gp_scenarioC_A_v1",
            "exp:seed_study_gp_scenarioC_C_v1",
            "exp:seed_study_baselines_A_v1",
            SWEEP,
            "final:results",
        ],
        [
            "deviation = run - mean of the 5 seeds of the same fold",
            "within-fold SD averaged over folds; between-fold SD computed on fold means",
            "Jaccard similarity of syntactic coordinate sets, pairs of seeds within a fold",
        ],
        ["Seeds share training data and are not independent data sets; SDs use n = 5."],
    )


# ------------------------------------------------------------------ figure 12
def fig12(src: Sources) -> FigureResult:
    programs, summary, coefficients = structure_tables(src.R)
    rows = [r for r in summary if r["group"] == "A-sweep"]
    programs = [p for p in programs if p["group"] == "A-sweep"]
    cs = [r["parsimony"] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.7), layout="constrained")
    small = {"ha": "center", "va": "bottom", "fontsize": 7}
    ax = axes[0, 0]
    for i, r in enumerate(rows):
        lin, non = r["exactly_linear"], r["programs"] - r["exactly_linear"]
        ax.bar(i, lin, 0.62, color=PARSIMONY_COLOR[i], **EDGE)
        ax.bar(i, non, 0.62, bottom=lin, color="white", hatch="////", **EDGE)
        ax.text(i, r["programs"] + 0.5, f"{lin}/{r['programs']}", **small)
    ax.set_ylim(0, 37)
    ax.set_yticks(range(0, 26, 5))
    ax.set_ylabel("Program sayısı")
    ax.legend(
        handles=[
            Patch(fc=PARSIMONY_COLOR[1], ec=INK, lw=0.4, label="tam doğrusal skor"),
            Patch(fc="white", ec=INK, lw=0.4, hatch="////", label="doğrusal değil"),
        ],
        loc="upper left",
    )
    _c_axis(ax, cs)
    panel(ax, "a", "Skor ifadesinin doğrusallığı")

    ax = axes[0, 1]
    shades = {
        "add": ("#4a4a4a", "toplama"),
        "sub": ("#8f8f8f", "çıkarma"),
        "neg": ("#d0d0d0", "işaret değiştirme"),
    }
    base = np.zeros(len(cs))
    for op in ADDITIVE:
        share = np.array([100 * r[f"share_{op}"] for r in rows])
        color, label = shades[op]
        ax.bar(range(len(cs)), share, 0.62, bottom=base, color=color, label=label, **EDGE)
        base = base + share
    label = "çarpma/bölme/mutlak değer"
    rest = {"color": "white", "hatch": "xxxxxx", "label": label, **EDGE}
    ax.bar(range(len(cs)), 100 - base, 0.62, bottom=base, **rest)
    for i, r in enumerate(rows):
        ax.text(i, 101, f"%{100 * r['share_additive']:.1f}", **small)
    ax.set_ylim(0, 160)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Operatör payı (%)")
    ax.legend(loc="upper left", labelspacing=0.25)
    _c_axis(ax, cs)
    panel(ax, "b", "Operatör bileşimi")

    ax = axes[0, 2]
    counts = [r["programs_with_nonlinear_ops"] for r in rows]
    ax.bar(range(len(cs)), counts, 0.75, color="#f0c4b4", label="en az biri", **EDGE)
    for op, marker, dx, label in (
        ("mul", "s", -0.2, "çarpma"),
        ("div", "^", 0.0, "bölme"),
        ("abs", "D", 0.2, "mutlak değer"),
    ):
        n = [sum(p[f"op_{op}"] > 0 for p in programs if p["parsimony"] == c) for c in cs]
        ax.plot(np.arange(len(cs)) + dx, n, marker, color=INK2, ms=4.5, label=label)
    for i, n in enumerate(counts):
        ax.text(i, n + 0.35, str(n), **small)
    ax.set_ylim(-0.5, 16)
    ax.set_ylabel("Program sayısı (25 içinde)")
    ax.legend(loc="upper right")
    _c_axis(ax, cs)
    panel(ax, "c", "Doğrusal olmayan operatör")

    ax = axes[1, 0]
    feature_rows = []
    kinds = (
        ("distinct_features", "sözdizimsel (25 program)", "s", "white"),
        ("effective_features", "etkin (doğrusal programlar)", "^", INK),
    )
    for j, (name, label, marker, fill) in enumerate(kinds):
        for i, c in enumerate(cs):
            vals = [p[name] for p in programs if p["parsimony"] == c and p[name] is not None]
            style = {"fmt": marker, "color": INK, "mfc": fill, "ms": 5}
            x = i + (j - 0.5) * 0.3
            q = _median_iqr(ax, x, vals, label=label if i == 0 else None, **style)
            feature_rows.append({"parsimony": c, "quantity": name, **q})
    ax.set_ylim(0, 46)
    ax.set_ylabel("Koordinat sayısı")
    ax.legend(loc="upper right")
    _c_axis(ax, cs)
    panel(ax, "d", "Koordinat sayısı (medyan, ÇAA)")

    ax = axes[1, 1]
    coef_rows = []
    largest = max(max(coefficients[f"A-sweep:{c}"]) for c in cs)
    values = range(1, largest + 1)
    for i, c in enumerate(cs):
        dist = coefficients[f"A-sweep:{c}"]
        total = sum(dist.values())
        share = [100 * dist.get(v, 0) / total for v in values]
        style = {"color": PARSIMONY_COLOR[i], "marker": PARSIMONY_MARKER[i], "ms": 3.5}
        ax.plot(values, share, label=f"c = {_c_labels(cs)[i]} (n = {total})", **style)
        coef_rows += [
            {"parsimony": c, "abs_coefficient": v, "count": dist.get(v, 0)} for v in values
        ]
    ax.set_xticks(values)
    ax.set_xlabel("Sıfır olmayan katsayının mutlak değeri")
    ax.set_ylabel("Katsayı payı (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right")
    panel(ax, "e", "Tamsayı katsayı dağılımı")

    ax = axes[1, 2]
    usage = []
    for i, c in enumerate(cs):
        freq = Counter(
            f
            for u in src.R["sweep"].values()
            if _c(u) == c
            for f in u["outer"]["diagnostics"]["feature_indices"]
        )
        once = sum(v == 1 for v in freq.values())
        color = PARSIMONY_COLOR[i]
        ax.bar(i, len(freq) - once, 0.62, color=color, **EDGE)
        ax.bar(i, once, 0.62, bottom=len(freq) - once, color="white", hatch="....", **EDGE)
        ax.text(i, len(freq) + 8, str(len(freq)), **small)
        most = max(freq.values())
        row = {"parsimony": c, "distinct": len(freq), "used_once": once, "max_programs": most}
        usage.append(row)
    ax.axhline(768, color=MUTED, lw=0.9, ls="--")
    ax.text(3.45, 752, "toplam 768 koordinat", ha="right", va="top", fontsize=6.8, color=INK2)
    ax.set_ylim(0, 800)
    ax.set_ylabel("Kullanılan farklı koordinat")
    ax.legend(
        handles=[
            Patch(fc="white", ec=INK, lw=0.4, hatch="....", label="tek programda"),
            Patch(fc=PARSIMONY_COLOR[1], ec=INK, lw=0.4, label="en az 2 programda"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 0.9),
    )
    _c_axis(ax, cs)
    panel(ax, "f", "25 programda koordinat kullanımı")
    return FigureResult(
        fig,
        {
            "summary": rows,
            "features": feature_rows,
            "coefficients": coef_rows,
            "coordinate_usage": usage,
            "programs": programs,
        },
        {
            **{f"lin{i}": r["exactly_linear"] for i, r in enumerate(rows)},
            **{f"add{i}": 100 * r["share_additive"] for i, r in enumerate(rows)},
            **{f"used{i}": r["distinct"] for i, r in enumerate(usage)},
            **{f"eff{i}": r["effective_features_median"] for i, r in enumerate(rows)},
            "constants": sum(r["constants_total"] for r in rows),
            "coef_max": largest,
        },
        [SWEEP],
        [
            "exact symbolic simplification under gplearn 0.4.3 semantics (protected division)",
            "operator shares pooled over the 25 programs of each coefficient",
            "coefficients and effective coordinates: exactly linear programs only",
        ],
        [
            "Linearity concerns the score; the probability is sigmoid(score).",
            "Coordinates have no established visual meaning.",
        ],
    )


# ------------------------------------------------------------------ figure 13
DIFF_LIMIT = 0.035


def _diff_axis(ax: Any, names: Sequence[str], xlabel: str) -> None:
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlim(-DIFF_LIMIT, DIFF_LIMIT)
    ax.set_xlabel(xlabel)
    ax.grid(False, axis="y")


def _diff_row(ax: Any, y: int, family: str, diff: float, half: float) -> None:
    ax.barh(y, 2 * half, 0.55, left=-half, color="#e6e6e6", edgecolor=MUTED, lw=0.4)
    ax.plot(diff, y, MARKER[family], color=COLOR[family], ms=4.8, **PT)
    ax.text(
        DIFF_LIMIT * 0.98, y, f"{diff:+.4f}".replace("-", "−"), ha="right", va="center", fontsize=7
    )


def fig13(src: Sources) -> FigureResult:
    d = src.duplicates
    _, cv, _ = cv_tables(src.R)
    seeds = {(r["family"], r["protocol"]): r for r in seed_table(src.R)}
    auc = {
        (r["family"], r["protocol"]): (r["roc_auc_mean"], r["roc_auc_sd"])
        for r in cv
        if r["aggregate"] == "5-fold"
    }
    a, b = (src.final["protocols"][p]["per_model"] for p in "AB")
    keys = [*(_key(f) for f in BASELINES), *GP_KEYS]
    names = [*(LABEL[f] for f in BASELINES), *(f"GP T{r}" for r in range(5))]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 4.5), layout="constrained")
    ax = axes[0, 0]
    bars = [
        ("Eğitim: kopyası\nolan görüntü", d["images"], d["n_train"]),
        ("Eğitim: tam\nkopya çifti", d["groups"], None),
        ("Protokol A'da farklı\nkatlara düşen çift", d["groups_spanning_A_folds"], None),
        ("Test: eğitimde tam\nkopyası olan", d["test_overlap"], d["n_test"]),
    ]
    for i, (_, n, total) in enumerate(bars):
        ax.barh(i, n, 0.6, color="#b9c7d8" if i < 3 else "#e8b7a5", **EDGE)
        share = f" (%{100 * n / total:.2f})" if total else ""
        ax.text(n + 25, i, f"{n}{share}", va="center", fontsize=7)
    ax.set_yticks(range(4), [x[0] for x in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 2700)
    ax.set_xlabel("Adet")
    ax.grid(False, axis="y")
    panel(ax, "a", "Tam kopya istatistikleri")

    ax = axes[0, 1]
    entries = [
        (
            f,
            LABEL[f] + (" (T0)" if f == "gp" else ""),
            auc[f, "C"][0] - auc[f, "A"][0],
            auc[f, "A"][1],
        )
        for f in FAMILIES
    ]
    gp_a, gp_c = seeds["gp", "A"], seeds["gp", "C"]
    diff5 = gp_c["seed_mean_roc_auc"] - gp_a["seed_mean_roc_auc"]
    entries.append(("gp", "GP (5 tohum)", diff5, gp_a["between_fold_sd_of_seed_means"]))
    for i, (f, _, diff, sd) in enumerate(entries):
        _diff_row(ax, i, f, diff, sd)
    _diff_axis(ax, [e[1] for e in entries], "Ortalama CV ROC-AUC farkı (C − A)")
    panel(ax, "b", "Kopya grubu farkındalıklı CV")

    ax = axes[1, 0]
    test_rows = []
    for i, k in enumerate(keys):
        diff = b[k]["roc_auc"] - a[k]["roc_auc"]
        ci = a[k]["bootstrap_ci"]["roc_auc"]
        half = (ci["high"] - ci["low"]) / 2
        _diff_row(ax, i, k.split("__")[0], diff, half)
        row = {"model": k, "roc_auc_A": a[k]["roc_auc"], "roc_auc_B": b[k]["roc_auc"]}
        test_rows.append({**row, "difference": diff, "half_width_ci_A": half})
    _diff_axis(ax, names, "Test ROC-AUC farkı (B − A)")
    panel(ax, "c", "378 örtüşen görüntünün çıkarılması")

    ax = axes[1, 1]
    errors = []
    for i, k in enumerate(keys):
        p = src.preds[k]
        mask = p["excluded"] == 1
        wrong, n = int((p["pred"][mask] != p["label"][mask]).sum()), int(mask.sum())
        other = (p["label"] == 1) & ~mask
        rest = 100 * float((p["pred"][other] != 1).mean())
        row = {"model": k, "misclassified_overlaps": wrong, "n_overlaps": n}
        errors.append({**row, "error_rate_other_fake_pct": rest, "n_other_fake": int(other.sum())})
        ax.barh(i, 100 * wrong / n, 0.6, color=COLOR[k.split("__")[0]], **EDGE)
        ax.plot(rest, i, "|", color=INK, ms=9, mew=1.6)
        ax.text(max(100 * wrong / n, rest) + 1, i, f"{wrong}/{n}", va="center", fontsize=7)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.set_xlabel("Hata oranı (%)")
    ax.grid(False, axis="y")
    other_label = f"diğer {errors[0]['n_other_fake']} FAKE"
    ax.legend(
        handles=[
            Patch(fc="#bbbbbb", ec=INK, lw=0.4, label=f"örtüşen {errors[0]['n_overlaps']} FAKE"),
            _mark("|", other_label, INK, ms=9, mew=1.6),
        ],
        loc="upper right",
    )
    panel(ax, "d", "Örtüşen görüntülerdeki hatalar")
    by = {e["model"]: e["misclassified_overlaps"] for e in errors}
    diffs = {r["model"]: r["difference"] for r in test_rows}
    return FigureResult(
        fig,
        {
            "duplicates": [{"quantity": k, "value": v} for k, v in d.items() if isinstance(v, int)],
            "cv_C_minus_A": [
                {"model": e[1], "difference": e[2], "fold_sd_A": e[3]} for e in entries
            ],
            "test_B_minus_A": test_rows,
            "overlap_errors": errors,
        },
        {
            **{k: d[k] for k in ("groups", "images", "groups_spanning_A_folds", "test_overlap")},
            **{f"ca_{e[0]}": e[2] for e in entries[:4]},
            "ca_gp5": diff5,
            **{f"ba_{f}": diffs[_key(f)] for f in BASELINES},
            "ba_gp_min": min(diffs[k] for k in GP_KEYS),
            "ba_gp_max": max(diffs[k] for k in GP_KEYS),
            **{f"err_{f}": by[_key(f)] for f in BASELINES},
            "err_gp_min": min(by[k] for k in GP_KEYS),
            "err_gp_max": max(by[k] for k in GP_KEYS),
        },
        [
            "data:train_index",
            "data:folds",
            "data:integrity",
            "final:results",
            "final:predictions",
            *NESTED_AND_SEEDS,
        ],
        [
            "C - A: difference of 5-fold means (folds are not paired between protocols)",
            "B - A: same stored predictions re-scored without the 378 overlapping images",
            "overlap errors: aggregate counts from stored predictions",
        ],
        [
            "Small differences do not demonstrate equivalence; no causal claim on memorisation.",
            "All 378 overlaps are FAKE, so Protocol B changes the class balance.",
        ],
    )


# ------------------------------------------------------------------ figure 14
STAGES = {
    "S1: temel modeller, Prot. A": ("A_base",),
    "S2: GP iç içe CV + tarama": ("A_gp", "sweep"),
    "S3: tohum çalışması, Prot. A": ("seed_A_gp", "seed_A_base"),
    "S4: temel modeller, Prot. C": ("C_base",),
    "S5: GP + tohumlar, Prot. C": ("C_gp", "seed_C_gp"),
}


def _reused(unit: dict[str, Any]) -> bool:
    return bool((unit.get("reuse") or {}).get("reused"))


def fig14(src: Sources) -> FigureResult:
    nested = {
        f: [src.R["A_gp" if f == "gp" else "A_base"][f"{f}__f{k}__r0__nall"] for k in range(5)]
        for f in FAMILIES
    }
    final = {
        f: [m for k, m in sorted(src.models.items()) if k.split("__")[0] == f] for f in FAMILIES
    }
    fig = plt.figure(figsize=(DOUBLE, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 6)
    rows: list[dict[str, Any]] = []
    quantities = [
        (
            "final_fit_s_100k",
            {f: [m["fit_s"] for m in final[f]] for f in FAMILIES},
            (grid[0, 0:2], "a", "Son eğitim, 100 000 örnek", "Süre (s, log)", ".0f", (5, 4000)),
        ),
        (
            "cv_inference_s_20k",
            {f: [u["outer"]["infer_s"] for u in nested[f]] for f in FAMILIES},
            (grid[0, 2:4], "b", "Çıkarım, 20 000 örnek (CV)", "Süre (s, log)", ".2f", (0.05, 10)),
        ),
        (
            "cv_peak_rss_mib",
            {f: [u["sampled_peak_tree_rss_bytes"] / MIB for u in nested[f]] for f in FAMILIES},
            (grid[0, 4:6], "c", "Tepe RAM (CV birimi)", "MiB (log)", ".0f", (500, 8000)),
        ),
        (
            "final_model_size_mib",
            {f: [m["model_size_bytes"] / MIB for m in final[f]] for f in FAMILIES},
            (grid[1, 0:2], "d", "Serileştirilmiş son model", "MiB (log)", ".2f", (0.005, 300000)),
        ),
    ]
    facts: dict[str, Any] = {}
    for quantity, values, (cell, letter, title, xlabel, fmt, limits) in quantities:
        ax = fig.add_subplot(cell)
        for i, f in enumerate(FAMILIES):
            v = values[f]
            jitter = np.linspace(-0.18, 0.18, len(v)) if len(v) > 1 else np.zeros(1)
            ax.plot(v, i + jitter, MARKER[f], color=COLOR[f], ms=4.5, **PT)
            ax.text(max(v), i, "   " + format(st.mean(v), fmt), va="center", fontsize=7)
            rows += [{"quantity": quantity, "model": f, "value": x} for x in v]
            facts[f"{quantity}_{f}"] = st.mean(v)
        ax.set_xscale("log")
        if quantity == "cv_peak_rss_mib":
            ax.set_xticks([500, 1000, 2000, 4000], ["500", "1000", "2000", "4000"])
        ax.set_xlim(*limits)
        ax.minorticks_off()
        ax.set_yticks(range(4), [LABEL[f] for f in FAMILIES])
        ax.set_ylim(3.6, -0.6)
        ax.set_xlabel(xlabel)
        panel(ax, letter, title)

    ax = fig.add_subplot(grid[1, 2:6])

    def hours(*runs: str) -> float:
        return sum(src.runs[r]["resource.wall_time_s"] for r in runs) / 3600

    vit = "ViT öznitelik çıkarımı\n(GPU, 120 000 görüntü)"
    entries = [(vit, hours("extract_train", "extract_test"))]
    for name, groups in STAGES.items():
        units = [u for g in groups for u in src.R[g].values() if not _reused(u)]
        entries.append((name, sum(u["unit_wall_s"] for u in units) / 3600))
    entries.append(("Son seçim ve eğitim", hours("final_train")))
    entries.append(("Son test değerlendirmesi", hours("final_evaluate")))
    for i, (_, h) in enumerate(entries):
        ax.barh(i, h, 0.65, color="#9fb3c8" if i == 0 else "#d9d9d9", **EDGE)
        ax.text(h + 0.15, i, f"{h:.2f}", va="center", fontsize=7)
    ax.set_yticks(range(len(entries)), [e[0] for e in entries])
    ax.invert_yaxis()
    ax.set_xlim(0, 13.5)
    ax.set_xlabel("Duvar saati (saat)")
    ax.grid(False, axis="y")
    panel(ax, "e", "Aşamalara göre toplam yürütme süresi")
    facts["vit_h"] = entries[0][1]
    facts["cv_h"] = sum(h for _, h in entries[1:6])
    facts["reused"] = sum(_reused(u) for g in src.R.values() for u in g.values())
    return FigureResult(
        fig,
        {
            "per_model": rows,
            "stages": [{"stage": n.replace("\n", " "), "hours": h} for n, h in entries],
        },
        facts,
        ["final:models", "runs", SWEEP, *NESTED_AND_SEEDS],
        [
            "a, d: final models (100,000 rows); b, c: 5 outer-fold refits, Protocol A",
            "e: sum of per-unit wall times of executed units; reused units count as zero",
        ],
        [
            "Final-model peak RAM is not shown: all final models were trained in one process, "
            "so the stored value is a cumulative peak.",
            "Inference time was not recorded in the final evaluation; CV values are shown.",
            "Thread settings differ (GP and LinearSVC 1, MLP 4 BLAS threads, RF 4 jobs).",
        ],
    )


# ------------------------------------------------------------- supplementary
def figs1(src: Sources) -> FigureResult:
    """Paired GP - baseline differences: matched folds (CV) and paired bootstrap (test)."""
    _, _, matched = cv_tables(src.R)
    test = [c for c in final_tables(src.final)[1] if c["metric"] == "roc_auc"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), layout="constrained", sharex=True)
    for i, f in enumerate(BASELINES):
        for j in range(2):
            y = i + (j - 0.5) * 0.36
            face = COLOR[f] if j == 0 else "white"
            style = {"fmt": MARKER[f], "color": COLOR[f], "mfc": face, "ms": 5, "capsize": 2.5}
            name, proto = f"GP - {LABEL[f]}", "AC"[j]
            r = next(x for x in matched if x["protocol"] == proto and x["comparison"] == name)
            err = _err(r["nb_low"], r["mean"], r["nb_high"])
            axes[0].errorbar(r["mean"], y, xerr=err, **style)
            folds = [r[f"d_fold{k}"] for k in range(5)]
            axes[0].plot(folds, [y + 0.13] * 5, "|", color=INK2, ms=4)
            proto = "AB"[j]
            r = next(
                x for x in test if x["protocol"] == proto and x["comparison"].endswith(_key(f))
            )
            err = _err(r["ci_low"], r["difference"], r["ci_high"])
            axes[1].errorbar(r["difference"], y, xerr=err, **style)
    titles = ("Çapraz doğrulama (Nadeau–Bengio %95 GA)", "Resmî test (eşli bootstrap %95 GA)")
    for ax, letter, title, second in zip(axes, "ab", titles, "CB", strict=True):
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(3), [f"GP − {LABEL[f]}" for f in BASELINES])
        ax.set_ylim(2.5, -0.5)
        ax.set_xlim(-0.23, 0.02)
        ax.set_xlabel("ROC-AUC farkı")
        ax.grid(False, axis="y")
        handles = [
            _mark("o", "Protokol A", ms=4.5),
            _mark("o", f"Protokol {second}", ms=4.5, mfc="white", mec=INK2),
        ]
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.92, 0.0))
        panel(ax, letter, title)
    return FigureResult(
        fig,
        {"cv_matched": matched, "test_bootstrap": test},
        {},
        ["final:results", *NESTED_AND_SEEDS[:4]],
        ["stored intervals: corrected resampled t (CV) and paired percentile bootstrap (test)"],
        ["Exploratory; five correlated folds; bootstrap is conditional on the trained models."],
    )


def figs2(src: Sources) -> FigureResult:
    """Per-fold nested-CV ROC-AUC for both protocols."""
    folds, _, _ = cv_tables(src.R)
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.3), layout="constrained")
    for ax, f, letter in zip(axes, FAMILIES, "abcd", strict=True):
        for j, proto in enumerate("AC"):
            v = [r["roc_auc"] for r in folds if r["family"] == f and r["protocol"] == proto]
            face = COLOR[f] if proto == "A" else "white"
            x = j + np.linspace(-0.15, 0.15, 5)
            ax.plot(x, v, MARKER[f], color=COLOR[f], mfc=face, ms=4.5)
            ax.plot([j - 0.3, j + 0.3], [st.mean(v)] * 2, color=INK, lw=1.2)
        ax.set_xticks([0, 1], ["Prot. A", "Prot. C"])
        ax.set_xlim(-0.6, 1.6)
        ax.grid(False, axis="x")
        ax.locator_params(axis="y", nbins=5)
        panel(ax, letter, LABEL[f])
    axes[0].set_ylabel("Dış kat ROC-AUC")
    keep = ("protocol", "family", "fold", "roc_auc")
    return FigureResult(
        fig,
        {"folds": [{k: r[k] for k in keep} for r in folds]},
        {},
        list(NESTED_AND_SEEDS[:4]),
        ["stored outer-fold ROC-AUC of the nested cross-validation (seed 0)"],
        ["The four panels use different y-axis ranges."],
    )
