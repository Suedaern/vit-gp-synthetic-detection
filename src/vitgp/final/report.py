"""Publication tables and figures from stored, hash-verified results (no training, no data).

Programs that are deterministic copies (nested Protocol A refits = sweep repetition 0 of the
selected coefficient; reused seed-study units = sweep units) are de-duplicated for structural
statistics. Seeds within a fold are summarised within the fold first; folds and seeds are never
treated as independent datasets.
"""

from __future__ import annotations

import csv
import io
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from vitgp.evaluation.experiment import ResultStore, plan_units
from vitgp.final.config import FinalConfig
from vitgp.final.stats import holm, nadeau_bengio
from vitgp.final.structure import ADDITIVE, OPERATORS, describe, jaccard
from vitgp.final.train import read_verified
from vitgp.utils.fileio import atomic_write_bytes, atomic_write_json, atomic_write_text

METRICS = ("roc_auc", "f1", "accuracy", "precision", "recall", "balanced_accuracy")
FAMILY_LABEL = {"linear_svm": "LinearSVC", "mlp": "MLP", "rf": "RF", "gp": "GP"}
# dataviz reference palette (light): categorical slots 1-4; slot 4 always with marker + label
FAMILY_COLOR = {"linear_svm": "#2a78d6", "mlp": "#eb6834", "rf": "#1baf7a", "gp": "#eda100"}
FAMILY_MARKER = {"linear_svm": "s", "mlp": "^", "rf": "D", "gp": "o"}
SEQ_BLUE = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # sequential steps 250/400/550/700
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5df", "#fcfcfb"
EXPERIMENTS = {
    "A_base": "main_protocol_A_v1",
    "C_base": "main_protocol_C_v1",
    "A_gp": "main_gp_scenarioC_A_v1",
    "C_gp": "main_gp_scenarioC_C_v1",
    "sweep": "sweep_gp_scenarioC_A_v1",
    "seed_A_gp": "seed_study_gp_scenarioC_A_v1",
    "seed_C_gp": "seed_study_gp_scenarioC_C_v1",
    "seed_A_base": "seed_study_baselines_A_v1",
}


def _load(exp_root: Path, prefix: str) -> dict[str, dict[str, Any]]:
    dirs = [p for p in exp_root.iterdir() if p.name.startswith(prefix + "-")]
    if len(dirs) != 1:
        raise FileNotFoundError(
            f"expected one experiment directory for {prefix}, found {len(dirs)}"
        )
    spec = json.loads((dirs[0] / "experiment.json").read_text(encoding="utf-8"))
    store = ResultStore(exp_root, spec)
    units = {u["unit_id"]: store.load_unit(u["unit_id"]) for u in plan_units(spec)}
    missing = [k for k, v in units.items() if v is None]
    if missing:
        raise FileNotFoundError(f"{prefix}: missing units {missing}")
    return units


def _csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
    return buf.getvalue()


def _sel(params: dict[str, Any]) -> str:
    keys = (
        "C",
        "hidden_layer_sizes",
        "alpha",
        "learning_rate_init",
        "max_features",
        "min_samples_leaf",
        "parsimony_coefficient",
    )
    return json.dumps({k: params[k] for k in keys if k in params}, sort_keys=True)


# ------------------------------------------------------------------- tables
def cv_tables(R: dict[str, dict]) -> tuple[list[dict], list[dict], list[dict]]:
    folds, summary, matched = [], [], []
    for proto in ("A", "C"):
        fam_units = {
            f: [R[f"{proto}_base"][f"{f}__f{k}__r0__nall"] for k in range(5)]
            for f in ("linear_svm", "mlp", "rf")
        }
        fam_units["gp"] = [R[f"{proto}_gp"][f"gp__f{k}__r0__nall"] for k in range(5)]
        for fam, units in fam_units.items():
            for u in units:
                folds.append(
                    {
                        "protocol": proto,
                        "family": fam,
                        "fold": u["outer_fold"],
                        **{m: u["outer"]["metrics"][m] for m in METRICS},
                        "selected": _sel(u["selected_params"]),
                        "inner_best_roc_auc": max(
                            (r["mean_inner_roc_auc"] for r in u["inner_results"]), default=None
                        ),
                        "fit_s": u["outer"]["fit_s"],
                        "infer_s": u["outer"]["infer_s"],
                        "unit_wall_s": u["unit_wall_s"],
                        "peak_rss_mib": u["sampled_peak_tree_rss_bytes"] / 2**20,
                        "model_size_bytes": u["outer"]["model_size_bytes"],
                    }
                )
            for label, sel in (("5-fold", units), ("folds 1-4", units[1:])):
                row = {"protocol": proto, "family": fam, "aggregate": label}
                for m in METRICS:
                    vals = [u["outer"]["metrics"][m] for u in sel]
                    row[f"{m}_mean"], row[f"{m}_sd"] = st.mean(vals), st.stdev(vals)
                summary.append(row)
        gp = [u["outer"]["metrics"]["roc_auc"] for u in fam_units["gp"]]
        rows = []
        for fam in ("linear_svm", "mlp", "rf"):
            d = [
                g - u["outer"]["metrics"]["roc_auc"]
                for g, u in zip(gp, fam_units[fam], strict=True)
            ]
            nb = nadeau_bengio(d, 80000, 20000)
            rows.append(
                {
                    "protocol": proto,
                    "comparison": f"GP - {FAMILY_LABEL[fam]}",
                    **{f"d_fold{k}": v for k, v in enumerate(d)},
                    "mean": nb["mean"],
                    "folds_favouring_gp": sum(x > 0 for x in d),
                    "nb_low": nb["low"],
                    "nb_high": nb["high"],
                    "nb_p": nb["p"],
                }
            )
        for r, a in zip(rows, holm([r["nb_p"] for r in rows]), strict=True):
            r["nb_p_holm"] = a
        matched += rows
    return folds, summary, matched


def seed_table(R: dict[str, dict]) -> list[dict]:
    def per_fold(rep0, seeds, key):
        return {
            k: [rep0[f"{key}__f{k}__r0__nall"]]
            + [seeds[f"{key}__f{k}__r{r}__nall"] for r in range(1, 5)]
            for k in range(5)
        }

    groups = {
        ("gp", "A"): per_fold(R["A_gp"], R["seed_A_gp"], "gp"),
        ("gp", "C"): per_fold(R["C_gp"], R["seed_C_gp"], "gp"),
        ("mlp", "A"): per_fold(R["A_base"], R["seed_A_base"], "mlp"),
        ("rf", "A"): per_fold(R["A_base"], R["seed_A_base"], "rf"),
    }
    rows = []
    for (fam, proto), by_fold in groups.items():
        sds, means, ranges = [], [], []
        for us in by_fold.values():
            a = [u["outer"]["metrics"]["roc_auc"] for u in us]
            sds.append(st.stdev(a))
            means.append(st.mean(a))
            ranges.append(max(a) - min(a))
        row = {
            "family": fam,
            "protocol": proto,
            "seed_mean_roc_auc": st.mean(means),
            "within_fold_seed_sd_mean": st.mean(sds),
            "within_fold_seed_sd_max": max(sds),
            "between_fold_sd_of_seed_means": st.stdev(means),
            "max_within_fold_range": max(ranges),
        }
        if fam == "gp":
            nodes = [
                [u["outer"]["diagnostics"]["node_count"] for u in us] for us in by_fold.values()
            ]
            row["node_count_within_fold_sd_mean"] = st.mean(st.stdev(n) for n in nodes)
        rows.append(row)
    return rows


def structure_tables(R: dict[str, dict]) -> tuple[list[dict], list[dict], dict]:
    """Per-program descriptions (de-duplicated) and summaries by coefficient / Protocol C."""
    programs = []
    for u in R["sweep"].values():
        programs.append(("A-sweep", u["selected_params"]["parsimony_coefficient"], u))
    for src in ("C_gp", "seed_C_gp"):
        for u in R[src].values():
            programs.append(("C-selected", u["selected_params"]["parsimony_coefficient"], u))
    per_program, groups = [], defaultdict(list)
    for group, c, u in programs:
        d = u["outer"]["diagnostics"]
        info = describe(d["expression"])
        row = {
            "group": group,
            "parsimony": c,
            "fold": u["outer_fold"],
            "repetition": u["repetition"],
            "nodes": d["node_count"],
            "depth": d["depth"],
            "distinct_features": d["n_distinct_features"],
            "constants": d["n_constants"],
            "linear": info["linear"],
            "effective_features": info.get("effective_features"),
            "cancelled_features": info.get("cancelled_features"),
            "integer_coefficients": info.get("integer_coefficients"),
            "max_abs_coefficient": max(
                (abs(v) for v in info.get("coefficients", [])), default=None
            ),
            **{f"op_{op}": info["operators"][op] for op in OPERATORS},
            "roc_auc": u["outer"]["metrics"]["roc_auc"],
        }
        per_program.append(row)
        groups[(group, c if group == "A-sweep" else "selected")].append((row, info, u))
    summary, coef_dist = [], {}
    for (group, c), items in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        ops = Counter()
        for _, info, _ in items:
            ops.update(info["operators"])
        n_ops = sum(ops.values())
        lin = [info for _, info, _ in items if info["linear"]]
        coefs = Counter(
            int(abs(v)) for info in lin for v in info["coefficients"] if float(v).is_integer()
        )
        coef_dist[f"{group}:{c}"] = dict(sorted(coefs.items()))
        by_fold = defaultdict(list)
        for row, _, u in items:
            by_fold[row["fold"]].append(set(u["outer"]["diagnostics"]["feature_indices"]))
        jac = [
            jaccard(s[i], s[j])
            for s in by_fold.values()
            for i in range(len(s))
            for j in range(i + 1, len(s))
        ]
        freq = Counter(
            f for row, _, u in items for f in u["outer"]["diagnostics"]["feature_indices"]
        )
        summary.append(
            {
                "group": group,
                "parsimony": c,
                "programs": len(items),
                **{f"share_{op}": ops[op] / n_ops for op in OPERATORS},
                "share_additive": sum(ops[o] for o in ADDITIVE) / n_ops,
                "programs_with_nonlinear_ops": sum(
                    1
                    for _, info, _ in items
                    if any(info["operators"][o] for o in ("mul", "div", "abs"))
                ),
                "exactly_linear": len(lin),
                "exactly_linear_share": len(lin) / len(items),
                "all_linear_integer": all(i["integer_coefficients"] for i in lin) if lin else None,
                "effective_features_median": st.median(i["effective_features"] for i in lin)
                if lin
                else None,
                "abs_coefficient_median": st.median(abs(v) for i in lin for v in i["coefficients"])
                if lin
                else None,
                "abs_coefficient_max": max(abs(v) for i in lin for v in i["coefficients"])
                if lin
                else None,
                "constants_total": sum(r["constants"] for r, _, _ in items),
                "nodes_median": st.median(r["nodes"] for r, _, _ in items),
                "depth_median": st.median(r["depth"] for r, _, _ in items),
                "distinct_features_median": st.median(r["distinct_features"] for r, _, _ in items),
                "distinct_features_total": len(freq),
                "seed_feature_jaccard_mean": st.mean(jac) if jac else None,
                "top_features": json.dumps(freq.most_common(5)),
            }
        )
    return per_program, summary, coef_dist


def sweep_table(R: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    units, rows = [], []
    by_c = defaultdict(list)
    for u in R["sweep"].values():
        c = u["selected_params"]["parsimony_coefficient"]
        d = u["outer"]["diagnostics"]
        units.append(
            {
                "parsimony": c,
                "fold": u["outer_fold"],
                "repetition": u["repetition"],
                "roc_auc": u["outer"]["metrics"]["roc_auc"],
                "accuracy": u["outer"]["metrics"]["accuracy"],
                "nodes": d["node_count"],
                "depth": d["depth"],
                "features": d["n_distinct_features"],
                "fit_s": u["outer"]["fit_s"],
            }
        )
        by_c[c].append(units[-1])
    pts = []
    for c, us in sorted(by_c.items()):
        fold_auc = [st.mean(x["roc_auc"] for x in us if x["fold"] == k) for k in range(5)]
        nodes = sorted(x["nodes"] for x in us)
        pts.append((c, st.mean(fold_auc), st.median(nodes)))
        rows.append(
            {
                "parsimony": c,
                "roc_auc_fold_mean": st.mean(fold_auc),
                "roc_auc_fold_sd": st.stdev(fold_auc),
                "within_fold_seed_sd": st.mean(
                    st.stdev([x["roc_auc"] for x in us if x["fold"] == k]) for k in range(5)
                ),
                "nodes_median": st.median(nodes),
                "nodes_q1": nodes[len(nodes) // 4],
                "nodes_q3": nodes[3 * len(nodes) // 4],
                "depth_median": st.median(x["depth"] for x in us),
                "features_median": st.median(x["features"] for x in us),
                "fit_s_mean": st.mean(x["fit_s"] for x in us),
            }
        )
    for r, (_c, a, n) in zip(rows, pts, strict=True):
        r["pareto_non_dominated"] = not any(
            a2 >= a and n2 <= n and (a2, n2) != (a, n) for _, a2, n2 in pts
        )
    return units, rows


def runtime_table(R: dict[str, dict], final_models: dict[str, dict]) -> list[dict]:
    rows = []
    for key, prefix in EXPERIMENTS.items():
        by_fam = defaultdict(list)
        for u in R[key].values():
            by_fam[u["family"]].append(u)
        for fam, us in sorted(by_fam.items()):
            reused = sum(1 for u in us if (u.get("reuse") or {}).get("reused"))
            rows.append(
                {
                    "experiment": prefix,
                    "family": fam,
                    "units": len(us),
                    "reused_units": reused,
                    "wall_h_executed": sum(
                        u["unit_wall_s"] for u in us if not (u.get("reuse") or {}).get("reused")
                    )
                    / 3600,
                    "outer_fit_s_mean": st.mean(u["outer"]["fit_s"] for u in us),
                    "infer_s_mean_20k": st.mean(u["outer"]["infer_s"] for u in us),
                    "peak_rss_mib_max": max(u["sampled_peak_tree_rss_bytes"] for u in us) / 2**20,
                    "model_size_mib_median": st.median(u["outer"]["model_size_bytes"] for u in us)
                    / 2**20,
                }
            )
    for _key, m in sorted(final_models.items()):
        rows.append(
            {
                "experiment": "final_training_100k",
                "family": m["family"],
                "units": 1,
                "reused_units": 0,
                "outer_fit_s_mean": m["fit_s"],
                "model_size_mib_median": m["model_size_bytes"] / 2**20,
                "peak_rss_mib_max": m["peak_rss_bytes"] / 2**20,
                "repetition": m["repetition"],
            }
        )
    return rows


# ------------------------------------------------------------------ figures
def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)


def _save(fig, path: Path) -> list[str]:
    out = []
    for ext in ("png", "pdf"):
        buf = io.BytesIO()
        fig.savefig(
            buf,
            format=ext,
            dpi=300,
            bbox_inches="tight",
            facecolor=SURFACE,
            metadata={"Creator": "vitgp"} if ext == "pdf" else None,
        )
        atomic_write_bytes(path.with_suffix(f".{ext}"), buf.getvalue())
        out.append(path.with_suffix(f".{ext}").name)
    return out


def figures(
    fig_dir: Path,
    R: dict,
    sweep_units: list,
    sweep_rows: list,
    seed_rows: list,
    struct_summary: list,
    cv_folds: list,
    runtime_rows: list,
    final: dict | None,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files: list[str] = []
    cs = sorted({u["parsimony"] for u in sweep_units})
    color_c = dict(zip(cs, SEQ_BLUE, strict=True))
    # 1. parsimony vs ROC-AUC and program size (two panels, one axis each)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURFACE)
    for i, c in enumerate(cs):
        us = [u for u in sweep_units if u["parsimony"] == c]
        jitter = np.linspace(-0.12, 0.12, len(us))
        axes[0].scatter(
            i + jitter, [u["roc_auc"] for u in us], s=10, color=color_c[c], alpha=0.7, linewidths=0
        )
        axes[1].scatter(
            i + jitter, [u["nodes"] for u in us], s=10, color=color_c[c], alpha=0.7, linewidths=0
        )
    axes[0].plot(
        range(len(cs)),
        [r["roc_auc_fold_mean"] for r in sweep_rows],
        color=INK,
        lw=1.5,
        marker="o",
        ms=4,
    )
    axes[1].plot(
        range(len(cs)), [r["nodes_median"] for r in sweep_rows], color=INK, lw=1.5, marker="o", ms=4
    )
    for ax, title, yl in (
        (axes[0], "ROC-AUC by parsimony (sweep, Protocol A)", "ROC-AUC"),
        (axes[1], "Program size by parsimony", "nodes"),
    ):
        _style(ax, title, "parsimony coefficient c", yl)
        ax.set_xticks(range(len(cs)), [f"{c:g}" for c in cs])
    fig.text(
        0.01,
        -0.04,
        "Dots: 25 units per c (5 folds x 5 seeds; not independent). "
        "Line: mean of fold means (left), median (right).",
        fontsize=7,
        color=INK2,
    )
    files += _save(fig, fig_dir / "fig_parsimony_auc_size")
    plt.close(fig)
    # 2. accuracy-complexity Pareto
    fig, ax = plt.subplots(figsize=(5.6, 3.8), facecolor=SURFACE)
    for c in cs:
        us = [u for u in sweep_units if u["parsimony"] == c]
        ax.scatter(
            [u["nodes"] for u in us],
            [u["roc_auc"] for u in us],
            s=14,
            color=color_c[c],
            label=f"c = {c:g}",
            alpha=0.85,
            edgecolors=SURFACE,
            linewidths=0.6,
        )
    pts = sorted((u["nodes"], u["roc_auc"]) for u in sweep_units)
    front, best = [], -1.0
    for n, a in pts:
        if a > best:
            front.append((n, a))
            best = a
    ax.step(
        [p[0] for p in front],
        [p[1] for p in front],
        where="post",
        color=INK,
        lw=1.2,
        label="empirical front",
    )
    _style(ax, "Accuracy-complexity trade-off (sweep units)", "program nodes", "outer ROC-AUC")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK2)
    fig.text(
        0.01,
        -0.03,
        "Units mix different validation folds; descriptive only.",
        fontsize=7,
        color=INK2,
    )
    files += _save(fig, fig_dir / "fig_pareto")
    plt.close(fig)
    # 3. seed variability (deviation from fold mean)
    fig, ax = plt.subplots(figsize=(6.2, 3.4), facecolor=SURFACE)
    labels = []
    for i, r in enumerate(seed_rows):
        fam, proto = r["family"], r["protocol"]
        rep0 = R[f"{proto}_gp"] if fam == "gp" else R[f"{proto}_base"]
        seeds = R[f"seed_{proto}_gp"] if fam == "gp" else R[f"seed_{proto}_base"]
        devs = []
        for k in range(5):
            us = [rep0[f"{fam}__f{k}__r0__nall"]] + [
                seeds[f"{fam}__f{k}__r{q}__nall"] for q in range(1, 5)
            ]
            a = [u["outer"]["metrics"]["roc_auc"] for u in us]
            devs += [x - st.mean(a) for x in a]
        ax.scatter(
            np.full(len(devs), i) + np.linspace(-0.15, 0.15, len(devs)),
            devs,
            s=12,
            color=FAMILY_COLOR[fam],
            marker=FAMILY_MARKER[fam],
            linewidths=0,
        )
        labels.append(f"{FAMILY_LABEL[fam]} ({proto})\nSD {r['within_fold_seed_sd_mean']:.4f}")
    ax.set_xticks(range(len(labels)), labels)
    _style(
        ax, "Training-seed variability (ROC-AUC minus fold mean)", "", "deviation from fold mean"
    )
    files += _save(fig, fig_dir / "fig_seed_variability")
    plt.close(fig)
    # 4. exactly linear programs by parsimony
    rows = [r for r in struct_summary if r["group"] == "A-sweep"]
    fig, ax = plt.subplots(figsize=(4.8, 3.2), facecolor=SURFACE)
    ax.bar(
        range(len(rows)),
        [r["exactly_linear_share"] for r in rows],
        color=[color_c[r["parsimony"]] for r in rows],
        width=0.6,
    )
    for i, r in enumerate(rows):
        ax.text(
            i,
            r["exactly_linear_share"] + 0.02,
            f"{r['exactly_linear']}/{r['programs']}",
            ha="center",
            fontsize=8,
            color=INK,
        )
    ax.set_xticks(range(len(rows)), [f"{r['parsimony']:g}" for r in rows])
    ax.set_ylim(0, 1.12)
    _style(
        ax,
        "Score expressions exactly reducible to linear form",
        "parsimony coefficient c",
        "share of programs",
    )
    files += _save(fig, fig_dir / "fig_linear_share")
    plt.close(fig)
    # 5. convergence curves (selected nested programs, both protocols)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), facecolor=SURFACE)
    for proto, ls in (("A", "-"), ("C", "--")):
        for u in R[f"{proto}_gp"].values():
            h = u["outer"]["diagnostics"]["history"]
            g = [r["generation"] for r in h]
            axes[0].plot(
                g,
                [r["best_raw_fitness"] for r in h],
                ls=ls,
                lw=1.2,
                color=FAMILY_COLOR["gp"] if proto == "A" else INK2,
            )
            axes[1].plot(
                g,
                [r["mean_length"] for r in h],
                ls=ls,
                lw=1.2,
                color=FAMILY_COLOR["gp"] if proto == "A" else INK2,
            )
    _style(axes[0], "Best raw fitness (training log loss)", "generation", "log loss")
    _style(axes[1], "Mean program length in population", "generation", "nodes")
    axes[0].plot([], [], color=FAMILY_COLOR["gp"], label="Protocol A (solid)")
    axes[0].plot([], [], color=INK2, ls="--", label="Protocol C (dashed)")
    axes[0].legend(fontsize=7, frameon=False, labelcolor=INK2)
    files += _save(fig, fig_dir / "fig_convergence")
    plt.close(fig)
    # 6. runtime and memory (nested refit on 80k; two panels)
    nested = [
        r
        for r in runtime_rows
        if r["experiment"] in ("main_protocol_A_v1", "main_gp_scenarioC_A_v1")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), facecolor=SURFACE)
    for ax, key, title, xl in (
        (axes[0], "outer_fit_s_mean", "Mean refit time (80k rows, Protocol A)", "seconds"),
        (axes[1], "peak_rss_mib_max", "Peak process-tree memory", "MiB"),
    ):
        ax.barh(
            range(len(nested)),
            [r[key] for r in nested],
            color=[FAMILY_COLOR[r["family"]] for r in nested],
            height=0.6,
        )
        ax.set_yticks(range(len(nested)), [FAMILY_LABEL[r["family"]] for r in nested])
        for i, r in enumerate(nested):
            ax.text(r[key], i, f" {r[key]:.0f}", va="center", fontsize=8, color=INK)
        _style(ax, title, xl, "")
    files += _save(fig, fig_dir / "fig_runtime_memory")
    plt.close(fig)
    # 7. Protocol A vs C nested CV (fold dots, not paired)
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [3, 1]}
    )
    for ax, fams in ((axes[0], ("linear_svm", "mlp", "rf")), (axes[1], ("gp",))):
        for i, fam in enumerate(fams):
            for j, proto in enumerate(("A", "C")):
                vals = [
                    r["roc_auc"] for r in cv_folds if r["family"] == fam and r["protocol"] == proto
                ]
                x = i + (j - 0.5) * 0.44
                ax.scatter(
                    np.full(5, x),
                    vals,
                    s=14,
                    color=FAMILY_COLOR[fam],
                    marker=FAMILY_MARKER[fam],
                    alpha=1.0 if proto == "A" else 0.45,
                    linewidths=0,
                )
                ax.plot([x - 0.08, x + 0.08], [st.mean(vals)] * 2, color=INK, lw=1.2)
        ax.set_xticks(
            [i + d for i in range(len(fams)) for d in (-0.22, 0.22)],
            [f"{FAMILY_LABEL[f]}\n{p}" for f in fams for p in ("A", "C")],
        )
        _style(
            ax, "Nested-CV ROC-AUC: Protocol A vs C" if len(fams) > 1 else "GP", "", "outer ROC-AUC"
        )
    fig.text(
        0.01,
        -0.05,
        "Folds differ between protocols (not paired). Bar = mean of 5 folds.",
        fontsize=7,
        color=INK2,
    )
    files += _save(fig, fig_dir / "fig_protocol_A_vs_C")
    plt.close(fig)
    # 8. final test performance with bootstrap intervals
    if final is not None:
        fig, axes = plt.subplots(
            1, 2, figsize=(9, 3.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [3, 2]}
        )
        for ax, fams in ((axes[0], ("linear_svm", "mlp", "rf")), (axes[1], ("gp",))):
            keys = [
                k for k in sorted(final["protocols"]["A"]["per_model"]) if k.split("__")[0] in fams
            ]
            for i, key in enumerate(keys):
                fam = key.split("__")[0]
                for j, proto in enumerate(("A", "B")):
                    m = final["protocols"][proto]["per_model"][key]
                    ci = m["bootstrap_ci"]["roc_auc"]
                    x = i + (j - 0.5) * 0.3
                    ax.errorbar(
                        x,
                        ci["point"],
                        yerr=[[ci["point"] - ci["low"]], [ci["high"] - ci["point"]]],
                        fmt=FAMILY_MARKER[fam],
                        color=FAMILY_COLOR[fam],
                        ms=4,
                        lw=1,
                        alpha=1.0 if proto == "A" else 0.5,
                    )
            ax.set_xticks(
                range(len(keys)),
                [
                    FAMILY_LABEL[k.split("__")[0]]
                    + ("" if k.split("__")[0] != "gp" else f" r{k[-1]}")
                    for k in keys
                ],
            )
            _style(
                ax,
                "Official test ROC-AUC (95% bootstrap CI)" if len(fams) > 1 else "GP, five seeds",
                "",
                "ROC-AUC",
            )
        fig.text(
            0.01,
            -0.05,
            "Left of each pair: Protocol A (all 20,000); "
            "right, faded: Protocol B (overlaps removed).",
            fontsize=7,
            color=INK2,
        )
        files += _save(fig, fig_dir / "fig_final_test")
        plt.close(fig)
    return files


def final_tables(final: dict) -> tuple[list[dict], list[dict]]:
    perf, comp = [], []
    for proto, r in final["protocols"].items():
        for key, m in sorted(r["per_model"].items()):
            row = {
                "protocol": proto,
                "model": key,
                "family": key.split("__")[0],
                "n": r["n"],
                **{k: m[k] for k in METRICS},
                **{f"cm_{k}": v for k, v in m["confusion_matrix"].items()},
            }
            for k, ci in m["bootstrap_ci"].items():
                row[f"{k}_ci_low"], row[f"{k}_ci_high"] = ci["low"], ci["high"]
            perf.append(row)
        gp = r["gp_aggregate"]
        if gp:
            row = {"protocol": proto, "model": "gp (mean of 5 seeds)", "family": "gp", "n": r["n"]}
            for k in METRICS:
                row[k], row[f"{k}_sd_over_seeds"] = gp[k]["mean"], gp[k]["sd_over_seeds"]
            for k, ci in gp["bootstrap_ci_of_seed_mean"].items():
                row[f"{k}_ci_low"], row[f"{k}_ci_high"] = ci["low"], ci["high"]
            perf.append(row)
        for metric, rows in r["gp_minus_baseline"].items():
            for b, v in rows.items():
                comp.append(
                    {
                        "protocol": proto,
                        "metric": metric,
                        "comparison": f"GP(seed mean) - {b}",
                        "difference": v["point"],
                        "ci_low": v["low"],
                        "ci_high": v["high"],
                        "p_two_sided": v["p_two_sided"],
                        "p_holm": v["p_holm"],
                    }
                )
    return perf, comp


def build_report(ctx: Any, cfg: FinalConfig, out_dir: Path) -> dict[str, Any]:
    exp_root = ctx.paths.artifacts_dir / "experiments"
    R = {k: _load(exp_root, v) for k, v in EXPERIMENTS.items()}
    pub = out_dir / "publication"
    tables: dict[str, list[dict]] = {}
    tables["cv_folds"], tables["cv_summary"], tables["cv_matched_differences"] = cv_tables(R)
    tables["seed_variability"] = seed_table(R)
    tables["sweep_units"], tables["sweep_summary"] = sweep_table(R)
    tables["structure_programs"], tables["structure_summary"], coef_dist = structure_tables(R)
    final_models = {}
    for p in sorted((out_dir / "models").glob("*.json")) if (out_dir / "models").exists() else []:
        final_models[p.stem] = read_verified(p)
    tables["runtime_memory"] = runtime_table(R, final_models)
    sel_rows = []
    for p in (
        sorted((out_dir / "selection").glob("*.json")) if (out_dir / "selection").exists() else []
    ):
        s = read_verified(p)
        sel_rows.append(
            {
                "family": s["family"],
                "selected": _sel(s["selected_params"]),
                "selected_candidate": s["selected_candidate"],
                "selection_h": s["selection_s"] / 3600,
                **{
                    f"cand{r['candidate']}_mean_roc_auc": r["mean_inner_roc_auc"]
                    for r in s["selection_records"]
                },
            }
        )
    tables["final_selection"] = sel_rows
    final = None
    if (out_dir / "results.json").exists():
        final = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        tables["final_test_performance"], tables["final_test_comparisons"] = final_tables(final)
    for name, rows in tables.items():
        if rows:
            atomic_write_text(pub / "tables" / f"{name}.csv", _csv(rows))
    atomic_write_json(pub / "tables" / "structure_integer_coefficient_distribution.json", coef_dist)
    figs = figures(
        pub / "figures",
        R,
        tables["sweep_units"],
        tables["sweep_summary"],
        tables["seed_variability"],
        tables["structure_summary"],
        tables["cv_folds"],
        tables["runtime_memory"],
        final,
    )
    summary = {
        "tables": sorted(f"{k}.csv" for k, v in tables.items() if v),
        "figures": figs,
        "final_results_present": final is not None,
    }
    atomic_write_json(pub / "index.json", summary)
    return summary
