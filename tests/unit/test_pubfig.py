# ruff: noqa: RUF001 - Turkish strings
"""Publication figures: synthetic sources only (no project artifacts, no real results)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vitgp.errors import IntegrityError
from vitgp.final.structure import describe, linear_form, parse
from vitgp.pubfig import build, diagrams, quantitative, sources, style
from vitgp.pubfig.captions import CAPTIONS, tidy
from vitgp.pubfig.sources import Sources

EXPRS = ["add(X1, sub(X2, X3))", "add(X1, mul(X2, X4))", "sub(X5, neg(X1))", "add(X2, X2)"]
METRICS = ("roc_auc", "f1", "accuracy", "precision", "recall", "balanced_accuracy")
CS = (0.0, 0.0001, 0.001, 0.003)


def _unit(family, fold, rep, auc, c=None, expr=EXPRS[0], reused=False):
    rng = np.random.default_rng(1000 * fold + 10 * rep + int((c or 0) * 1e5))
    info = describe(expr)
    size = expr.count("(") + expr.count("X")
    history = [
        {
            "generation": g,
            "best_raw_fitness": 0.7 - g / 200,
            "mean_raw_fitness": 1.8 / g + 0.5,
            "mean_length": 5.0 + g,
            "best_length": 4.0 + g,
        }
        for g in range(1, 31)
    ]
    return {
        "family": family,
        "outer_fold": fold,
        "repetition": rep,
        "selected_params": {"C": 1.0} if c is None else {"parsimony_coefficient": c},
        "inner_results": [],
        "outer": {
            "metrics": {m: auc + float(rng.normal(0, 0.004)) for m in METRICS},
            "fit_s": 10.0 + rep,
            "infer_s": 0.2 + fold / 100,
            "model_size_bytes": 30000,
            "diagnostics": {
                "node_count": size,
                "depth": 2,
                "n_distinct_features": len(info["features"]),
                "n_constants": 0,
                "expression": expr,
                "feature_indices": info["features"],
                "history": history,
            },
        },
        "unit_wall_s": 3600.0,
        "sampled_peak_tree_rss_bytes": 1200 * 2**20,
        "reuse": {"reused": True} if reused else None,
    }


def _experiments():
    out = {k: {} for k in ("A_base", "C_base", "A_gp", "C_gp", "sweep")}
    out |= {k: {} for k in ("seed_A_gp", "seed_C_gp", "seed_A_base")}
    for k in range(5):
        for fam, auc in (("linear_svm", 0.98), ("mlp", 0.985), ("rf", 0.97)):
            for proto in "AC":
                out[f"{proto}_base"][f"{fam}__f{k}__r0__nall"] = _unit(fam, k, 0, auc)
            for r in range(1, 5):
                if fam != "linear_svm":
                    out["seed_A_base"][f"{fam}__f{k}__r{r}__nall"] = _unit(fam, k, r, auc)
        for proto in "AC":
            out[f"{proto}_gp"][f"gp__f{k}__r0__nall"] = _unit("gp", k, 0, 0.82, 0.0)
            for r in range(1, 5):
                unit = _unit("gp", k, r, 0.82, 0.0, EXPRS[r % 4], proto == "A")
                out[f"seed_{proto}_gp"][f"gp__f{k}__r{r}__nall"] = unit
        for i, c in enumerate(CS):
            for r in range(5):
                expr = EXPRS[(r + k) % (4 - i) if i < 3 else 0]
                unit = _unit("gp", k, r, 0.83 - i * 0.02, c, expr)
                out["sweep"][f"gp__c{i}__f{k}__r{r}__nall"] = unit
    return out


def _protocol(models):
    names = ("roc_auc", "accuracy", "f1", "balanced_accuracy")

    def model(auc):
        ci = {m: {"point": auc, "low": auc - 0.004, "high": auc + 0.004} for m in names}
        counts = {"tn": 40, "fp": 10, "fn": 12, "tp": 38}
        return {**dict.fromkeys(METRICS, auc), "confusion_matrix": counts, "bootstrap_ci": ci}

    gp = {m: {"mean": 0.82, "sd_over_seeds": 0.02, "min": 0.79, "max": 0.86} for m in METRICS}
    gp["bootstrap_ci_of_seed_mean"] = {"roc_auc": {"low": 0.815, "high": 0.825}}
    diff = {"point": -0.15, "low": -0.16, "high": -0.14, "p_two_sided": 0.0, "p_holm": 0.0}
    return {
        "n": 100,
        "per_model": {k: model(v) for k, v in models.items()},
        "gp_aggregate": gp,
        "gp_minus_baseline": {"roc_auc": {k: diff for k in models if not k.startswith("gp")}},
    }


@pytest.fixture(scope="module")
def src() -> Sources:
    rng = np.random.default_rng(0)
    aucs = {"mlp__r0": 0.99, "linear_svm__r0": 0.985, "rf__r0": 0.975}
    aucs |= {f"gp__r{r}": a for r, a in enumerate((0.85, 0.80, 0.835, 0.834, 0.812))}
    label = np.repeat([0, 1], 50)
    excluded = (np.arange(100) >= 90).astype(int)
    preds = {}
    for key in aucs:
        score = label + rng.normal(0, 0.6, 100)
        pred = (score > 0.5).astype(int)
        preds[key] = {"label": label, "score": score, "pred": pred, "excluded": excluded}
    params = {"population_size": 500, "generations": 30, "tournament_size": 3}
    params |= {"input_scale": 0.1, "init_depth": [2, 6]}
    pixels = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    return Sources(
        root=Path("unused"),
        R=_experiments(),
        final={
            "data": {"n_test": 100, "protocol_b_retained": 90, "protocol_b_excluded": 10},
            "protocols": {"A": _protocol(aucs), "B": _protocol(aucs)},
        },
        preds=preds,
        models={k: {"params": params, "fit_s": 50.0, "model_size_bytes": 2**21} for k in aucs},
        duplicates={
            "n_train": 1000,
            "n_test": 100,
            "groups": 9,
            "group_sizes": [2],
            "images": 18,
            "fake_groups": 9,
            "groups_spanning_A_folds": 7,
            "test_overlap": 10,
        },
        examples=[
            {"image_id": f"train/{c}/{i}.jpg", "class_name": c, "pixels": pixels}
            for c in ("REAL", "FAKE")
            for i in range(8)
        ],
        runs={k: {"resource.wall_time_s": 3600.0} for k in sources.RUNS},
        files={"final:results": {"a.json": "0" * 64}},
    )


# ------------------------------------------------------------------ figures
@pytest.mark.parametrize("name", list(build.BUILDERS))
def test_every_figure_builds_with_complete_metadata(name, src) -> None:
    with style.styled():
        result = build.BUILDERS[name](src)
        width = style.SINGLE if CAPTIONS[name].single else style.DOUBLE
        assert result.fig.get_size_inches()[0] == pytest.approx(width)
        assert style._drawn_texts(result.fig)
        style.close(result.fig)
    assert result.data
    assert all(rows for rows in result.data.values())
    assert result.sources
    assert result.transformations
    filled = CAPTIONS[name].fill({**result.facts, "ref": "{ref}"})
    assert "{" not in filled.caption + "".join(filled.panels) + filled.limits


def test_seeds_are_averaged_inside_folds(src) -> None:
    with style.styled():
        result = quantitative.fig09(src)
        style.close(result.fig)
    units = [u for u in src.R["sweep"].values() if quantitative._c(u) == 0.0]
    folds = [
        np.mean([quantitative._auc(u) for u in units if u["outer_fold"] == k]) for k in range(5)
    ]
    assert result.facts["auc0"] == pytest.approx(np.mean(folds))


def test_pareto_front_keeps_only_non_dominated_points() -> None:
    points = [(5, 0.7), (5, 0.6), (10, 0.8), (12, 0.75), (20, 0.8), (30, 0.9)]
    assert quantitative.pareto_front(points) == [(5, 0.7), (10, 0.8), (30, 0.9)]


def test_mean_roc_is_a_vertical_average() -> None:
    perfect = (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0]))
    chance = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    mean = quantitative.mean_roc([perfect, chance])
    assert mean[0] == 0.0
    assert mean[500] == pytest.approx(0.75)
    assert np.trapezoid(mean, quantitative.FPR_GRID) == pytest.approx(0.75, abs=1e-3)


# ---------------------------------------------------------------- real tree
def test_program_selection_ignores_performance(src) -> None:
    units = json.loads(json.dumps(src.R["sweep"]))
    key, median = diagrams.select_program(units, 0.003)
    assert key == "gp__c3__f0__r0__nall"
    assert median == units[key]["outer"]["diagnostics"]["node_count"]
    for u in units.values():
        u["outer"]["metrics"]["roc_auc"] = -u["outer"]["metrics"]["roc_auc"]
    assert diagrams.select_program(units, 0.003)[0] == key


def test_tree_layout_and_exact_simplification() -> None:
    tree = parse("sub(add(X3, X3), mul(X1, 0.500))")
    nodes = diagrams.tree_layout(tree)
    assert [n["kind"] for n in nodes] == ["sub", "add", "x", "x", "mul", "x", "c"]
    assert [n["parent"] for n in nodes] == [None, 0, 1, 1, 0, 4, 4]
    assert nodes[0]["x"] == pytest.approx(1.5)
    assert diagrams.linear_text(linear_form(tree)) == r"$f(x) = 2\,x_{3}-1/2\,x_{1}$"
    assert diagrams.linear_text({1: Fraction(-1), None: Fraction(2)}) == "$f(x) = -x_{1}+2$"
    assert diagrams.linear_text({None: Fraction(0)}) == "$f(x) = 0$"


def test_tree_must_match_the_stored_size(src) -> None:
    R = json.loads(json.dumps(src.R))
    for u in R["sweep"].values():
        u["outer"]["diagnostics"]["depth"] = 9
    with style.styled(), pytest.raises(ValueError, match="disagrees"):
        diagrams.fig04(SimpleNamespace(R=R))


def test_non_finite_history_fails_closed(src) -> None:
    R = json.loads(json.dumps(src.R))
    first = next(iter(R["sweep"].values()))
    first["outer"]["diagnostics"]["history"][3]["mean_length"] = float("nan")
    with style.styled(), pytest.raises(ValueError, match="non-finite"):
        quantitative.fig10(SimpleNamespace(R=R))
    first["outer"]["diagnostics"]["history"].pop()
    with style.styled(), pytest.raises(ValueError, match="generation axes"):
        quantitative.fig10(SimpleNamespace(R=R))
    plt.close("all")


# ------------------------------------------------------------ layout checks
def test_layout_issues_are_detected() -> None:
    with style.styled():
        canvas = diagrams.Canvas(3.0, 1.0)
        canvas.text(1.0, 0.5, "metin bir")
        canvas.text(1.05, 0.5, "metin iki")
        canvas.text(2.98, 0.9, "taşan metin")
        canvas.text(0.5, 0.15, "küçük", size=4)
        canvas.box(2.2, 0.2, 0.2, 0.2, "kutuya sığmaz")
        issues = " | ".join(style.layout_issues(canvas.fig))
        style.close(canvas.fig)
        clean = diagrams.Canvas(3.0, 1.0)
        clean.box(0.5, 0.2, 2.0, 0.5, "uygun")
        assert style.layout_issues(clean.fig) == []
        style.close(clean.fig)
    for word in ("overlap", "clipped", "font 4.0", "exceeds its box"):
        assert word in issues


def test_export_is_deterministic() -> None:
    def once() -> list[bytes]:
        with style.styled():
            canvas = diagrams.Canvas(1.0, 1.0)
            canvas.text(0.5, 0.5, "ğüşıöç")
            data = [style.export(canvas.fig, f) for f in build.FORMATS]
            style.close(canvas.fig)
        return data

    first = once()
    assert first == once()
    assert b"CreationDate" not in first[0]
    assert b"/Type3" not in first[0]


def test_render_rejects_layout_problems(src, monkeypatch) -> None:
    def bad(_):
        canvas = diagrams.Canvas(style.DOUBLE, 1.0)
        canvas.text(7.1, 0.5, "kesilen metin")
        return quantitative.FigureResult(canvas.fig, {}, {}, [], [])

    monkeypatch.setitem(build.BUILDERS, "fig06_final_test_performance", bad)
    with pytest.raises(ValueError, match="clipped"):
        build.render("fig06_final_test_performance", src)


# ------------------------------------------------------------------ sources
@pytest.mark.parametrize(
    "path",
    [
        "artifacts/features/x/restricted/test/embeddings.npy",
        "artifacts/data/cifake/x/index/restricted/test_index.csv",
        "artifacts/data/cifake/x/protocol_b_mask/mask.csv",
        "data/raw/cifake/test/REAL/1.jpg",
        "data/test/FAKE/1.jpg",
    ],
)
def test_guarded_paths_are_refused(path, tmp_path) -> None:
    with pytest.raises(IntegrityError, match="guarded"):
        Sources(root=tmp_path).read("g", path)


def test_package_never_imports_guarded_loaders() -> None:
    package = Path(build.__file__).parent
    for file in package.glob("*.py"):
        text = file.read_text(encoding="utf-8")
        for name in (
            "load_test_index",
            "load_test_embeddings",
            "load_protocol_b_mask",
            ".predict(",
        ):
            assert name not in text, f"{file.name}: {name}"


def _artifact(root: Path, rel: str, name: str, data: bytes) -> None:
    folder = root / rel
    folder.mkdir(parents=True)
    (folder / name).write_bytes(data)
    entry = {"relpath": name, "sha256": hashlib.sha256(data).hexdigest()}
    (folder / "manifest.json").write_text(json.dumps({"files": [entry]}), encoding="utf-8")


def test_training_data_sources_are_verified(tmp_path) -> None:
    from PIL import Image

    rows, folds = [], ["image_id,label,fold"]
    for cls in ("REAL", "FAKE"):
        for i in range(9):
            path = tmp_path / "data/raw/cifake/train" / cls / f"{i}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((32, 32, 3), i, np.uint8)).save(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            pixel = "dup" if cls == "FAKE" and i < 2 else f"{cls}{i}"
            rel = f"train/{cls}/{i}.png"
            rows.append(f"{rel},{rel},{cls},{digest},{pixel}")
            folds.append(f"{rel},0,{i % 5}")
    base = "artifacts/data/cifake/abc"
    header = "image_id,relpath,class_name,sha256,pixel_sha256"
    _artifact(tmp_path, f"{base}/index", "train_index.csv", "\n".join([header, *rows]).encode())
    _artifact(tmp_path, f"{base}/folds", "folds.csv", "\n".join(folds).encode())
    report = json.dumps({"n_test": 5, "n_test_with_exact_pixel_match": 1}).encode()
    _artifact(tmp_path, f"{base}/integrity", "integrity_report.json", report)
    loaded = [Sources(root=tmp_path) for _ in range(2)]
    for s in loaded:
        sources._load_data(s, 7)
    first, second = loaded
    assert first.duplicates["groups"] == 1
    assert first.duplicates["groups_spanning_A_folds"] == 1
    assert len(first.examples) == 16
    ids = [e["image_id"] for e in first.examples]
    assert ids == [e["image_id"] for e in second.examples]  # deterministic sampling
    index = tmp_path / base / "index/train_index.csv"
    index.write_bytes(index.read_bytes() + b"\n")
    with pytest.raises(IntegrityError, match="does not match"):
        sources._load_data(Sources(root=tmp_path), 7)


def test_stored_predictions_must_match_their_hash_and_auc(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sources, "read_verified", lambda p: {"ok": True})
    final = tmp_path / sources.FINAL_DIR
    (final / "predictions").mkdir(parents=True)
    (final / "models").mkdir()
    (final / "models/m__r0.json").write_text("{}", encoding="utf-8")
    text = "image_id,label,score,pred,protocol_b_excluded\na,0,0.1,0,0\nb,1,0.9,1,1\n"
    (final / "predictions/m__r0.csv").write_bytes(text.encode())
    manifest = tmp_path / sources.FINAL_MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"models": {"m__r0": {}}}), encoding="utf-8")

    def results(auc: float, digest: str) -> None:
        body = {
            "data": {"n_test": 2},
            "predictions": {"m__r0": {"file": "m__r0.csv", "sha256": digest}},
            "protocols": {"A": {"per_model": {"m__r0": {"roc_auc": auc}}}},
        }
        (final / "results.json").write_text(json.dumps(body), encoding="utf-8")

    good = hashlib.sha256(text.encode()).hexdigest()
    results(1.0, good)
    s = Sources(root=tmp_path)
    sources._load_final(s)
    assert set(s.preds["m__r0"]) == {"label", "score", "pred", "excluded"}  # no image ids
    results(0.5, good)
    with pytest.raises(IntegrityError, match="ROC-AUC"):
        sources._load_final(Sources(root=tmp_path))
    results(1.0, "0" * 64)
    with pytest.raises(IntegrityError, match="differs from the hash"):
        sources._load_final(Sources(root=tmp_path))


def test_reference_check_fails_closed(src, monkeypatch) -> None:
    observed = sources.observed_values(src)
    assert {name for name, _, _ in sources.REFERENCE} <= set(observed)
    assert observed["mandatory_units"] == 220
    assert observed["reused_units"] == 20
    with pytest.raises(IntegrityError, match="disagree"):
        sources.check_reference(src)  # synthetic values are not the real ones
    exact = tuple((name, observed[name], 0) for name, _, _ in sources.REFERENCE)
    monkeypatch.setattr(sources, "REFERENCE", exact)
    assert all(r["ok"] for r in sources.check_reference(src))


# ---------------------------------------------------------------- documents
def test_tidy_and_latex_escaping() -> None:
    assert tidy("fark -0.0010 (-0.2), n = 20000, ViT-B/16, 0.12345") == (
        "fark −0.0010 (−0.2), n = 20 000, ViT-B/16, 0.12345"
    )
    assert build.latex("%95 a_b ± −1 ≤ 5–6") == r"\%95 a\_b $\pm$ $-$1 $\leq$ 5--6"
    assert build.number("fig07_x") == "7"
    assert build.number("figS1_x") == "S1"


def test_caption_catalogue_is_complete() -> None:
    assert set(CAPTIONS) == set(build.BUILDERS)
    required = [n for n in CAPTIONS if not n.startswith("figS")]
    assert [build.number(n) for n in required] == [str(i) for i in range(1, 15)]
    assert all("({ref})" in c.reference for c in CAPTIONS.values())  # no Turkish suffix on \ref


@pytest.fixture
def small_build(src, tmp_path, monkeypatch):
    """A complete build of two figures in a temporary project."""
    keep = ("fig02_cifake_examples", "fig05_evaluation_protocols")
    monkeypatch.setattr(build, "BUILDERS", {n: build.BUILDERS[n] for n in keep})
    monkeypatch.setattr(build, "load_sources", lambda root, seed: src)
    monkeypatch.setattr(build, "check_reference", lambda s: [{"check": "x", "ok": True}])
    for rel in (sources.LEDGER, sources.SCENARIO_MANIFEST, sources.FINAL_MANIFEST):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("{}\n", encoding="utf-8")
    results = tmp_path / "artifacts/final/final_eval_v1/results.json"
    results.parent.mkdir(parents=True)
    results.write_text("{}", encoding="utf-8")
    ctx = SimpleNamespace(
        paths=SimpleNamespace(project_root=tmp_path),
        config=SimpleNamespace(seeds=SimpleNamespace(master_seed=1)),
    )
    return ctx, tmp_path / build.OUT


def test_build_verify_package_cycle(small_build, capsys) -> None:
    from vitgp.pubfig import commands

    ctx, out = small_build
    args = argparse.Namespace(workers=1)
    assert commands.cmd_build(ctx, args) == 0
    manifest = json.loads((out / "reports/figure_provenance_manifest.json").read_text("utf-8"))
    assert manifest["protected_state"]["ledger_entries"] == 1
    entry = manifest["figures"]["fig05_evaluation_protocols"]
    assert entry["png_pixels"] == [4296, 2790]
    for rel, digest in entry["outputs"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest
    assert commands.cmd_verify(ctx, args) == 0

    tex = (out / "latex/figure_integration.tex").read_text(encoding="utf-8")
    labels = re.findall(r"\\label\{(.*?)\}", tex)
    assert labels == ["fig:cifake_examples", "fig:evaluation_protocols"]
    assert r"\begin{figure}[!t]" in tex  # single column
    assert r"\begin{figure*}[!t]" in tex  # double column
    for line in tex.splitlines():
        if not line.startswith("%"):
            assert not re.search(r"(?<!\\)%", line)
            assert not set(re.findall(r"[^\x00-\x7f]", line)) - set("ığşçöüİĞŞÇÖÜîâ")
    preview = (out / "latex/figure_preview.tex").read_text(encoding="utf-8")
    assert set(re.findall(r"\\ref\{(.*?)\}", preview)) == set(labels)
    listing = (out / "reports/source_files.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(listing.splitlines()))
    assert rows == [{"group": "final:results", "path": "a.json", "sha256": "0" * 64}]

    assert commands.cmd_package(ctx, args) == 0
    first = (out / "publication_figures.zip").read_bytes()
    assert commands.cmd_package(ctx, args) == 0
    assert (out / "publication_figures.zip").read_bytes() == first
    (out / "source_data/leak.npy").write_bytes(b"x")
    with pytest.raises(IntegrityError, match="unexpected file types"):
        commands.cmd_package(ctx, args)

    (out / "captions/figure_captions_tr.md").write_text("edited", encoding="utf-8")
    with pytest.raises(IntegrityError, match="differ"):
        commands.cmd_verify(ctx, args)
    capsys.readouterr()


def test_build_detects_a_changed_ledger(small_build, monkeypatch) -> None:
    ctx, _ = small_build
    states = iter([{"ledger_entries": 9}, {"ledger_entries": 10}])
    monkeypatch.setattr(build, "guard_state", lambda root: next(states))
    with pytest.raises(IntegrityError, match="changed during the build"):
        build.build(ctx.paths.project_root, 1, workers=1)


def test_cli_registers_the_figures_commands() -> None:
    from vitgp.cli import build_parser

    args = build_parser().parse_args(["figures", "build", "--workers", "2"])
    assert args.workers == 2
    assert callable(args.handler)
