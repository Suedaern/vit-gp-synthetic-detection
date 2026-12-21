# ruff: noqa: RUF001 - Turkish document text
"""Build, verify and package the publication figures (``vitgp figures ...``)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import warnings
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vitgp.errors import IntegrityError
from vitgp.pubfig import diagrams, quantitative
from vitgp.pubfig.captions import CAPTIONS, Caption
from vitgp.pubfig.quantitative import FigureResult
from vitgp.pubfig.sources import (
    FINAL_MANIFEST,
    LEDGER,
    SCENARIO_MANIFEST,
    Sources,
    check_reference,
    load_sources,
)
from vitgp.pubfig.style import DOUBLE, PNG_DPI, SINGLE, close, export, layout_issues, styled
from vitgp.utils.fileio import atomic_write_bytes, atomic_write_json, atomic_write_text
from vitgp.utils.git import git_info

OUT = "artifacts/publication_figures_final"
FORMATS = ("pdf", "png", "svg")
WORKERS = 3
Builder = Callable[[Sources], FigureResult]
BUILDERS: dict[str, Builder] = {
    "fig01_system_architecture": diagrams.fig01,
    "fig02_cifake_examples": diagrams.fig02,
    "fig03_gp_evolutionary_workflow": diagrams.fig03,
    "fig04_symbolic_expression_tree": diagrams.fig04,
    "fig05_evaluation_protocols": diagrams.fig05,
    "fig06_final_test_performance": quantitative.fig06,
    "fig07_roc_curves": quantitative.fig07,
    "fig08_confusion_matrices": quantitative.fig08,
    "fig09_parsimony_pareto": quantitative.fig09,
    "fig10_evolutionary_convergence": quantitative.fig10,
    "fig11_seed_stability": quantitative.fig11,
    "fig12_symbolic_structure": quantitative.fig12,
    "fig13_duplicate_sensitivity": quantitative.fig13,
    "fig14_computational_cost": quantitative.fig14,
    "figS1_paired_differences": quantitative.figs1,
    "figS2_fold_distributions": quantitative.figs2,
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _table(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


# ------------------------------------------------------------ one figure
def render(name: str, src: Sources) -> dict[str, Any]:
    """Build one figure in memory: output bytes, plotted data and metadata (fail closed)."""
    with warnings.catch_warnings(), styled():
        warnings.simplefilter("error", UserWarning)  # e.g. glyphs missing from the font
        result = BUILDERS[name](src)
        try:
            issues = layout_issues(result.fig)
            if issues:
                raise ValueError(f"{name}: layout problems: {issues}")
            size = [float(v) for v in result.fig.get_size_inches()]
            width = SINGLE if CAPTIONS[name].single else DOUBLE
            if abs(size[0] - width) > 1e-6:
                raise ValueError(f"{name}: width {size[0]} in does not match its column")
            files = {f"{f}/{name}.{f}": export(result.fig, f) for f in FORMATS}
        finally:
            close(result.fig)
    for table, rows in result.data.items():
        files[f"source_data/{name}__{table}.csv"] = _table(rows).encode("utf-8")
    return {
        "files": files,
        "size": size,
        "facts": result.facts,
        "sources": result.sources,
        "transformations": result.transformations,
        "limitations": result.limitations,
    }


_WORKER: Sources | None = None


def _init_worker(src: Sources) -> None:
    global _WORKER
    _WORKER = src


def _render_in_worker(name: str) -> dict[str, Any]:
    assert _WORKER is not None
    return render(name, _WORKER)


def render_all(src: Sources, workers: int = WORKERS) -> dict[str, dict[str, Any]]:
    """Render every figure; figures are independent, so a few run at the same time."""
    names = list(BUILDERS)
    if workers <= 1:
        return {n: render(n, src) for n in names}
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(src,)) as pool:
        return dict(zip(names, pool.map(_render_in_worker, names), strict=True))


# -------------------------------------------------------------- documents
LATEX_CHARS = {
    "\\": r"\textbackslash{}", "%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_",
    "±": r"$\pm$", "×": r"$\times$", "−": r"$-$", "≤": r"$\leq$", "·": r"$\cdot$", "–": "--",
}  # fmt: skip


def latex(text: str) -> str:
    """Escape plain text for LaTeX (used outside math mode only)."""
    return "".join(LATEX_CHARS.get(ch, ch) for ch in text)


def number(name: str) -> str:
    """``fig07_...`` -> ``7``; ``figS1_...`` -> ``S1``."""
    code = name.split("_", 1)[0][3:]
    return code if code.startswith("S") else str(int(code))


def label(name: str) -> str:
    return "fig:" + name.split("_", 1)[1]


def sentence(name: str, c: Caption) -> str:
    """Example in-text sentence with a LaTeX reference (no suffix: numbers may change)."""
    marked = latex(c.reference.replace("{ref}", "@@"))
    return marked.replace("@@", rf"Şekil~\ref{{{label(name)}}}")


def latex_block(name: str, c: Caption, path: str = "figures/") -> str:
    env, width = ("figure", r"\columnwidth") if c.single else ("figure*", r"\textwidth")
    where = "ana metin" if c.main else "ek malzeme"
    reference = sentence(name, c)
    return "\n".join(
        [
            f"% Şekil {number(name)}: {c.title} | önerilen bölüm: {c.section} | {where}",
            f"% Örnek cümle: {reference}",
            rf"\begin{{{env}}}[!t]",
            r"\centering",
            rf"\includegraphics[width={width}]{{{path}{name}.pdf}}",
            rf"\caption{{{latex(c.caption)}}}",
            rf"\label{{{label(name)}}}",
            rf"\end{{{env}}}",
            "",
        ]
    )


PREAMBLE = r"""\documentclass[conference]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
% shorthands=off: Turkish babel otherwise makes "=" active and breaks \includegraphics[width=...]
\usepackage[turkish,shorthands=off]{babel}
\usepackage{graphicx}
\renewcommand{\figurename}{Şekil}
"""


def _filled(rendered: dict[str, dict[str, Any]]) -> dict[str, Caption]:
    return {n: CAPTIONS[n].fill({**r["facts"], "ref": "{ref}"}) for n, r in rendered.items()}


def documents(rendered: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Captions, LaTeX snippets, preview document and placement plan."""
    caps = _filled(rendered)
    md = ["# Şekil altyazıları (Türkçe)", "",
          "Sayılar çizilen veriden otomatik doldurulmuştur. SS: standart sapma; ÇAA: çeyrekler "
          "arası aralık; YPO/DPO: yanlış/doğru pozitif oranı; T0–T4: eğitim "
          "tohumları.", ""]  # fmt: skip
    plan = ["# Şekil yerleşim planı", "",
            "| Şekil | Dosya | Bölüm | Genişlik | Konum | Önem |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    detail = ["", "## Eşlik eden paragraf önerileri", ""]
    for name, c in caps.items():
        n = number(name)
        md += [f"## Şekil {n}. {c.title}", "", f"**Altyazı.** {c.caption}", "",
               f"- **Amaç:** {c.purpose}", "- **Paneller:**", *(f"  - {p}" for p in c.panels),
               f"- **Belirsizlik:** {c.uncertainty}", f"- **Protokol:** {c.protocol}",
               f"- **Örneklem:** {c.sample}", f"- **Yorum sınırları:** {c.limits}", ""]  # fmt: skip
        plan.append(
            f"| {n} | `{name}` | {c.section} | {'tek' if c.single else 'çift'} sütun | "
            f"{'ana metin' if c.main else 'ek malzeme'} | {c.importance} |"
        )
        detail += [f"- **Şekil {n} ({c.title}).** {c.paragraph}"]
    detail += ["", "## Yinelemeyi önleme", "",
               "- Test ölçütleri tablo olarak verilecekse Şekil 6'nın d paneli tabloyu yineler; "
               "tablo yeterliyse Şekil 6 yalnız a–c panelleriyle anılabilir.",
               "- Şekil 9a–b, parsimoni tablosundaki değerleri gösterir; tabloda yalnız kesin "
               "değerler bırakılmalıdır.",
               "- Şekil 9d ile Şekil 12d etkin koordinat sayısını paylaşır; metinde yalnız birine "
               "atıf yapılması yeterlidir.",
               "- IEEE konferans sayfa sınırı (çoğunlukla 6–8 sayfa) 10 çift sütunlu şekli "
               "kaldırmayabilir. Yer yetmezse öncelik sırası: 9, 12, 7, 11, 10, 5, 3, 4, 1, 6.",
               ""]  # fmt: skip
    snippets = [
        "% IEEEtran şekil parçaları (otomatik üretildi; yalnız graphicx gerekir).",
        "% PDF dosyalarını Overleaf projesinde figures/ klasörüne koyun.",
        r"% Türkçe babel ile \usepackage[turkish,shorthands=off]{babel} kullanın.",
        "",
        *(latex_block(n, c) for n, c in caps.items()),
    ]
    preview = [PREAMBLE, r"\begin{document}", r"\title{Şekil Önizleme}", r"\author{}",
               r"\maketitle"]  # fmt: skip
    for i, (name, c) in enumerate(caps.items()):
        text = sentence(name, c)
        preview += [text, "", latex_block(name, c, "../pdf/")]
        if i % 3 == 2:
            preview.append(r"\clearpage")
    preview.append(r"\end{document}")
    return {
        "captions/figure_captions_tr.md": "\n".join(md),
        "reports/figure_placement_plan_tr.md": "\n".join(plan + detail),
        "latex/figure_integration.tex": "\n".join(snippets),
        "latex/figure_preview.tex": "\n".join(preview) + "\n",
    }


# ---------------------------------------------------------------- manifest
def _source_summary(files: dict[str, str]) -> dict[str, Any]:
    joined = "\n".join(f"{p}  {h}" for p, h in sorted(files.items()))
    return {"n_files": len(files), "combined_sha256": _sha(joined.encode("utf-8"))}


def guard_state(root: Path) -> dict[str, Any]:
    """Hashes of the ledger, freeze manifests and final results (must never change)."""
    ledger = (root / LEDGER).read_bytes()
    return {
        "ledger_entries": len([line for line in ledger.splitlines() if line.strip()]),
        "sha256": {
            rel: _sha((root / rel).read_bytes())
            for rel in (
                LEDGER,
                SCENARIO_MANIFEST,
                FINAL_MANIFEST,
                "artifacts/final/final_eval_v1/results.json",
            )
        },
    }


def build(root: Path, master_seed: int, workers: int = WORKERS) -> dict[str, Any]:
    """Generate everything below :data:`OUT`; returns the provenance manifest."""
    before = guard_state(root)
    src = load_sources(root, master_seed)
    checks = check_reference(src)
    rendered = render_all(src, workers)
    out = root / OUT
    figures = {}
    for name, r in rendered.items():
        for rel, data in r["files"].items():
            atomic_write_bytes(out / rel, data)
        width, height = r["size"]
        figures[name] = {
            "number": number(name),
            "title_tr": CAPTIONS[name].title,
            "status": "GENERATED",
            "generator": f"{BUILDERS[name].__module__}.{BUILDERS[name].__name__}",
            "source_groups": r["sources"],
            "transformations": r["transformations"],
            "known_limitations": r["limitations"],
            "size_inches": [width, height],
            "png_pixels": [round(width * PNG_DPI), round(height * PNG_DPI)],
            "outputs": {rel: _sha(data) for rel, data in r["files"].items()},
        }
    texts = documents(rendered)
    package = Path(__file__).parent
    texts |= {f"scripts/{p.name}": p.read_text("utf-8") for p in sorted(package.glob("*.py"))}
    texts["scripts/README.md"] = SCRIPTS_README
    texts["reports/reference_checks.csv"] = _table(checks)
    texts["reports/source_files.csv"] = _table(
        [
            {"group": g, "path": p, "sha256": h}
            for g, files in sorted(src.files.items())
            for p, h in sorted(files.items())
        ]
    )
    for rel, text in texts.items():
        atomic_write_text(out / rel, text)
    after = guard_state(root)
    if after != before:
        raise IntegrityError("ledger, freeze manifests or final results changed during the build")
    git = git_info(root)
    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": "python -m vitgp figures build",
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "master_seed": master_seed,
        "protected_state": after,
        "model_training": False,
        "model_inference": False,
        "restricted_access": False,
        "reference_checks_passed": len(checks),
        "source_groups": {g: _source_summary(f) for g, f in sorted(src.files.items())},
        "source_file_list": "reports/source_files.csv",
        "figures": figures,
        "documents": {rel: _sha(text.encode("utf-8")) for rel, text in sorted(texts.items())},
    }
    atomic_write_json(out / "reports/figure_provenance_manifest.json", manifest)
    return manifest


SCRIPTS_README = """# Figure generation source

Copy of the package `src/vitgp/pubfig` that produced these figures. It runs inside the project
repository (it imports the verified loaders of `vitgp`):

    python -m vitgp figures build     # regenerate everything
    python -m vitgp figures verify    # re-render in memory and compare checksums
    python -m vitgp figures package   # rebuild the ZIP archive
"""


def verify(root: Path, master_seed: int, workers: int = WORKERS) -> dict[str, Any]:
    """Re-render in memory and compare every output byte with the provenance manifest."""
    out = root / OUT
    manifest = json.loads((out / "reports/figure_provenance_manifest.json").read_text("utf-8"))
    src = load_sources(root, master_seed)
    groups = {g: _source_summary(f) for g, f in sorted(src.files.items())}
    rendered = render_all(src, workers)
    recorded = {k: v for f in manifest["figures"].values() for k, v in f["outputs"].items()}
    fresh = {k: _sha(v) for r in rendered.values() for k, v in r["files"].items()}
    on_disk = {
        rel: _sha((out / rel).read_bytes()) if (out / rel).is_file() else "missing"
        for rel in (*recorded, *manifest["documents"])
    }
    expected = recorded | manifest["documents"]
    return {
        "outputs": len(recorded),
        "sources_unchanged": groups == manifest["source_groups"],
        "not_reproduced": sorted(k for k in recorded if fresh.get(k) != recorded[k]),
        "changed_on_disk": sorted(k for k in expected if on_disk[k] != expected[k]),
        "protected_state_unchanged": guard_state(root) == manifest["protected_state"],
    }


# --------------------------------------------------------------- archive
PACKAGED = ("pdf", "png", "svg", "source_data", "captions", "latex", "reports", "scripts")
ALLOWED = {".pdf", ".png", ".svg", ".csv", ".json", ".md", ".tex", ".py"}


def package(root: Path) -> dict[str, Any]:
    """Deterministic ZIP with publication-safe outputs only."""
    out = root / OUT
    target = out / "publication_figures.zip"
    files = sorted(p for d in PACKAGED for p in (out / d).rglob("*") if p.is_file())
    refused = [p.name for p in files if p.suffix not in ALLOWED]
    if refused:
        raise IntegrityError(f"unexpected file types in the publication directory: {refused}")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for p in files:
            info = zipfile.ZipInfo(p.relative_to(out).as_posix(), (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, p.read_bytes())
    atomic_write_bytes(target, buffer.getvalue())
    return {
        "archive": f"{OUT}/{target.name}",
        "files": len(files),
        "size_mib": round(target.stat().st_size / 2**20, 2),
        "sha256": _sha(buffer.getvalue()),
    }
