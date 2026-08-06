"""Plot parameter count vs. each benchmark metric for the model-size sweep.

Reads the size-sweep runs (named ``{model}_{size}``) under ``outputs/runs`` and
draws one dotted line per model across its five sizes, in six panels: Top-1 step
accuracy, Top-1 pathway accuracy, validity, and the three conservation metrics.
Each model keeps the colour it has in ``model_comparison.pdf`` (assigned by the
sorted canonical model order).  Regenerable at any time -- only the runs that have
finished so far are plotted -- so it can be re-run continuously as jobs complete.
"""
import json
from pathlib import Path
from typing import Dict, List

from pylatex import Document, NoEscape, TikZ

RUNS_DIR = Path("outputs/runs")
OUTPUT_FILE = Path("outputs/params_vs_metrics")

#: Canonical models in the sorted order used by plot_model_comparison (fixes the
#: colour each model gets).
MODELS = [
    "electro", "flower", "graph2smiles", "mechllama",
    "mecht5", "molecular_transformer", "reactron", "reactron_faithful",
]
#: Size suffixes, smallest to largest.
SIZES = ["nano", "micro", "mini", "small", "base"]

MODEL_COLORS = [
    (42, 120, 214), (27, 175, 122), (237, 161, 0), (0, 131, 0),
    (74, 58, 167), (227, 73, 72), (232, 123, 164), (235, 104, 52),
]
#: A distinct pgfplots marker per model (same fixed MODELS order as the colours),
#: so each model is identifiable by both colour and marker shape.
MODEL_MARKS = [
    "*", "square*", "triangle*", "diamond*", "pentagon*", "oplus*", "otimes*", "star",
]

#: (metrics key, is-top-k-list, panel title, y-axis label, extra axis opts).  The
#: validity/conservation metrics are fractions capped at 1, so their panels pin
#: ymax just above 1 instead of letting a lone point auto-scale to 1.2.  Metric
#: names match plot_model_comparison exactly (full "Step Accuracy"/"Pathway
#: Accuracy"; the heavy-atom metric is labelled "Atom" throughout).  The scaling
#: panels use the ``micro``/``meank`` protocol -- FlowER's own baseline scoring --
#: while plot_model_comparison shows all four protocols side by side.
PANELS = [
    ("step_accuracy", True, "a) Top-1 Step Accuracy", "Step Accuracy", ""),
    ("pathway_accuracy", True, "b) Top-1 Pathway Accuracy", "Pathway Accuracy", ""),
    ("validity_micro_meank", False, "c) Validity", "Validity", "ymax=1.02"),
    ("electron_micro_meank", False, "d) Electron Conservation", "Electron", "ymax=1.02"),
    ("heavy_atom_micro_meank", False, "e) Atom Conservation", "Atom", "ymax=1.02"),
    ("proton_micro_meank", False, "f) Proton Conservation", "Proton", "ymax=1.02"),
]


def load_series(runs_dir: Path) -> Dict[str, List[dict]]:
    """Collect finished size-sweep runs, grouped by model and sorted by params.

    Parameters
    ----------
    runs_dir : Path
        Directory holding ``{model}_{size}/metrics.json`` run outputs.

    Returns
    -------
    Dict[str, List[dict]]
        Model name -> list of its runs' metrics dicts (with ``num_params``),
        ascending in parameter count.
    """
    series: Dict[str, List[dict]] = {}
    for model in MODELS:
        runs = []
        for size in SIZES:
            path = runs_dir / f"{model}_{size}" / "metrics.json"
            if path.exists():
                m = json.loads(path.read_text())
                if "num_params" in m:
                    runs.append(m)
        if runs:
            series[model] = sorted(runs, key=lambda m: m["num_params"])
    return series


def _value(metrics: dict, key: str, is_list: bool) -> float:
    """Top-1 entry of a top-k list, or the scalar metric itself."""
    return metrics[key][0] if is_list else metrics[key]


def build_figure(series: Dict[str, dict], output_file: Path) -> None:
    """Assemble the six-panel parameters-vs-metrics figure and compile to PDF.

    Parameters
    ----------
    series : Dict[str, list]
        Per-model runs from :func:`load_series`.
    output_file : Path
        Destination path (without extension) for the ``.tex``/``.pdf`` output.
    """
    doc = Document(documentclass="standalone", document_options="preview",
                   geometry_options={"margin": "0.5cm"})
    doc.packages.append(NoEscape(r"\usepackage{pgfplots}"))
    doc.packages.append(NoEscape(r"\pgfplotsset{compat=1.18}"))
    doc.packages.append(NoEscape(r"\usepgfplotslibrary{groupplots}"))
    for i, (r, g, b) in enumerate(MODEL_COLORS):
        doc.packages.append(NoEscape(rf"\definecolor{{modelcolor{i}}}{{RGB}}{{{r},{g},{b}}}"))

    with doc.create(TikZ()) as pic:
        pic.append(NoEscape(r"\pgfplotsset{every tick label/.append style={font=\footnotesize}}"))
        pic.append(NoEscape(
            r"\begin{groupplot}[group style={group size=3 by 2, horizontal sep=48pt, "
            r"vertical sep=42pt}, height=5.5cm, width=6.5cm, "
            r"label style={font=\footnotesize}, "
            r"title style={font=\footnotesize\bfseries, yshift=-6pt}, "
            r"xmode=log, log basis x=10, xlabel={Parameters (M)}, minor tick num=1, "
            r"xmajorgrids=true, ymajorgrids=true, xminorgrids=true, yminorgrids=true, "
            r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}]"
        ))
        for panel_idx, (key, is_list, title, ylabel, axis_opts) in enumerate(PANELS):
            legend = (", legend style={font=\\tiny,fill=none,draw=none,at={(1.02,1.0)},"
                      "anchor=north west,cells={anchor=west}}") if panel_idx == 2 else ""
            extra = f", {axis_opts}" if axis_opts else ""
            pic.append(NoEscape(rf"\nextgroupplot[title={{{title}}}, ylabel={{{ylabel}}}{extra}{legend}]"))
            for model, runs in series.items():
                ci = MODELS.index(model)
                coords = " ".join(
                    f"({m['num_params'] / 1e6:.4f},{_value(m, key, is_list):.4f})" for m in runs
                )
                pic.append(NoEscape(
                    rf"\addplot [color=modelcolor{ci}, only marks, mark={MODEL_MARKS[ci]}, "
                    rf"mark size=2.4pt] coordinates {{{coords}}};"
                ))
                if panel_idx == 2:
                    pic.append(NoEscape(rf"\addlegendentry{{{model.replace('_', r'/')}}}"))
        pic.append(NoEscape(r"\end{groupplot}"))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(output_file), clean_tex=False, compiler="pdflatex")
    print(f"Figure saved to: {output_file}.pdf")


if __name__ == "__main__":
    data = load_series(RUNS_DIR)
    if data:
        build_figure(data, OUTPUT_FILE)
    else:
        print("No finished size-sweep runs yet; nothing to plot.")
