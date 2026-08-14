"""Plot parameter count vs. each benchmark metric for the model-size sweep.

Reads the size-sweep runs (named ``{model}_{size}``) under ``outputs/runs`` and
draws one dotted line per model across its five sizes, in six panels: Top-1 step
accuracy, Top-1 pathway accuracy, validity, and the three conservation metrics.
Each model keeps the colour it has in ``model_comparison.pdf`` (assigned by the
sorted canonical model order).  Regenerable at any time -- only the runs that have
finished so far are plotted -- so it can be re-run continuously as jobs complete.
"""
import json
import sys
from pathlib import Path
from typing import Dict, List

from pylatex import Document, NoEscape, TikZ

from utils import composite_score
from scripts.style import MODEL_COLORS, MODEL_MARKS, MODELS, SIZES

RUNS_DIR = Path("outputs/runs")

#: Protocol this figure is drawn from, as ``{decode}_{ranking}``.  A scaling plot
#: needs one measurement per model per size, so it fixes a single regime rather
#: than multiplying every panel by three; the regime-by-regime comparison lives in
#: plot_model_comparison.  The regime is named on the command line and appears both
#: in the figure title and in the output filename, because a curve means nothing
#: without knowing how its candidates were generated and ordered.
#:
#: This replaces an earlier scheme that gave each model its *best available*
#: ranking.  That mixed two regimes inside one figure -- FlowER ranked by
#: frequency, everything else by score -- so no single label could describe it
#: honestly.  Fixing one regime instead means FlowER is simply absent from the two
#: it cannot fill, which is the same structural gap the comparison figure shows.
PROTOCOL = sys.argv[1] if len(sys.argv) > 1 else "sample_frequency"

#: Human-readable regime names, keyed by protocol.
REGIMES = {
    "beam_score": "Beam search, ranked by score",
    "sample_score": "Sampling, ranked by score",
    "sample_frequency": "Sampling, ranked by frequency",
}

OUTPUT_FILE = Path(f"outputs/params_vs_metrics_{PROTOCOL}")

#: Panel that declares and collects the shared legend.  The style and the entries
#: must name the same panel, or the entries land on a different axis.
LEGEND_PANEL = 0

#: (metrics key, is-top-k-list, panel title, y-axis label, extra axis opts).  The
#: validity/conservation metrics are fractions capped at 1, so their panels pin
#: ymax just above 1 instead of letting a lone point auto-scale to 1.2.  Metric
#: names match plot_model_comparison exactly (full "Step Accuracy"/"Pathway
#: Accuracy"; the heavy-atom metric is labelled "Atom" throughout).  The scaling
#: panels use the ``macro`` aggregation, which weights every step equally
#: regardless of how many candidates its decoder emitted.
PANELS = [
    ("step_accuracy", True, "a) Top-1 Step Accuracy", "Step Accuracy", ""),
    ("pathway_accuracy", True, "b) Top-1 Pathway Accuracy", "Pathway Accuracy", ""),
    ("forced_pathway_accuracy", True, "c) Top-1 Teacher-Forced Pathway", "Forced Pathway", ""),
    ("validity_macro_meank", False, "d) Validity (macro, mean over $k$)", "Validity", "ymax=1.02"),
    ("electron_macro_meank", False, "e) Electron Conservation", "Electron", "ymax=1.02"),
    ("heavy_atom_macro_meank", False, "f) Atom Conservation", "Atom", "ymax=1.02"),
    ("proton_macro_meank", False, "g) Proton Conservation", "Proton", "ymax=1.02"),
    # The overall score is derived, not stored, so it is fetched through
    # utils.composite_score rather than by key; see _value.
    ("composite", False, "h) Overall Score", "Composite", "ymax=1.02"),
]

#: Everything a run must carry to be plottable.  Runs evaluated before a metric
#: was added to utils.compute_metrics lack the newer keys, so they are skipped
#: until ``submit_sizes.py <model> --eval-only`` rewrites their metrics file.
REQUIRED = ["num_params", *(key for key, *_ in PANELS if key != "composite")]


def load_series(runs_dir: Path) -> Dict[str, List[dict]]:
    """Collect finished size-sweep runs, grouped by model and sorted by params.

    Parameters
    ----------
    runs_dir : Path
        Directory holding ``{model}_{size}/metrics.json`` run outputs.

    Returns
    -------
    Dict[str, List[dict]]
        Model name -> list of its runs' metrics dicts (each carrying every key in
        :data:`REQUIRED`), ascending in parameter count.
    """
    series: Dict[str, List[dict]] = {}
    for model in MODELS:
        runs = []
        for size in SIZES:
            path = runs_dir / f"{model}_{size}" / f"metrics_{PROTOCOL}.json"
            if path.exists():
                m = json.loads(path.read_text())
                if all(key in m for key in REQUIRED):
                    runs.append(m)
        if runs:
            series[model] = sorted(runs, key=lambda m: m["num_params"])
    return series


def _value(metrics: dict, key: str, is_list: bool) -> float:
    """Top-1 entry of a top-k list, the composite score, or the scalar metric."""
    if key == "composite":
        return composite_score(metrics)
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
            r"\begin{groupplot}[group style={group name=sg, group size=4 by 2, "
            r"horizontal sep=48pt, "
            r"vertical sep=42pt}, height=5.5cm, width=6.5cm, "
            r"label style={font=\footnotesize}, "
            r"title style={font=\footnotesize\bfseries, yshift=-6pt}, "
            r"xmode=log, log basis x=10, xlabel={Parameters (M)}, minor tick num=1, "
            r"xmajorgrids=true, ymajorgrids=true, xminorgrids=true, yminorgrids=true, "
            r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}]"
        ))
        for panel_idx, (key, is_list, title, ylabel, axis_opts) in enumerate(PANELS):
            # Collected by name and drawn once beneath the figure; hung off a panel
            # it covered its neighbour's data.
            legend = (", legend style={font=\\footnotesize,fill=none,draw=none,"
                      "cells={anchor=west}}, legend columns=5, "
                      "legend to name=scalinglegend") if panel_idx == LEGEND_PANEL else ""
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
                # Entries must be emitted in the very panel that declares
                # ``legend to name``; split across panels they attach to an axis
                # with no named legend and render on top of its data instead.
                if panel_idx == LEGEND_PANEL:
                    label = model.replace("_", r"\_")
                    pic.append(NoEscape(rf"\addlegendentry{{{label}}}"))
        pic.append(NoEscape(r"\end{groupplot}"))
        pic.append(NoEscape(
            rf"\node[anchor=south, yshift=1.3cm, font=\large\bfseries] "
            rf"at (sg c2r1.north east) {{Regime: {REGIMES[PROTOCOL]}}};"
        ))
        pic.append(NoEscape(
            rf"\node[anchor=north, yshift=-1.0cm] at (sg c2r2.south east) "
            r"{\pgfplotslegendfromname{scalinglegend}};"
        ))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(output_file), clean_tex=False, compiler="pdflatex")
    print(f"Figure saved to: {output_file}.pdf")


if __name__ == "__main__":
    data = load_series(RUNS_DIR)
    if data:
        build_figure(data, OUTPUT_FILE)
    else:
        print("No finished size-sweep runs yet; nothing to plot.")
