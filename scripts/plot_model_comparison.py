"""Plot accuracy curves and conservation bars for all models across three protocols.

A protocol is a pair: how candidates are *generated* (beam search or sampling)
and how they are *ordered* (by the model's own per-candidate score, or by how
often it produced each one).  The two sampling columns share one generator and
differ only in the ordering, which separates a model's ability to propose the
right product from its ability to rank it first.

Two models carry an empty slot, each for a structural reason rather than a
missing run.  FlowER has no beam column: its ODE is a one-shot map from noise to
a bond-electron matrix, with no sequential factorisation for a beam to extend.
FlowER also has no score column: every ODE draw leaves with weight 1.0, so it has
no per-candidate score to order by -- exactly the deficiency flower_discrete was
built to remove.  Discrete FlowER has no beam column for the same reason as
FlowER, but does rank by score.

Only the macro aggregation is plotted.  Micro is still computed and stored in
``metrics_*.json``; it weights every prediction equally, so steps whose decoder
happened to emit more candidates dominate it -- the very artefact the equalised
candidate budget exists to remove.
"""
import json
from pathlib import Path
from typing import Dict

from pylatex import Document, NoEscape, TikZ

from scripts.style import COMPARISON_SIZE, MODEL_COLORS, MODELS

RUNS_DIR = Path("outputs/runs")
OUTPUT_FILE = Path("outputs/model_comparison")

#: The (decoder, ranking) protocols, one column of panels each.  Beam appears
#: under score ranking only: it searches *for* the highest-scoring candidates, so
#: re-ordering its output by frequency would measure nothing the search did not.
PROTOCOLS = [
    ("beam", "score", "Beam"),
    ("sample", "score", "Sampling, by score"),
    ("sample", "frequency", "Sampling, by frequency"),
]

BAR_GROUPS = [
    ("validity", "Validity"),
    ("electron", "Electron"),
    ("heavy_atom", "Atom"),
    ("proton", "Proton"),
]

#: Panel rows.  The two top-k curves come first -- step accuracy, then the
#: recursive-rollout pathway accuracy FlowER reports -- followed by the
#: validity/conservation bars under each scoring selection: all of a step's
#: predictions (``meank``) or only the one it reports (``top1``).
ROWS = [
    ("curve", "step_accuracy", "Step Accuracy", r"Top-$k$ Step Accuracy"),
    ("curve", "pathway_accuracy", "Pathway Accuracy", r"Top-$k$ Pathway Accuracy"),
    ("bars", "meank", "Fraction", r"Macro, mean over $k$"),
    ("bars", "top1", "Fraction", r"Macro, $k=1$"),
]
#: Panel index carrying the shared model legend.
LEGEND_PANEL = 6


def load_metrics(runs_dir: Path) -> Dict[str, Dict[str, dict]]:
    """Load each model's metrics under every protocol.

    Parameters
    ----------
    runs_dir : Path
        Directory containing one subdirectory per run.

    Returns
    -------
    Dict[str, Dict[str, dict]]
        ``{decode: {model: metrics}}``.  A model absent under a decoder simply has
        no entry, which is how FlowER's missing beam column is represented.
    """
    out: Dict[str, Dict[str, dict]] = {}
    for decode, ranking, _ in PROTOCOLS:
        found = {}
        for model in MODELS:
            path = (runs_dir / f"{model}_{COMPARISON_SIZE}"
                    / f"metrics_{decode}_{ranking}.json")
            if path.exists():
                found[model] = json.loads(path.read_text())
        out[f"{decode}_{ranking}"] = found
    return out


def create_document() -> Document:
    """Create a standalone LaTeX document configured for pgfplots groupplot."""
    doc = Document(documentclass="standalone", document_options="preview",
                   geometry_options={"margin": "0.5cm"})
    doc.packages.append(NoEscape(r"\usepackage{pgfplots}"))
    doc.packages.append(NoEscape(r"\pgfplotsset{compat=1.18}"))
    doc.packages.append(NoEscape(r"\usepgfplotslibrary{groupplots}"))
    for i, (r, g, b) in enumerate(MODEL_COLORS):
        doc.packages.append(NoEscape(rf"\definecolor{{modelcolor{i}}}{{RGB}}{{{r},{g},{b}}}"))
    return doc


#: Why a model is missing from a protocol column, shown in the legend so an empty
#: slot reads as a property of the model rather than as a run that failed.
GAPS = {
    "flower": "no beam, no score",
    "flower_discrete": "no beam",
}


def _legend_label(model: str) -> str:
    """Legend text for a model, flagging any protocol it structurally cannot fill."""
    name = f"{model}_{COMPARISON_SIZE}".replace("_", r"\_")
    return rf"{name} ({GAPS[model]})" if model in GAPS else name


def add_curve_panel(pic, metrics: Dict[str, dict], key: str, ylabel: str, title: str) -> None:
    """Append a groupplot panel with one Top-k curve per model.

    Parameters
    ----------
    pic : pylatex.TikZ
        Active TikZ picture.
    metrics : Dict[str, dict]
        Metrics of the models present under this decoder.
    key : str
        Metrics key holding the 10-element Top-k list.
    ylabel, title : str
        Axis label and panel title.
    """
    pic.append(NoEscape(
        rf"\nextgroupplot[xlabel={{Top-$k$}}, ylabel={{{ylabel}}}, title={{{title}}}, "
        r"xtick={1,2,...,10}, ymin=0, ymax=1.02, minor tick num=1, "
        r"xmajorgrids=true, ymajorgrids=true, xminorgrids=true, yminorgrids=true, "
        r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}]"
    ))
    for model in sorted(metrics):
        coords = " ".join(f"({k + 1},{v:.4f})" for k, v in enumerate(metrics[model][key]))
        pic.append(NoEscape(
            rf"\addplot [color=modelcolor{MODELS.index(model)}, mark=*, mark size=1pt, "
            rf"thick] coordinates {{{coords}}};"
        ))


def add_bar_panel(
    pic, metrics: Dict[str, dict], selection: str, ylabel: str, title: str, legend: bool
) -> None:
    """Append a grouped bar panel of validity and the three conservation checks.

    Parameters
    ----------
    pic : pylatex.TikZ
        Active TikZ picture.
    metrics : Dict[str, dict]
        Metrics of the models present under this decoder.
    selection : str
        ``"meank"`` to score all of a step's predictions, ``"top1"`` only the
        reported one.
    ylabel, title : str
        Axis label and panel title.
    legend : bool
        Whether this panel carries the shared model legend.
    """
    # The bar width follows the full model list, not the models present in this
    # panel, so a model missing under one decoder leaves a visible gap rather than
    # silently widening its neighbours.
    bar_width = 0.6 / len(MODELS)
    legend_style = (
        r"legend style={font=\tiny,fill=none,draw=none}, legend pos=outer north east, "
        if legend else ""
    )
    pic.append(NoEscape(
        # ``ybar``'s default 2pt inter-bar gap widens a group of nine bars to nearly
        # the group spacing, merging neighbouring groups; abutting them keeps each
        # group a compact block.  The default symbolic-coord margin is narrower than
        # half a group and clips the outermost bars, hence the enlarged x limits.
        rf"\nextgroupplot[ybar=0pt, bar width={bar_width:.3f}cm, ylabel={{{ylabel}}}, "
        rf"title={{{title}}}, "
        rf"symbolic x coords={{{','.join(label for _, label in BAR_GROUPS)}}}, xtick=data, "
        r"enlarge x limits=0.25, ymin=0, ymax=1.05, ytick={0,0.2,0.4,0.6,0.8,1}, "
        r"ymajorgrids=true, yminorgrids=true, minor y tick num=1, "
        r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}, "
        rf"{legend_style}]"
    ))
    for model in sorted(metrics):
        index = MODELS.index(model)
        coords = " ".join(
            f"({label},{metrics[model][f'{key}_macro_{selection}']:.4f})"
            for key, label in BAR_GROUPS
        )
        entry = rf"\addlegendentry{{{_legend_label(model)}}};" if legend else ""
        pic.append(NoEscape(
            rf"\addplot [fill=modelcolor{index}, draw=modelcolor{index}] "
            rf"coordinates {{{coords}}};{entry}"
        ))


def build_figure(metrics: Dict[str, Dict[str, dict]], output_file: Path) -> None:
    """Assemble the beam-vs-sampling groupplot figure and compile it to a PDF.

    Parameters
    ----------
    metrics : Dict[str, Dict[str, dict]]
        ``{decode: {model: metrics}}`` from :func:`load_metrics`.
    output_file : Path
        Destination path (without extension) for the .tex/.pdf output.
    """
    doc = create_document()
    with doc.create(TikZ()) as pic:
        pic.append(NoEscape(r"\pgfplotsset{every tick label/.append style={font=\footnotesize}}"))
        pic.append(NoEscape(
            rf"\begin{{groupplot}}[group style={{group size={len(PROTOCOLS)} by {len(ROWS)}, "
            r"horizontal sep=60pt, vertical sep=45pt}, "
            r"height=6cm, width=6.5cm, label style={font=\footnotesize}, "
            r"title style={font=\footnotesize\bfseries, yshift=-6pt}]"
        ))
        panel = 0
        for kind, key, ylabel, title in ROWS:
            for decode, ranking, label in PROTOCOLS:
                found = metrics[f"{decode}_{ranking}"]
                full_title = f"{chr(ord('a') + panel)}) {title} --- {label}"
                if kind == "curve":
                    add_curve_panel(pic, found, key, ylabel, full_title)
                else:
                    # The legend rides on one bar panel only; every other panel
                    # repeats the same models in the same colours.
                    add_bar_panel(
                        pic, found, key, ylabel, full_title,
                        legend=(panel == LEGEND_PANEL),
                    )
                panel += 1
        pic.append(NoEscape(r"\end{groupplot}"))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(output_file), clean_tex=False, compiler="pdflatex")
    print(f"Figure saved to: {output_file}.pdf")


if __name__ == "__main__":
    data = load_metrics(RUNS_DIR)
    if any(data.values()):
        build_figure(data, OUTPUT_FILE)
    else:
        print("No base-size runs yet; nothing to plot.")
