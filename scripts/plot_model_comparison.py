"""Plot Top-k accuracy curves and conservation bar chart for all trained models."""
import json
from pathlib import Path
from typing import Dict, List

from pylatex import Document, NoEscape, TikZ

RUNS_DIR = Path("outputs/runs")
OUTPUT_FILE = Path("outputs/model_comparison")

#: Canonical models (sorted); the base-size run of each is the comparison entry.
MODELS = [
    "electro", "flower", "graph2smiles", "mechllama",
    "mecht5", "molecular_transformer", "reactron", "reactron_faithful",
]

MODEL_COLORS = [
    (42, 120, 214), (27, 175, 122), (237, 161, 0), (0, 131, 0),
    (74, 58, 167), (227, 73, 72), (232, 123, 164), (235, 104, 52),
]

BAR_GROUPS = [
    ("validity", "Validity"),
    ("electron", "Electron"),
    ("heavy_atom", "Atom"),
    ("proton", "Proton"),
]

#: The four scoring protocols, one bar panel each: predictions pooled with equal
#: weight per prediction (micro) or per step (macro), scoring either all of a
#: step's predictions (meank) or only the reported one (top1).
BAR_PANELS = [
    ("micro", "meank", "c) Micro, mean over $k$"),
    ("macro", "meank", "d) Macro, mean over $k$"),
    ("micro", "top1", r"e) Micro, $k=1$"),
    ("macro", "top1", r"f) Macro, $k=1$"),
]


def load_metrics(runs_dir: Path) -> Dict[str, dict]:
    """Load metrics.json for every model directory under ``runs_dir``.

    Parameters
    ----------
    runs_dir : Path
        Directory containing one subdirectory per model, each holding a
        ``metrics.json`` file.

    Returns
    -------
    Dict[str, dict]
        Mapping from model name to its parsed metrics dictionary.
    """
    out = {}
    for model in MODELS:
        path = runs_dir / f"{model}_base" / "metrics.json"
        if path.exists():
            out[model] = json.loads(path.read_text())
    return out


def create_document(n_models: int) -> Document:
    """Create a standalone LaTeX document configured for pgfplots groupplot.

    Parameters
    ----------
    n_models : int
        Number of models to define colors for.

    Returns
    -------
    Document
        pylatex Document with pgfplots/groupplots packages and model colors.
    """
    doc = Document(documentclass="standalone", document_options="preview",
                    geometry_options={"margin": "0.5cm"})
    doc.packages.append(NoEscape(r"\usepackage{pgfplots}"))
    doc.packages.append(NoEscape(r"\pgfplotsset{compat=1.18}"))
    doc.packages.append(NoEscape(r"\usepgfplotslibrary{groupplots}"))
    for i in range(n_models):
        r, g, b = MODEL_COLORS[i % len(MODEL_COLORS)]
        doc.packages.append(NoEscape(rf"\definecolor{{modelcolor{i}}}{{RGB}}{{{r},{g},{b}}}"))
    return doc


def add_topk_subplot(pic, models: List[str], metrics: Dict[str, dict],
                      key: str, ylabel: str, title: str) -> None:
    """Append one groupplot panel with Top-k curves for all models.

    Parameters
    ----------
    pic : pylatex.TikZ
        Active TikZ picture to append LaTeX commands to.
    models : List[str]
        Model names in plotting order.
    metrics : Dict[str, dict]
        Parsed metrics keyed by model name.
    key : str
        Metrics dictionary key holding the 10-element Top-k list.
    ylabel : str
        Y-axis label.
    title : str
        Panel title.
    """
    pic.append(NoEscape(
        rf"\nextgroupplot[xlabel={{Top-$k$}}, ylabel={{{ylabel}}}, title={{{title}}}, "
        r"xtick={1,2,...,10}, minor tick num=1, xmajorgrids=true, ymajorgrids=true, "
        r"xminorgrids=true, yminorgrids=true, grid style={dashed,opacity=0.3}, "
        r"minor grid style={dotted,opacity=0.2}]"
    ))
    for model in models:
        ci = MODELS.index(model)
        coords = " ".join(f"({k + 1},{v:.4f})" for k, v in enumerate(metrics[model][key]))
        pic.append(NoEscape(
            rf"\addplot [color=modelcolor{ci}, mark=*, mark size=1pt, thick] "
            rf"coordinates {{{coords}}};"
        ))


def add_conservation_subplot(
    pic, models: List[str], metrics: Dict[str, dict],
    aggregation: str, selection: str, title: str, legend: bool,
) -> None:
    """Append one grouped bar-chart panel of validity and conservation.

    Parameters
    ----------
    pic : pylatex.TikZ
        Active TikZ picture to append LaTeX commands to.
    models : List[str]
        Model names in plotting order.
    metrics : Dict[str, dict]
        Parsed metrics keyed by model name.
    aggregation, selection : str
        Scoring protocol selecting the ``{metric}_{aggregation}_{selection}`` keys.
    title : str
        Panel title.
    legend : bool
        Whether this panel carries the shared model legend.
    """
    group_labels = ",".join(label for _, label in BAR_GROUPS)
    bar_width = 0.6 / len(models)
    legend_style = (
        r"legend style={font=\tiny,fill=none,draw=none}, legend pos=outer north east, "
        if legend else ""
    )
    pic.append(NoEscape(
        # ``ybar``'s default 2pt inter-bar gap widens a group of eight bars to nearly
        # the group spacing, merging neighbouring groups; abutting the bars keeps each
        # group a compact block.
        rf"\nextgroupplot[ybar=0pt, bar width={bar_width:.3f}cm, ylabel={{Fraction}}, "
        rf"title={{{title}}}, "
        rf"symbolic x coords={{{group_labels}}}, xtick=data, "
        # The default symbolic-coord margin is narrower than half a bar group, which
        # clips the outermost bar of the outermost groups (electro's Validity, and
        # reactron_faithful's Proton) against the axis border.  Bars are also anchored
        # at zero rather than at the smallest value, so a low bar stays a readable
        # column instead of a sliver, and ymax leaves the 1.0 bars clear of the frame.
        r"enlarge x limits=0.25, ymin=0, ymax=1.05, ytick={0,0.2,0.4,0.6,0.8,1}, "
        r"ymajorgrids=true, yminorgrids=true, minor y tick num=1, "
        r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}, "
        rf"{legend_style}]"
    ))
    for model in models:
        ci = MODELS.index(model)
        coords = " ".join(
            f"({label},{metrics[model][f'{key}_{aggregation}_{selection}']:.4f})"
            for key, label in BAR_GROUPS
        )
        entry = rf"\addlegendentry{{{model.replace('_', r'\_')}}};" if legend else ""
        pic.append(NoEscape(
            rf"\addplot [fill=modelcolor{ci}, draw=modelcolor{ci}] coordinates {{{coords}}};{entry}"
        ))


def build_figure(metrics: Dict[str, dict], output_file: Path) -> None:
    """Assemble the six-panel groupplot figure and compile it to a PDF.

    Parameters
    ----------
    metrics : Dict[str, dict]
        Parsed metrics keyed by model name.
    output_file : Path
        Destination path (without extension) for the .tex/.pdf output.
    """
    models = sorted(metrics)
    # Always define all model colours (keyed by the fixed MODELS order) so the
    # colour of each model is identical to plot_params_vs_metrics regardless of how
    # many models are present in this run.
    doc = create_document(len(MODELS))

    with doc.create(TikZ()) as pic:
        pic.append(NoEscape(r"\pgfplotsset{every tick label/.append style={font=\footnotesize}}"))
        pic.append(NoEscape(
            r"\begin{groupplot}[group style={group size=3 by 2, horizontal sep=55pt, "
            r"vertical sep=45pt}, "
            r"height=6cm, width=6.5cm, label style={font=\footnotesize}, "
            r"title style={font=\footnotesize\bfseries, yshift=-6pt}]"
        ))
        add_topk_subplot(pic, models, metrics, "step_accuracy",
                          "Step Accuracy", "a) Top-$k$ Step Accuracy")
        add_topk_subplot(pic, models, metrics, "pathway_accuracy",
                          "Pathway Accuracy", "b) Top-$k$ Pathway Accuracy")
        # The legend rides on the top-right panel only; the other three bar panels
        # repeat the same eight models in the same colours.
        for i, (aggregation, selection, title) in enumerate(BAR_PANELS):
            add_conservation_subplot(
                pic, models, metrics, aggregation, selection, title, legend=(i == 0)
            )
        pic.append(NoEscape(r"\end{groupplot}"))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(output_file), clean_tex=False, compiler="pdflatex")
    print(f"Figure saved to: {output_file}.pdf")


if __name__ == "__main__":
    data = load_metrics(RUNS_DIR)
    if data:
        build_figure(data, OUTPUT_FILE)
    else:
        print("No base-size runs yet; nothing to plot.")
