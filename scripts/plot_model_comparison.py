"""Plot accuracy curves and conservation bars for all models across five protocols.

A protocol is a triple: how candidates are *generated* (beam search or sampling),
how they are *ordered* (by the best score the model gave a product, by how often
it produced it, or by its summed length-penalised probability over every
trajectory that reached it), and what counts as *the right answer* (the product
this test row records, or any product the split records for the row's reactant).
Two sampling columns share one generator and differ only in the ordering, which
separates a model's ability to propose the right product from its ability to rank
it first; the last two columns each change exactly one thing against the first,
so what each is worth can be read straight off the difference.

Every accuracy panel carries a dashed ceiling line: the best a deterministic
decoder can score under that column's ground truth.  The dataset answers one
reactant with several products where a mechanism branches, and a function of the
reactant returns one of them, so the recorded-product reading is capped below 1
(0.884 for step accuracy, 0.604 for the teacher-forced conjunction) and a Top-1
number is only legible against its own cap.  The branch-aware column is the same
predictions scored the other way, where the cap is 1 by construction.

Two models carry an empty slot, each for a structural reason rather than a
missing run.  FlowER has no beam column: its ODE is a one-shot map from noise to
a bond-electron matrix, with no sequential factorisation for a beam to extend.
FlowER also has no score column: every ODE draw leaves with weight 1.0, so it has
no per-candidate score to order by -- exactly the deficiency flower_discrete was
built to remove.  Discrete FlowER has no beam column for the same reason as
FlowER, but does rank by score.  Arrow Flow Matching fills all five: its moves are
sequential, so a beam has something to extend and a trajectory has an exact
log-probability to be ranked by -- and to be summed over, which is what the
marginal column needs.

Only the macro aggregation is plotted.  Micro is still computed and stored in
``metrics_*.json``; it weights every prediction equally, so steps whose decoder
happened to emit more candidates dominate it -- the very artefact the equalised
candidate budget exists to remove.
"""
import json
import sys
from pathlib import Path
from typing import Dict

from pylatex import Document, NoEscape, TikZ

from utils import composite_score
from scripts.style import (
    COMPARISON_SIZE, GAPS, MODEL_COLORS, MODEL_MARKS, MODEL_PATTERNS, MODELS,
    full_legend,
)

RUNS_DIR = Path("outputs/runs")
OUTPUT_FILE = Path("outputs/model_comparison")   # size suffix added at write time

#: Size ladder rung to plot.  Defaults to the equal-budget comparison size; pass a
#: size name on the command line to draw the same figure for another rung, which is
#: how a rung with complete protocol coverage can be plotted while others are still
#: being evaluated.
SIZE = sys.argv[1] if len(sys.argv) > 1 else COMPARISON_SIZE

#: The ``(decoder, ranking, ground truth, label)`` protocols, one column of panels
#: each.  Beam never appears under frequency ranking: it searches *for* the
#: highest-scoring candidates, so re-ordering its output by how often they arrived
#: would measure nothing the search did not already do.
#:
#: The last two columns are the two independent ways the first one is improved on,
#: kept separate rather than combined so that neither hides the other: column four
#: changes only the ordering of the very same beam, column five changes only what
#: the ordering is scored against.
PROTOCOLS = [
    ("beam", "score", "", "Beam"),
    ("sample", "score", "", "Sampling, by score"),
    ("sample", "frequency", "", "Sampling, by frequency"),
    ("beam", "marginal", "", r"Beam, by marginal probability"),
    ("beam", "score", "_branch", r"Beam, branch-aware ground truth"),
]

#: What each column does differently, spelled out under the figure.  The panels
#: are lettered row-major, so the columns cannot be named by letter; they are named
#: by the label in their own titles.
COLUMN_NOTES = [
    ("Beam",
     r"Beam search over the model's own decoder, each distinct product ranked by "
     r"the single highest-scoring trajectory that reached it. This is the "
     r"protocol the other beam columns are read against."),
    ("Sampling, by score",
     r"Candidates drawn independently from the model rather than searched for, "
     r"then ranked exactly as above. Against the first column this isolates what "
     r"the search itself is worth."),
    ("Sampling, by frequency",
     r"The same draws as the previous column, ranked instead by how many of them "
     r"landed on each product. The model's own scores are discarded, which is the "
     r"only rule available to a decoder that computes none."),
    ("Beam, by marginal probability",
     r"The same candidates as the first column, reordered. A product is reachable "
     r"by many trajectories -- most visibly by the orderings of one and the same "
     r"multiset of moves -- so its probability is the sum over them, not the "
     r"largest one; taking the largest discards that mass, and discards more of it "
     r"from the products with more routes in. Each trajectory is first divided by "
     r"a length penalty, since a score that sums one negative term per decision "
     r"otherwise prefers short trajectories for no reason beyond their being "
     r"short. Generation, model and ground truth are unchanged: the whole "
     r"difference from the first column is the ordering rule. That the sum is the "
     r"right quantity does not make it the better ranking, and measured here it is "
     r"not uniformly one: it pays where a decoder really does reach one product by "
     r"many distinct routes --- an enumerated joint assignment, an unordered "
     r"multiset of moves or arrows --- and costs where a beam instead holds near "
     r"duplicates of one route, whose mass it then double-counts."),
    ("Beam, branch-aware ground truth",
     r"The predictions and the ordering of the first column, scored differently. "
     r"The dataset's ground truth is set-valued -- 20.2\% of test steps sit on a "
     r"reactant that some other step carries to a different product -- and the "
     r"default metric reads it as if it were single-valued, so a deterministic "
     r"decoder is marked wrong for answering a branch point with the wrong one of "
     r"the data's own answers. Here a step counts as correct when the model "
     r"returns a product the split records for that reactant. Validity and "
     r"conservation are properties of a molecule, not of the ground truth, so "
     r"those rows repeat the first column exactly; only the accuracy rows and the "
     r"overall score move."),
]

#: Ceiling key per curve row: the highest Top-1 a deterministic decoder can reach
#: under the recorded-product reading.  Under the branch-aware reading every
#: ceiling is 1, so the line is drawn there too and simply sits at the top.
CEILINGS = {
    "step_accuracy": "step_ceiling",
    "pathway_accuracy": "pathway_ceiling",
    "forced_pathway_accuracy": "forced_pathway_ceiling",
}

BAR_GROUPS = [
    ("validity", "Validity"),
    ("electron", "Electron"),
    ("heavy_atom", "Atom"),
    ("proton", "Proton"),
]

#: Panel rows, in the same metric order as plot_params_vs_metrics so the two
#: figures can be read against each other.  The three top-k curves come first:
#: step accuracy, the recursive-rollout pathway accuracy FlowER reports, and the
#: teacher-forced pathway conjunction (every step handed its recorded reactant,
#: every step required correct -- capped at 0.6035 by branching in the data).
#: Then the validity/conservation bars under each scoring selection: all of a
#: step's predictions (``meank``) or only the one it reports (``top1``).
ROWS = [
    ("curve", "step_accuracy", "Step Accuracy", r"Top-$k$ Step Accuracy"),
    ("curve", "pathway_accuracy", "Pathway Accuracy", r"Top-$k$ Pathway Accuracy"),
    ("curve", "forced_pathway_accuracy", "Forced Pathway",
     r"Top-$k$ Teacher-Forced Pathway"),
    ("bars", "meank", "Fraction", r"Macro, mean over $k$"),
    ("bars", "top1", "Fraction", r"Macro, $k=1$"),
    ("composite", "", "Composite", "Overall score"),
]
#: Panel index carrying the shared model legend.  It rides the first panel, which
#: is a *curve* panel, so pgfplots draws each swatch the way that axis draws its
#: plots -- a line with the model's marker on it.  On a bar panel the swatches
#: come out as bar glyphs instead, which throws away the marker shape, and marker
#: shape is the second identity channel here: at ten series colour alone cannot
#: separate every pair.  Both panel builders can carry the legend, so this may
#: name any panel; what it must not do is name one that plots a subset of the
#: models, which is why the entries are declared from :data:`MODELS` instead.
LEGEND_PANEL = 0


def load_metrics(runs_dir: Path) -> Dict[str, Dict[str, dict]]:
    """Load each model's metrics under every protocol.

    Parameters
    ----------
    runs_dir : Path
        Directory containing one subdirectory per run.

    Returns
    -------
    Dict[str, Dict[str, dict]]
        ``{column: {model: metrics}}``, keyed by column rather than by run file,
        since two columns are drawn from the same run under different ground
        truths.  A model absent under a decoder simply has no entry, which is how
        FlowER's missing beam column is represented.
    """
    out: Dict[str, Dict[str, dict]] = {}
    for decode, ranking, suffix, _ in PROTOCOLS:
        found = {}
        for model in MODELS:
            path = (runs_dir / f"{model}_{SIZE}"
                    / f"metrics_{decode}_{ranking}.json")
            if path.exists():
                found[model] = json.loads(path.read_text())
        out[f"{decode}_{ranking}{suffix}"] = found
    return out


def create_document() -> Document:
    """Create a standalone LaTeX document configured for pgfplots groupplot."""
    doc = Document(documentclass="standalone", document_options="preview",
                   geometry_options={"margin": "0.5cm"})
    doc.packages.append(NoEscape(r"\usepackage{pgfplots}"))
    doc.packages.append(NoEscape(r"\pgfplotsset{compat=1.18}"))
    doc.packages.append(NoEscape(r"\usepgfplotslibrary{groupplots}"))
    doc.packages.append(NoEscape(r"\usetikzlibrary{patterns}"))
    for i, (r, g, b) in enumerate(MODEL_COLORS):
        doc.packages.append(NoEscape(rf"\definecolor{{modelcolor{i}}}{{RGB}}{{{r},{g},{b}}}"))
    return doc


def _legend_label(model: str) -> str:
    """Legend text for a model, flagging any protocol it structurally cannot fill."""
    name = f"{model}_{SIZE}".replace("_", r"\_")
    return rf"{name} ({GAPS[model]})" if model in GAPS else name


def _ceiling(metrics: Dict[str, dict], key: str, suffix: str) -> float | None:
    """The Top-1 ceiling of this row under this column's ground truth.

    Every model of a column measures the same ceiling, since it is a property of
    the split and not of any prediction, so the first run that carries it answers
    for the column.  Under the branch-aware reading a deterministic decoder can in
    principle satisfy every recorded continuation at once, so the ceiling is 1.

    Returns
    -------
    float or None
        The ceiling, or None for a row that has none or a run evaluated before the
        ceilings were recorded.
    """
    if key not in CEILINGS:
        return None
    if suffix:
        return 1.0
    return next(
        (run[CEILINGS[key]] for run in metrics.values() if CEILINGS[key] in run), None
    )


def add_curve_panel(
    pic, metrics: Dict[str, dict], key: str, suffix: str, ylabel: str, title: str,
    legend: bool,
) -> None:
    """Append a groupplot panel with one Top-k curve per model.

    Parameters
    ----------
    pic : pylatex.TikZ
        Active TikZ picture.
    metrics : Dict[str, dict]
        Metrics of the models present under this decoder.
    key : str
        Metrics key holding the 10-element Top-k list, before the ground-truth
        suffix.
    suffix : str
        ``""`` to score against the recorded product, ``"_branch"`` against any
        product the split records for the step's reactant.
    ylabel, title : str
        Axis label and panel title.
    legend : bool
        Whether this panel carries the shared model legend.
    """
    pic.append(NoEscape(
        rf"\nextgroupplot[xlabel={{Top-$k$}}, ylabel={{{ylabel}}}, title={{{title}}}, "
        r"xtick={1,2,...,10}, ymin=0, ymax=1.02, minor tick num=1, "
        r"xmajorgrids=true, ymajorgrids=true, xminorgrids=true, yminorgrids=true, "
        r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}, "
        rf"{_legend_style(legend)}]"
    ))
    # Before any data plot: see :func:`scripts.style.full_legend` for why.
    if legend:
        pic.append(NoEscape(full_legend(_legend_label)))
    # Drawn before the model curves so it never covers one, and kept out of the
    # legend, which is declared by hand from the model list.  The segment spans
    # only the neighbourhood of ``k = 1`` because that is the whole of what it
    # bounds: a Top-2 number is free to exceed the Top-1 ceiling, and does, so a
    # rule drawn the full width of the axis would read as a cap on the curve
    # rather than on its first point.
    ceiling = _ceiling(metrics, key, suffix)
    if ceiling is not None:
        pic.append(NoEscape(
            r"\addplot [black, densely dashed, line width=0.9pt, forget plot] "
            rf"coordinates {{(0.6,{ceiling:.4f}) (2.4,{ceiling:.4f})}};"
        ))
        pic.append(NoEscape(
            rf"\node[anchor=west, font=\tiny, inner sep=2pt] "
            rf"at (axis cs:2.4,{ceiling:.4f}) {{{ceiling:.4f}}};"
        ))
    scored = f"{key}{suffix}"
    for model in sorted(metrics):
        index = MODELS.index(model)
        coords = " ".join(f"({k + 1},{v:.4f})" for k, v in enumerate(metrics[model][scored]))
        # Marker shape is a second identity channel: at nine series colour alone
        # cannot separate every pair, so each model keeps its own mark throughout.
        pic.append(NoEscape(
            rf"\addplot [color=modelcolor{index}, mark={MODEL_MARKS[index]}, "
            rf"mark size=1.6pt, thick] coordinates {{{coords}}};"
        ))


def _legend_style(legend: bool) -> str:
    """Axis options that make a panel collect the shared legend, or nothing."""
    return (
        r"legend style={font=\footnotesize,fill=none,draw=none,/tikz/every even column/"
        r".append style={column sep=8pt}}, legend columns=3, legend to name=grouplegend, "
        if legend else ""
    )


def _panel_label(index: int) -> str:
    """Panel labels ``a``..``z``, then ``aa``, ``ab``, ...

    Six rows of five columns is thirty panels, which runs off the end of the
    alphabet and, taken as a raw character offset, straight into ``{`` and ``}``
    -- braces that close the title group they sit in and take the figure down
    with them.  Bijective base 26 keeps the labels legible past that point.
    """
    label = ""
    while True:
        label = chr(ord("a") + index % 26) + label
        index = index // 26 - 1
        if index < 0:
            return label


#: Width the column key is typeset into.  Five 6.5 cm panels separated by 52 pt
#: span about 38 cm; the key is set a little narrower so it reads as a block
#: belonging to the figure rather than as a rule across its full width.
_NOTE_WIDTH = "36cm"


def _column_key() -> str:
    """Typeset the paragraph that says what separates the columns.

    A reader meeting five columns of the same six rows has no way to tell which
    differences are the model's and which are the protocol's, and the panel
    titles have room for a name only.  The key spells out, per column, the one
    thing it changes against the first, so every column can be read as a
    controlled comparison rather than as another bar to eyeball.

    Returns
    -------
    str
        LaTeX for the node's body.
    """
    rows = r" \\[2pt] ".join(
        rf"\textbf{{{label}}} & {note}" for label, note in COLUMN_NOTES
    )
    return (
        r"\footnotesize\textbf{Reading the columns.}\ Every column scores the same "
        r"trained models on the same test split. What changes between them is how "
        r"candidates are generated, how they are ordered, and what counts as the "
        r"right answer --- never the model or its weights. "
        r"\textbf{Dashed segment at $k = 1$:} the highest Top-1 a deterministic "
        r"decoder can reach in that panel, so the leftmost point of every curve is "
        r"read against it rather than against 1. A decoder is a function of its "
        r"input, so where the data records several products for one reactant it "
        r"can satisfy only one of them; the recorded-product columns are therefore "
        r"capped below 1 (0.8840 for step accuracy, 0.6035 for the teacher-forced "
        r"conjunction, 1.0000 for the rollout, which needs only its endpoint to "
        r"match). It bounds $k = 1$ only --- a Top-2 number may exceed it, and a "
        r"\emph{sampling} decoder may exceed it even at $k = 1$, by answering two "
        r"occurrences of one reactant differently, which is inconsistency rather "
        r"than accuracy."
        r"\par\medskip"
        r"\begin{tabular}{@{}p{5.4cm}p{29.6cm}@{}}"
        rf"{rows}"
        r"\end{tabular}"
    )


def _pattern(index: int) -> str:
    """Pattern overlay for a model's bars, or nothing for the solid slot."""
    name = MODEL_PATTERNS[index]
    return (rf", postaction={{pattern={name}, pattern color=white}}" if name else "")


def add_bar_panel(
    pic, metrics: Dict[str, dict], selection: str, suffix: str, ylabel: str,
    title: str, legend: bool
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
        reported one, ``"composite"`` for the single overall score.
    suffix : str
        Ground-truth reading, read by the composite score only: validity and
        conservation are properties of a molecule and do not depend on it.
    ylabel, title : str
        Axis label and panel title.
    legend : bool
        Whether this panel carries the shared model legend.
    """
    # The bar width follows the full model list, not the models present in this
    # panel, so a model missing under one decoder leaves a visible gap rather than
    # silently widening its neighbours.
    bar_width = 0.6 / len(MODELS)
    pic.append(NoEscape(
        # ``ybar``'s default 2pt inter-bar gap widens a group of nine bars to nearly
        # the group spacing, merging neighbouring groups; abutting them keeps each
        # group a compact block.  The default symbolic-coord margin is narrower than
        # half a group and clips the outermost bars, hence the enlarged x limits.
        rf"\nextgroupplot[ybar=1pt, bar width={bar_width:.3f}cm, ylabel={{{ylabel}}}, "
        rf"title={{{title}}}, "
        rf"symbolic x coords={{{'Overall' if selection == 'composite' else ','.join(label for _, label in BAR_GROUPS)}}}, xtick=data, "
        r"enlarge x limits=0.25, ymin=0, ymax=1.05, ytick={0,0.2,0.4,0.6,0.8,1}, "
        r"ymajorgrids=true, yminorgrids=true, minor y tick num=1, "
        r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}, "
        rf"{_legend_style(legend)}]"
    ))
    # Before any data plot: see :func:`scripts.style.full_legend` for why the
    # order matters.
    if legend:
        pic.append(NoEscape(full_legend(_legend_label)))
    for model in sorted(metrics):
        index = MODELS.index(model)
        if selection == "composite":
            coords = f"(Overall,{composite_score(metrics[model], suffix):.4f})"
        else:
            coords = " ".join(
                f"({label},{metrics[model][f'{key}_macro_{selection}']:.4f})"
                for key, label in BAR_GROUPS
            )
        pic.append(NoEscape(
            rf"\addplot [fill=modelcolor{index}, draw=modelcolor{index}{_pattern(index)}] "
            rf"coordinates {{{coords}}};"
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
            rf"\begin{{groupplot}}[group style={{group name=g, "
            rf"group size={len(PROTOCOLS)} by {len(ROWS)}, "
            r"horizontal sep=52pt, vertical sep=62pt}, "
            r"height=6cm, width=6.5cm, label style={font=\footnotesize}, "
            # Two-line, centred titles keep the long protocol label from running
            # into the neighbouring column.
            r"title style={font=\footnotesize\bfseries, align=center, yshift=-2pt}]"
        ))
        panel = 0
        for kind, key, ylabel, title in ROWS:
            for decode, ranking, suffix, label in PROTOCOLS:
                found = metrics[f"{decode}_{ranking}{suffix}"]
                full_title = rf"{_panel_label(panel)}) {title}\\{label}"
                # The legend rides on one panel only; every other panel repeats
                # the same models in the same colours.
                carries = panel == LEGEND_PANEL
                if kind == "curve":
                    add_curve_panel(pic, found, key, suffix, ylabel, full_title, carries)
                else:
                    add_bar_panel(
                        pic, found, "composite" if kind == "composite" else key,
                        suffix, ylabel, full_title, carries,
                    )
                panel += 1
        pic.append(NoEscape(r"\end{groupplot}"))
        # The column key and the title stack upward off the first row, each
        # anchored to the one below it, so neither has to be positioned by a
        # hand-tuned offset that a change in wording would invalidate.
        middle = (len(PROTOCOLS) + 1) // 2
        pic.append(NoEscape(
            rf"\node[anchor=south, yshift=1.0cm, text width={_NOTE_WIDTH}, align=left] "
            rf"(colkey) at (g c{middle}r1.north) {{{_column_key()}}};"
        ))
        pic.append(NoEscape(
            rf"\node[anchor=south, yshift=0.3cm, font=\large\bfseries] "
            rf"at (colkey.north) {{Model size: {SIZE}}};"
        ))
        # Anchored under the *last* row, so adding a row cannot push the panels
        # into the legend.
        pic.append(NoEscape(
            rf"\node[anchor=north, yshift=-1.1cm] at (g c{middle}r{len(ROWS)}.south) "
            r"{\pgfplotslegendfromname{grouplegend}};"
        ))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(output_file), clean_tex=False, compiler="pdflatex")
    print(f"Figure saved to: {output_file}.pdf")


if __name__ == "__main__":
    data = load_metrics(RUNS_DIR)
    if any(data.values()):
        build_figure(data, Path(f"{OUTPUT_FILE}_{SIZE}"))
    else:
        print("No base-size runs yet; nothing to plot.")
