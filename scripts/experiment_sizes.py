#!/usr/bin/env python3
"""The model-size sweep: every model at five parameter budgets, 100 epochs.

Each model is trained at sizes nano < micro < mini < small < base (base is the
canonical ~20M config), then evaluated on the full test split.  Runs are named
``{model}_{size}`` under ``outputs/runs``.  Small sizes of the lighter models
train on the A100 queue, everything else on the H200 queue; both queues are
defined in :mod:`scripts.utils`.  A model in ``MULTI_GPU`` (Arrow Flow Matching)
instead trains data-parallel on the four GPUs of one fast-queue node, for the
epochs its config sets, and is evaluated in separate jobs once it has trained.

The figures of the sweep are drawn into ``outputs/experiment_sizes``: the
parameters-against-metrics figure under each regime a run is evaluated in, and
the model comparison at each rung of the ladder.

Run from the repository root::

    python -m scripts.experiment_sizes                  # train and evaluate everything
    python -m scripts.experiment_sizes afm:mini         # one model at one width
    python -m scripts.experiment_sizes afm --eval-only  # rescore existing checkpoints
    python -m scripts.experiment_sizes afm:nano --eval-only --after 123   # once job 123 has ended
    python -m scripts.experiment_sizes --report-only    # redraw every figure
    python -m scripts.experiment_sizes --param-scan     # parameter count of every rung
"""
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Dict, List

import hydra
from hydra import compose, initialize
from pylatex import Document, NoEscape, TikZ

from data import load_steps
from utils import composite_score
from scripts.utils import (
    AFTER_FLAG, EVAL, EVAL_ONLY_FLAG, GAPS, GPU, MAX_EPOCHS, MEM, MODEL_COLORS, MODEL_MARKS, MODEL_PATTERNS, MODELS,
    MULTI_GPU, MULTI_LINKS, REPORT_ONLY_FLAG, SIZE_NAMES, SIZES, TRAIN_A100, TRAIN_H200, TRAIN_MULTI, full_legend,
    output_dir, submit,
)

#: Flag that prints the parameter count of every rung instead of submitting.
PARAM_SCAN_FLAG = "--param-scan"
RUNS_DIR = Path("outputs/runs")
#: Where the figures of this experiment go.
NAME = "experiment_sizes"
#: The regimes the scaling figure is drawn under: the protocols a run is scored
#: in, plus the branch-aware reading of the beam one, which shares its metrics
#: file and differs only in the key suffix it reads.
SCALING_REGIMES = ("beam_score", "beam_marginal", "sample_score", "sample_frequency", "beam_score_branch")

#: Sizes the lighter models train at on the A100 queue.  The ``*fast`` queues
#: cap at 4 h wall-clock, far too short for 100 epochs, so every training run goes
#: to a long queue.
SMALL_SIZES = {"nano", "micro", "mini"}
#: Models routed to H200 at EVERY size: reactron (compile-tuned, crawls on A100 at
#: ~7 h/epoch vs ~15 min), the transformer/LM models (long sequences / attention)
#: whose micro+ sizes OOM the 40 GB A100 even at reduced batch, and afm, whose
#: roll-out holds a beam of running states and their O(N^2) attention at once.
#: The lighter electro/flower/reactron_faithful keep their small sizes on A100.
H200_ONLY = {"reactron", "molecular_transformer", "graph2smiles", "mecht5",
             "mechllama", "afm"}
#: Jobs per training run.  The H200 queue's 21-day limit covers 100 epochs in one
#: job on every model, so no chaining is needed; the machinery is kept at one link
#: because a job killed for any other reason still resumes from ``last.ckpt``.
CHAIN_LINKS = 1

#: The (decoder, ranking) protocols an eval sweep covers.  Sampling is scored
#: under both ranking rules from the same generator, which is what separates "how
#: candidates are made" from "how they are ordered".  Beam is never scored by
#: frequency: it searches *for* the highest-scoring candidates, so ranking the
#: result by how often they arrived would measure nothing the search did not
#: already do.  It is scored by ``marginal`` as well as by ``score``, which
#: re-orders the very same beam by the summed length-penalised probability of
#: every trajectory that reached each product instead of by the best single one.
PROTOCOLS = (
    ("beam", "score"),
    ("sample", "score"),
    ("sample", "frequency"),
    ("beam", "marginal"),
)
SAMPLING_ONLY = {"flower", "flower_discrete"}
#: Models with no per-candidate score, which can only ever rank by frequency.
FREQUENCY_ONLY = {"flower"}


def train_queue(model: str, size: str) -> tuple[str, str]:
    """The queue a training run of this model and size belongs on.

    Parameters
    ----------
    model, size : str
        Sweep coordinates, as keyed by :data:`SIZES`.

    Returns
    -------
    tuple of str
        ``(partition, walltime)`` from :mod:`scripts.utils`.
    """
    small = size in SMALL_SIZES and model not in H200_ONLY
    return TRAIN_A100 if small else TRAIN_H200




def _jobs(args: list[str]) -> list[tuple[str, str]]:
    """Expand CLI args into ``(model, size)`` jobs.

    An arg is either a model name (all its sizes) or ``model:size`` (one size),
    the latter for resubmitting an individual failed run.  No args = every job.
    """
    if not args:
        return [(m, s) for m in SIZES for s in SIZES[m]]
    jobs = []
    for arg in args:
        if ":" in arg:
            model, size = arg.split(":", 1)
            jobs.append((model, size))
        else:
            jobs.extend((arg, s) for s in SIZES[arg])
    return jobs


def _decode_jobs(jobs: list[tuple[str, str]], eval_only: bool) -> list[tuple[str, str, str, str]]:
    """Expand ``(model, size)`` jobs with the decoder each one has to be scored under.

    A standalone eval gets one job per decoder rather than both in sequence: an
    eval is a full test-split sweep plus a rollout, so the slowest model would run
    past the partition's wall-clock cap if it had to do both.  A training job runs
    the training and then evaluates once under the model's configured decoder.

    Parameters
    ----------
    jobs : list of (model, size)
        Expanded jobs from :func:`_jobs`.
    eval_only : bool
        Whether this is a standalone evaluation sweep.

    Returns
    -------
    list of (model, size, decode)
        One entry per SLURM job to submit.
    """
    if not eval_only:
        return [
            (model, size, "sample" if model in SAMPLING_ONLY else "beam",
             "frequency" if model in FREQUENCY_ONLY else "score")
            for model, size in jobs
        ]
    return [
        (model, size, decode, ranking)
        for model, size in jobs
        for decode, ranking in PROTOCOLS
        if not (decode == "beam" and model in SAMPLING_ONLY)
        and not (ranking != "frequency" and model in FREQUENCY_ONLY)
    ]


# ---------------------------------------------------------------------------
# Parameters against metrics
# ---------------------------------------------------------------------------
#
# One dotted line per model across its five sizes, in eight panels: Top-1 step
# accuracy, Top-1 pathway accuracy, the teacher-forced pathway, validity, the
# three conservation metrics and the overall score.  Each model keeps the colour
# it has in the model comparison.  Only the runs that have finished so far are
# plotted, so it can be redrawn continuously as jobs complete.
#
# A scaling plot needs one measurement per model per size, so it fixes a single
# regime rather than multiplying every panel by three.  The regime is named in the
# figure title and in the output filename, because a curve means nothing without
# knowing how its candidates were generated and ordered.  A regime may name the
# ground truth it is scored against by ending in ``_branch``: the same run, read
# against every product the split records for a step's reactant.


def regime_parts(regime: str) -> tuple[str, str]:
    """Split a regime into its ground-truth suffix and its ``{decode}_{ranking}`` protocol."""
    suffix = "_branch" if regime.endswith("_branch") else ""
    return suffix, regime[: len(regime) - len(suffix)]


#: Human-readable regime names, keyed by protocol.
REGIMES = {
    "beam_score": "Beam search, ranked by score",
    "beam_marginal": "Beam search, ranked by marginal probability",
    "sample_score": "Sampling, ranked by score",
    "sample_frequency": "Sampling, ranked by frequency",
}

#: How the ground truth is described in the title, keyed by suffix.
GROUND_TRUTH = {
    "": "recorded product",
    "_branch": "any product the split records for the reactant",
}

#: Panel that declares and collects the shared legend.  The style and the entries
#: must name the same panel, or the entries land on a different axis.
SCALING_LEGEND_PANEL = 0


def _scaling_label(model: str) -> str:
    """Legend text for a model, flagging any regime it structurally cannot fill.

    Named identically to the comparison figure's labels, minus the size suffix
    that figure carries, so the two legends list the same models in the same
    colours and a reader moving between them is not re-learning the key.
    """
    name = model.replace("_", r"\_")
    return rf"{name} ({GAPS[model]})" if model in GAPS else name

#: (metrics key, is-top-k-list, panel title, y-axis label, extra axis opts).  The
#: validity/conservation metrics are fractions capped at 1, so their panels pin
#: ymax just above 1 instead of letting a lone point auto-scale to 1.2.  Metric
#: names match the model comparison below exactly (full "Step Accuracy"/"Pathway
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

#: The Top-1 ceiling belonging to each top-k panel: the highest a deterministic
#: decoder can score there under the recorded-product reading.  Drawn as a dashed
#: rule, because a scaling curve that flattens *at* its ceiling and one that
#: flattens below it say opposite things about whether capacity is the limit.
SCALING_CEILINGS = {
    "step_accuracy": "step_ceiling",
    "pathway_accuracy": "pathway_ceiling",
    "forced_pathway_accuracy": "forced_pathway_ceiling",
}

#: Everything a run must carry to be plottable.  Runs evaluated before a metric
#: was added to utils.compute_metrics lack the newer keys, so they are skipped
#: until ``experiment_sizes.py <model> --eval-only`` rewrites their metrics file.
def _required(suffix: str) -> list[str]:
    """The metrics keys a run must carry under the ground-truth ``suffix``."""
    return [
        "num_params",
        *(f"{key}{suffix}" for key, is_list, *_ in PANELS if key != "composite" and is_list),
        *(key for key, is_list, *_ in PANELS if key != "composite" and not is_list),
    ]


def scaling_series(runs_dir: Path, protocol: str, suffix: str) -> Dict[str, List[dict]]:
    """Collect finished size-sweep runs, grouped by model and sorted by params.

    Parameters
    ----------
    runs_dir : Path
        Directory holding ``{model}_{size}/metrics.json`` run outputs.
    protocol : str
        ``{decode}_{ranking}`` of the metrics file read.
    suffix : str
        Ground-truth suffix of the accuracy keys, ``""`` or ``"_branch"``.

    Returns
    -------
    Dict[str, List[dict]]
        Model name -> list of its runs' metrics dicts (each carrying every key in
        :func:`_required`), ascending in parameter count.
    """
    series: Dict[str, List[dict]] = {}
    for model in MODELS:
        runs = []
        for size in SIZE_NAMES:
            path = runs_dir / f"{model}_{size}" / f"metrics_{protocol}.json"
            if path.exists():
                m = json.loads(path.read_text())
                if all(key in m for key in _required(suffix)):
                    runs.append(m)
        if runs:
            series[model] = sorted(runs, key=lambda m: m["num_params"])
    return series


def _value(metrics: dict, key: str, is_list: bool, suffix: str) -> float:
    """Top-1 entry of a top-k list, the composite score, or the scalar metric.

    The ground-truth suffix applies to the accuracy curves and, through them, to
    the composite score; validity and conservation are properties of a molecule
    and carry no suffix.
    """
    if key == "composite":
        return composite_score(metrics, suffix)
    return metrics[f"{key}{suffix}"][0] if is_list else metrics[key]


def _scaling_ceiling(series: Dict[str, List[dict]], key: str, suffix: str) -> float | None:
    """The Top-1 ceiling of a panel, or None where it has none.

    The ceiling is a property of the split, so every run records the same value
    and the first that carries it answers for the whole panel.  Under the
    branch-aware reading a deterministic decoder can satisfy every recorded
    continuation at once, which puts the ceiling at 1.
    """
    if key not in SCALING_CEILINGS:
        return None
    if suffix:
        return 1.0
    return next(
        (run[SCALING_CEILINGS[key]] for runs in series.values() for run in runs if SCALING_CEILINGS[key] in run),
        None,
    )


def scaling_figure(series: Dict[str, dict], regime: str, output_file: Path) -> None:
    """Assemble the six-panel parameters-vs-metrics figure and compile to PDF.

    Parameters
    ----------
    series : Dict[str, list]
        Per-model runs from :func:`scaling_series`.
    regime : str
        ``{decode}_{ranking}``, optionally ending in ``_branch``.
    output_file : Path
        Destination path (without extension) for the ``.tex``/``.pdf`` output.
    """
    suffix, protocol = regime_parts(regime)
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
                      "legend to name=scalinglegend") if panel_idx == SCALING_LEGEND_PANEL else ""
            extra = f", {axis_opts}" if axis_opts else ""
            pic.append(NoEscape(rf"\nextgroupplot[title={{{title}}}, ylabel={{{ylabel}}}{extra}{legend}]"))
            # Declared before any data plot, and from the full model list rather
            # than from the models this regime happens to have: see
            # :func:`scripts.utils.full_legend`.
            if panel_idx == SCALING_LEGEND_PANEL:
                pic.append(NoEscape(full_legend(_scaling_label)))
            # Drawn first, so no model's markers are hidden under it, and spanning
            # the plotted parameter range rather than a fixed domain, since the
            # x axis is logarithmic and auto-scaled to the runs that finished.
            ceiling = _scaling_ceiling(series, key, suffix)
            if ceiling is not None:
                span = [m["num_params"] / 1e6 for runs in series.values() for m in runs]
                pic.append(NoEscape(
                    r"\addplot [black, densely dashed, line width=0.9pt, forget plot] "
                    rf"coordinates {{({min(span):.4f},{ceiling:.4f}) "
                    rf"({max(span):.4f},{ceiling:.4f})}};"
                ))
                pic.append(NoEscape(
                    rf"\node[anchor=south east, font=\tiny, inner sep=1.5pt] "
                    rf"at (axis cs:{max(span):.4f},{ceiling:.4f}) {{ceiling {ceiling:.4f}}};"
                ))
            for model, runs in series.items():
                ci = MODELS.index(model)
                coords = " ".join(
                    f"({m['num_params'] / 1e6:.4f},{_value(m, key, is_list, suffix):.4f})" for m in runs
                )
                pic.append(NoEscape(
                    rf"\addplot [color=modelcolor{ci}, only marks, mark={MODEL_MARKS[ci]}, "
                    rf"mark size=2.4pt] coordinates {{{coords}}};"
                ))
        pic.append(NoEscape(r"\end{groupplot}"))
        pic.append(NoEscape(
            rf"\node[anchor=south, yshift=1.3cm, font=\large\bfseries, align=center] "
            rf"at (sg c2r1.north east) {{Regime: {REGIMES[protocol]}\\"
            rf"\normalsize Scored against the {GROUND_TRUTH[suffix]}}};"
        ))
        pic.append(NoEscape(
            r"\node[anchor=north, yshift=-1.0cm] at (sg c2r2.south east) "
            r"{\pgfplotslegendfromname{scalinglegend}};"
        ))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(output_file), clean_tex=False, compiler="pdflatex")
    print(f"Figure saved to: {output_file}.pdf")


# ---------------------------------------------------------------------------
# The model comparison at one rung
# ---------------------------------------------------------------------------
#
# Accuracy curves and conservation bars for all models across five protocols.  A
# protocol is a triple: how candidates are *generated* (beam search or sampling),
# how they are *ordered* (by the best score the model gave a product, by how often
# it produced it, or by its summed length-penalised probability over every
# trajectory that reached it), and what counts as *the right answer* (the product
# this test row records, or any product the split records for the row's reactant).
#
# Every accuracy panel carries a dashed ceiling line: the best a deterministic
# decoder can score under that column's ground truth.  Two models carry an empty
# slot, each for a structural reason rather than a missing run: FlowER has no beam
# and no score column, Discrete FlowER no beam column.  Only the macro aggregation
# is plotted; micro is still stored in ``metrics_*.json``.

#: The ``(decoder, ranking, ground truth, label)`` protocols, one column of panels
#: each.  Beam never appears under frequency ranking: it searches *for* the
#: highest-scoring candidates, so re-ordering its output by how often they arrived
#: would measure nothing the search did not already do.
#:
#: The last two columns are the two independent ways the first one is improved on,
#: kept separate rather than combined so that neither hides the other: column four
#: changes only the ordering of the very same beam, column five changes only what
#: the ordering is scored against.
COMPARISON_PROTOCOLS = [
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
COMPARISON_CEILINGS = {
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

#: Panel rows, in the same metric order as the scaling figure above so the two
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
COMPARISON_LEGEND_PANEL = 0


def comparison_metrics(runs_dir: Path, size: str) -> Dict[str, Dict[str, dict]]:
    """Load each model's metrics under every protocol.

    Parameters
    ----------
    runs_dir : Path
        Directory containing one subdirectory per run.
    size : str
        Rung of the size ladder.

    Returns
    -------
    Dict[str, Dict[str, dict]]
        ``{column: {model: metrics}}``, keyed by column rather than by run file,
        since two columns are drawn from the same run under different ground
        truths.  A model absent under a decoder simply has no entry, which is how
        FlowER's missing beam column is represented.
    """
    out: Dict[str, Dict[str, dict]] = {}
    for decode, ranking, suffix, _ in COMPARISON_PROTOCOLS:
        found = {}
        for model in MODELS:
            path = (runs_dir / f"{model}_{size}"
                    / f"metrics_{decode}_{ranking}.json")
            if path.exists():
                found[model] = json.loads(path.read_text())
        out[f"{decode}_{ranking}{suffix}"] = found
    return out


def _comparison_document() -> Document:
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


def _comparison_label(size: str) -> Callable[[str], str]:
    """Legend text for a model at ``size``, flagging any protocol it structurally cannot fill."""
    def label(model: str) -> str:
        name = f"{model}_{size}".replace("_", r"\_")
        return rf"{name} ({GAPS[model]})" if model in GAPS else name
    return label


def _comparison_ceiling(metrics: Dict[str, dict], key: str, suffix: str) -> float | None:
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
    if key not in COMPARISON_CEILINGS:
        return None
    if suffix:
        return 1.0
    return next(
        (run[COMPARISON_CEILINGS[key]] for run in metrics.values() if COMPARISON_CEILINGS[key] in run), None
    )


def add_curve_panel(
    pic, metrics: Dict[str, dict], key: str, suffix: str, ylabel: str, title: str,
    legend: Callable[[str], str] | None,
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
    legend : callable or None
        The legend label of each model, on the one panel that carries the
        shared legend, and None elsewhere.
    """
    pic.append(NoEscape(
        rf"\nextgroupplot[xlabel={{Top-$k$}}, ylabel={{{ylabel}}}, title={{{title}}}, "
        r"xtick={1,2,...,10}, ymin=0, ymax=1.02, minor tick num=1, "
        r"xmajorgrids=true, ymajorgrids=true, xminorgrids=true, yminorgrids=true, "
        r"grid style={dashed,opacity=0.3}, minor grid style={dotted,opacity=0.2}, "
        rf"{_legend_style(legend is not None)}]"
    ))
    # Before any data plot: see :func:`scripts.utils.full_legend` for why.
    if legend:
        pic.append(NoEscape(full_legend(legend)))
    # Drawn before the model curves so it never covers one, and kept out of the
    # legend, which is declared by hand from the model list.  The segment spans
    # only the neighbourhood of ``k = 1`` because that is the whole of what it
    # bounds: a Top-2 number is free to exceed the Top-1 ceiling, and does, so a
    # rule drawn the full width of the axis would read as a cap on the curve
    # rather than on its first point.
    ceiling = _comparison_ceiling(metrics, key, suffix)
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
    title: str, legend: Callable[[str], str] | None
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
    legend : callable or None
        The legend label of each model, on the one panel that carries the
        shared legend, and None elsewhere.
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
        rf"{_legend_style(legend is not None)}]"
    ))
    # Before any data plot: see :func:`scripts.utils.full_legend` for why the
    # order matters.
    if legend:
        pic.append(NoEscape(full_legend(legend)))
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


def comparison_figure(metrics: Dict[str, Dict[str, dict]], size: str, output_file: Path) -> None:
    """Assemble the beam-vs-sampling groupplot figure and compile it to a PDF.

    Parameters
    ----------
    metrics : Dict[str, Dict[str, dict]]
        ``{decode: {model: metrics}}`` from :func:`comparison_metrics`.
    size : str
        Rung of the size ladder, named in the title.
    output_file : Path
        Destination path (without extension) for the .tex/.pdf output.
    """
    doc = _comparison_document()
    with doc.create(TikZ()) as pic:
        pic.append(NoEscape(r"\pgfplotsset{every tick label/.append style={font=\footnotesize}}"))
        pic.append(NoEscape(
            rf"\begin{{groupplot}}[group style={{group name=g, "
            rf"group size={len(COMPARISON_PROTOCOLS)} by {len(ROWS)}, "
            r"horizontal sep=52pt, vertical sep=62pt}, "
            r"height=6cm, width=6.5cm, label style={font=\footnotesize}, "
            # Two-line, centred titles keep the long protocol label from running
            # into the neighbouring column.
            r"title style={font=\footnotesize\bfseries, align=center, yshift=-2pt}]"
        ))
        panel = 0
        for kind, key, ylabel, title in ROWS:
            for decode, ranking, suffix, label in COMPARISON_PROTOCOLS:
                found = metrics[f"{decode}_{ranking}{suffix}"]
                full_title = rf"{_panel_label(panel)}) {title}\\{label}"
                # The legend rides on one panel only; every other panel repeats
                # the same models in the same colours.
                carries = _comparison_label(size) if panel == COMPARISON_LEGEND_PANEL else None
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
        middle = (len(COMPARISON_PROTOCOLS) + 1) // 2
        pic.append(NoEscape(
            rf"\node[anchor=south, yshift=1.0cm, text width={_NOTE_WIDTH}, align=left] "
            rf"(colkey) at (g c{middle}r1.north) {{{_column_key()}}};"
        ))
        pic.append(NoEscape(
            rf"\node[anchor=south, yshift=0.3cm, font=\large\bfseries] "
            rf"at (colkey.north) {{Model size: {size}}};"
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


# ---------------------------------------------------------------------------
# Parameter scan and entry point
# ---------------------------------------------------------------------------

def param_count(model_name: str, overrides: list[str], steps: list) -> int:
    """Instantiate ``model_name`` under ``overrides`` as ``train.py`` does and count its parameters."""
    with initialize(config_path="../configs", version_base=None):
        cfg = compose(config_name="default_train", overrides=[f"model={model_name}"] + overrides)
    model = hydra.utils.instantiate(cfg.model)
    model.build_vocab(steps)
    return sum(p.numel() for p in model.parameters())


def param_scan() -> None:
    """Print the trainable-parameter count of every ``(model, size)`` of :data:`SIZES`.

    This is how the ladder is checked to span ~1-6M to ~20M, and every override to
    instantiate, before the long training jobs are launched.
    """
    steps = load_steps("data/flower_new_dataset/train.txt", limit=20000)
    for model_name, ladder in SIZES.items():
        print(f"==== {model_name} ====")
        for size, overrides in ladder.items():
            n = param_count(model_name, overrides, steps)
            print(f"  {size:6s} {n / 1e6:7.3f}M   {' '.join(overrides)}")


def report() -> None:
    """Redraw every figure of the sweep from the metrics files that exist."""
    out = output_dir(NAME)
    for regime in SCALING_REGIMES:
        suffix, protocol = regime_parts(regime)
        series = scaling_series(RUNS_DIR, protocol, suffix)
        if series:
            scaling_figure(series, regime, out / f"params_vs_metrics_{regime}")
    for size in SIZE_NAMES:
        metrics = comparison_metrics(RUNS_DIR, size)
        if any(metrics.values()):
            comparison_figure(metrics, size, out / f"model_comparison_{size}")


def submit_multi_gpu(model: str, size: str) -> str:
    """Submit the data-parallel training chain of one run and return its last job id.

    One process per GPU is launched by ``srun``, without CPU binding, which a job
    submitted from inside another job step would otherwise inherit and fail to
    satisfy.  The epochs, batch and rate come
    from the model's config, and every link resumes from ``last.ckpt``.
    """
    devices = MULTI_GPU[model]
    name = f"{model}_{size}"
    body = f"srun --cpu-bind=none python train.py model={model} model_name={name} {' '.join(SIZES[model][size])}\n"
    gres = f"#SBATCH --gres=gpu:{devices}\n#SBATCH --ntasks-per-node={devices}"
    prev_id = ""
    for link in range(MULTI_LINKS):
        prev_id = submit(f"{name}_train", TRAIN_MULTI, str(devices * int(MEM)), body, gres=gres,
                         after=prev_id, kind="afterany")
        print(f"Submitted {name} training on {devices} GPUs, link {link + 1}/{MULTI_LINKS}, as job {prev_id}")
    return prev_id


def submit_sweep(args: list[str]) -> None:
    """Submit the training and evaluation jobs the command line names.

    A model in :data:`MULTI_GPU` trains in a chain of its own, once per size, and
    its evaluations wait for it.  Every other model trains and evaluates in one job.
    """
    eval_only = EVAL_ONLY_FLAG in args
    after = args[args.index(AFTER_FLAG) + 1] if AFTER_FLAG in args else ""
    names = [a for a in args if a not in (EVAL_ONLY_FLAG, AFTER_FLAG, after)]
    trained: dict[tuple[str, str], str] = {}
    for model, size, decode, ranking in _decode_jobs(_jobs(names), eval_only):
        overrides = SIZES[model][size]
        name = f"{model}_{size}"
        multi = model in MULTI_GPU and not eval_only
        if multi and (model, size) not in trained:
            trained[(model, size)] = submit_multi_gpu(model, size)
        # An eval pass is a single test-split sweep, so it needs neither the training
        # chain nor its multi-day reservation on a long queue.
        queue = EVAL if eval_only or multi else train_queue(model, size)
        n_links = CHAIN_LINKS if queue == TRAIN_H200 else 1
        ov = " ".join(overrides)
        train = "" if eval_only or multi else (
            f"echo '=== Training {name} ==='\n"
            f"python train.py model={model} model_name={name} +model.max_epochs={MAX_EPOCHS} {ov}\n"
        )
        body = (
            f"{train}"
            f"echo '=== Evaluating {name} ({decode}/{ranking}) ==='\n"
            f"python eval.py model={model} model_name={name} model.decode={decode} "
            f"model.ranking={ranking} {ov}\n"
            f"echo '=== Done {name} ({decode}/{ranking}) ==='\n"
        )
        prev_id = trained.get((model, size), after)
        for link in range(n_links):
            job_id = submit(
                f"{name}_{decode}_{ranking}", queue, MEM, body, gres=GPU,
                after=prev_id, kind="afterany",
            )
            waits = f" after {prev_id}" if prev_id else ""
            print(f"Submitted {name} ({decode}/{ranking}) link {link + 1}/{n_links} "
                  f"as job {job_id} on {queue[0]}{waits}")
            prev_id = job_id



def main() -> None:
    args = sys.argv[1:]
    if REPORT_ONLY_FLAG in args:
        report()
    elif PARAM_SCAN_FLAG in args:
        param_scan()
    else:
        submit_sweep(args)


if __name__ == "__main__":
    main()
