"""Shared plotting identity for the model-size sweep figures.

The model list and the size ladder are read off the sweep definition in
:mod:`scripts.submit_sizes`, so the figures cover exactly the runs that get
submitted.  Colours, markers and bar patterns are keyed by model *name* rather
than by position, so every model's appearance is identical across both figures
and stays put when a model is added to the sweep.
"""
from collections.abc import Callable

from scripts.submit_sizes import SIZES as SWEEP

#: Canonical models (sorted), the order legends and bar groups are laid out in.
MODELS = sorted(SWEEP)
#: Size suffixes, smallest to largest.
SIZES = list(SWEEP[MODELS[0]])
#: Size whose runs plot_model_comparison puts side by side (the ~20M budget).
COMPARISON_SIZE = SIZES[-1]

#: Categorical palette: ColorBrewer Dark2 (8 hues, published order) plus two.
#:
#: The ninth is a light blue, which is the hue Dark2 leaves open -- its `#7570b3`
#: is a purple-blue, not a true one.  It was picked by search rather than by eye:
#: every *dark* blue tried (`#1f78b4`, `#386cb0`, ...) collides with that
#: purple-blue at dE 6-9, whereas `#74b7ef` is the deepest blue that still clears
#: the dE 15 floor against all eight (19.3 normal vision, 15.8 under colour-vision
#: deficiency), and its lightness sits inside Dark2's own L 0.578-0.775 envelope.
#:
#: The tenth is a crimson, taking the one hue family the other nine leave unused.
#: Its nearest neighbour is Dark2's orange at dE 38.9, comfortably above the
#: 31.6 all-pairs floor of the nine it joins -- and, more to the point, it is far
#: from the purple-blue of `flower_discrete`, which is the model a reader most
#: often has to tell `afm` apart from.
#:
#: Dark2's weak point is internal and no addition can fix it: its gold `#e6ab02`
#: and brown `#a6761d` are only dE 9.9 apart (1.7 under CVD), which sets the
#: palette's floor at nine slots.  Those two are therefore assigned to mecht5 and
#: reactron -- models far apart in every metric and never read against each other
#: -- while the three flow models, the group most often compared, get orange,
#: purple-blue and crimson.  Marker shapes and bar patterns carry identity
#: wherever colour cannot.
MODEL_STYLE: dict[str, tuple[tuple[int, int, int], str, str]] = {
    # model                  colour (RGB)      marker          bar pattern
    "electro":              ((27, 158, 119),  "*",             ""),
    "flower":               ((217, 95, 2),    "square*",       "north east lines"),
    "flower_discrete":      ((117, 112, 179), "halfcircle*",   "crosshatch"),
    "afm":                  ((178, 24, 43),   "halfdiamond*",  "bricks"),
    "graph2smiles":         ((231, 41, 138),  "triangle*",     "dots"),
    "mechllama":            ((102, 166, 30),  "diamond*",      "horizontal lines"),
    "mecht5":               ((230, 171, 2),   "pentagon*",     "vertical lines"),
    "molecular_transformer": ((116, 183, 239), "oplus*",       "grid"),
    "reactron":             ((166, 118, 29),  "otimes*",       "north west lines"),
    "reactron_faithful":    ((102, 102, 102), "star",          "crosshatch dots"),
}

#: The three channels, in the canonical model order, for the figures that index
#: them positionally (a pgfplots colour is declared once per index).
MODEL_COLORS = [MODEL_STYLE[m][0] for m in MODELS]
MODEL_MARKS = [MODEL_STYLE[m][1] for m in MODELS]
MODEL_PATTERNS = [MODEL_STYLE[m][2] for m in MODELS]


#: How each model is named in prose and in the paper's tables, as against the
#: run-directory key used everywhere else.  Kept here so the figures and the table
#: name the same model the same way.
DISPLAY_NAMES = {
    "molecular_transformer": "Molecular Transformer",
    "graph2smiles": "Graph2SMILES",
    "mecht5": "MechT5",
    "mechllama": "MechLLaMa",
    "electro": "ELECTRO",
    "reactron": "Reactron",
    "reactron_faithful": "Reactron (faithful)",
    "flower": "Continuous FlowER",
    "flower_discrete": "Discrete FlowER",
    "afm": "Arrow Flow Matching",
}

#: The models of the paper's headline table, in its row order: the six baselines
#: first, then the three flow models, which is the grouping the table rules off.
#: ``reactron_faithful`` is in the sweep but not in the table -- it is the
#: published Reactron at its published width, kept as a reference point for the
#: retuned ``reactron`` rather than as a competitor at the equal budget.
TABLE_MODELS = (
    "molecular_transformer", "graph2smiles", "mecht5", "mechllama", "electro",
    "reactron", "flower", "flower_discrete", "afm",
)
#: Index the table draws its horizontal rule before, separating the baselines from
#: the flow models.
TABLE_RULE = TABLE_MODELS.index("flower")

#: Why a model is missing from a protocol column or a regime figure, shown in the
#: legend so an empty slot reads as a property of the model rather than as a run
#: that failed.  The note describes the model, not the panel, so it is the same
#: wherever the model appears.
GAPS = {
    "flower": "no beam, no score",
    "flower_discrete": "no beam",
}


def full_legend(label: Callable[[str], str]) -> str:
    """LaTeX declaring one legend entry per model, in the canonical colour order.

    Building a legend from the series a panel happens to plot makes it silently
    incomplete *and* silently wrong.  Incomplete, because a model that cannot fill
    this protocol drops out of the key even though it appears in other panels.
    Wrong, because pgfplots binds ``\addlegendentry`` to the axis' plots in order:
    entries emitted after the data attach to the *data* plots first and only then
    to the images meant for them, so on a panel holding eight of ten models every
    label from the second on names the wrong colour.

    Both are fixed the same way -- declare every model from :data:`MODELS` with a
    bare legend image, and emit the whole block *before* any data plot, so the
    only legend-eligible plots at that point are the ten images and the labels
    land on them one for one.

    Parameters
    ----------
    label : callable
        Model name -> the text to show; the two figures name their series
        differently (one carries the size suffix, the other does not).

    Returns
    -------
    str
        The ``\addlegendimage``/``\addlegendentry`` block, images first.
    """
    return "".join(
        f"\\addlegendimage{{color=modelcolor{i}, mark={MODEL_MARKS[i]}, "
        f"mark size=1.6pt, thick}}"
        f"\\addlegendentry{{{label(model)}}}"
        for i, model in enumerate(MODELS)
    )
