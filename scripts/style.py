"""Shared plotting identity for the model-size sweep figures.

The model list and the size ladder are read off the sweep definition in
:mod:`scripts.submit_sizes`, so the figures cover exactly the runs that get
submitted.  Colours, markers and bar patterns are keyed by model *name* rather
than by position, so every model's appearance is identical across both figures
and stays put when a model is added to the sweep.
"""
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
#: often has to tell `flower_cons` apart from.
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
    "flower_cons":          ((178, 24, 43),   "halfdiamond*",  "bricks"),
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
