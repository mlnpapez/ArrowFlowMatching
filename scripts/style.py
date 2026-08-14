"""Shared plotting identity for the model-size sweep figures.

The model list and the size ladder are read off the sweep definition in
:mod:`scripts.submit_sizes`, so the figures cover exactly the runs that get
submitted.  Colours and markers are indexed by the canonical model order, which
keeps every model's appearance identical across both figures.
"""
from scripts.submit_sizes import SIZES as SWEEP

#: Canonical models (sorted); the index of a model here fixes its colour/marker.
MODELS = sorted(SWEEP)
#: Size suffixes, smallest to largest.
SIZES = list(SWEEP[MODELS[0]])
#: Size whose runs plot_model_comparison puts side by side (the ~20M budget).
COMPARISON_SIZE = SIZES[-1]

#: Categorical palette: ColorBrewer Dark2 (8 hues, published order) plus a ninth.
#:
#: The ninth is a light blue, which is the hue Dark2 leaves open -- its `#7570b3`
#: is a purple-blue, not a true one.  It was picked by search rather than by eye:
#: every *dark* blue tried (`#1f78b4`, `#386cb0`, ...) collides with that
#: purple-blue at dE 6-9, whereas `#74b7ef` is the deepest blue that still clears
#: the dE 15 floor against all eight (19.3 normal vision, 15.8 under colour-vision
#: deficiency), and its lightness sits inside Dark2's own L 0.578-0.775 envelope.
#:
#: Dark2's weak point is internal and no addition can fix it: its gold `#e6ab02`
#: and brown `#a6761d` are only dE 9.9 apart (1.7 under CVD), which sets the
#: palette's floor at nine slots.  Those two are therefore assigned to mecht5 and
#: reactron -- models far apart in every metric and never read against each other
#: -- while the two flow models, the pair most often compared, get orange and
#: purple-blue.  Marker shapes and bar patterns carry identity wherever colour
#: cannot.
MODEL_COLORS = [
    (27, 158, 119),   # electro                -- teal-green   (Dark2 1)
    (217, 95, 2),     # flower                 -- orange       (Dark2 2)
    (117, 112, 179),  # flower_discrete        -- purple-blue  (Dark2 3)
    (231, 41, 138),   # graph2smiles           -- magenta      (Dark2 4)
    (102, 166, 30),   # mechllama              -- green        (Dark2 5)
    (230, 171, 2),    # mecht5                 -- gold         (Dark2 6)
    (116, 183, 239),  # molecular_transformer  -- light blue   (added)
    (166, 118, 29),   # reactron               -- brown        (Dark2 7)
    (102, 102, 102),  # reactron_faithful      -- grey         (Dark2 8)
]
#: A distinct pgfplots marker per model, so each is identifiable by both colour
#: and marker shape.
MODEL_MARKS = [
    "*", "square*", "halfcircle*", "triangle*", "diamond*", "pentagon*",
    "oplus*", "otimes*", "star",
]

#: A distinct TikZ pattern per model, drawn in white over the model's fill.  Nine
#: categories cannot be separated by hue alone -- no palette clears the all-pairs
#: separation floor at this count -- so the bars carry a second identity channel
#: exactly as the curves carry a marker.  It also survives greyscale printing.
MODEL_PATTERNS = [
    "",                     # electro               -- solid
    "north east lines",     # flower
    "crosshatch",           # flower_discrete
    "dots",                 # graph2smiles
    "horizontal lines",     # mechllama
    "vertical lines",       # mecht5
    "grid",                 # molecular_transformer
    "north west lines",     # reactron
    "crosshatch dots",      # reactron_faithful
]
