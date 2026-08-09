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

MODEL_COLORS = [
    (42, 120, 214), (27, 175, 122), (140, 86, 75), (237, 161, 0), (0, 131, 0),
    (74, 58, 167), (227, 73, 72), (232, 123, 164), (235, 104, 52),
]
#: A distinct pgfplots marker per model, so each is identifiable by both colour
#: and marker shape.
MODEL_MARKS = [
    "*", "square*", "halfcircle*", "triangle*", "diamond*", "pentagon*",
    "oplus*", "otimes*", "star",
]
