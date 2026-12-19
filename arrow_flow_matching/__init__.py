"""Arrow Flow Matching: elementary reaction steps written as curly arrows.

The model predicts one elementary step of a reaction mechanism as a short chain
of electron-pair moves.  Each move changes three entries of the bond--electron
matrix and its increments cancel in electrons, so every candidate conserves
valence electrons, heavy atoms and protons by construction, and the chain may
stop only where every atom sits in an enumerated table of valid local states, so
every candidate parses as a molecule.

Examples
--------
>>> from arrow_flow_matching import load_afm
>>> model = load_afm("mlnpapez/afm-v1-base")
>>> model.predict_arrows(["[CH3:1][CH2:2][Br:3].[OH-:4]"])[0][0]
"""

from arrow_flow_matching.hub import VERSIONS, load_afm
from arrow_flow_matching.v1 import ArrowFlowMatchingNet

#: The architecture of the version released with the paper.
AFMv1 = ArrowFlowMatchingNet

__version__ = "1.0.0"

__all__ = ["AFMv1", "ArrowFlowMatchingNet", "VERSIONS", "__version__", "load_afm"]
