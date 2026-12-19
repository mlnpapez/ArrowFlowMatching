"""Arrow Flow Matching v1, the version released with the paper.

This subpackage owns everything that decides what a v1 checkpoint's weights
mean: the move alphabet, the extents of the representation, the validity table,
the collation, and the network.  A later version adds its own subpackage and
leaves this one untouched, so a v1 checkpoint keeps loading whatever else the
package grows.
"""

from arrow_flow_matching.v1.collate import CollateAFM
from arrow_flow_matching.v1.model import DECODE, LENGTH_PENALTY, RANKING, ArrowFlowMatchingNet
from arrow_flow_matching.v1.moves import ALPHABETS, ARROWS, MOVE_NAMES, NUM_MOVES, decompose, local_table

#: The class a v1 repository on the Hub is loaded with.
ArrowFlowMatching = ArrowFlowMatchingNet

__all__ = [
    "ALPHABETS",
    "ARROWS",
    "ArrowFlowMatching",
    "ArrowFlowMatchingNet",
    "CollateAFM",
    "DECODE",
    "LENGTH_PENALTY",
    "MOVE_NAMES",
    "NUM_MOVES",
    "RANKING",
    "decompose",
    "local_table",
]
