"""Arrow Flow Matching: the training side of the model released as ``arrow_flow_matching``.

The network, the move alphabet, the masks and the whole prediction interface live
in :mod:`arrow_flow_matching.v1`, which is what a released checkpoint is loaded
and used through.  What is here is the LightningModule that trains it: the loss
over the bridge, and the plumbing the paper's evaluation protocol runs on.

Design note: ``.claude/afm.tex``.

``flower_discrete`` transports the reactant bond--electron matrix to the product
matrix by flipping every entry independently, which is a product measure over
matrix positions.  A product measure cannot be supported on a level set of a
non-trivial linear functional unless every one of its factors is a point mass, so
an entrywise head is compatible with exact electron conservation only if it is
deterministic everywhere -- any calibrated uncertainty anywhere in the matrix
puts mass on states carrying the wrong number of electrons.  Measured, that model
conserves electrons on 95.5% of its candidates and produces a parseable molecule
on 97.4% of them.  This model removes both failure modes by construction, and the
module docstring of :mod:`arrow_flow_matching.v1.moves` says how.
"""

from __future__ import annotations

import torch

from arrow_flow_matching.ranking import Score
from arrow_flow_matching.v1.collate import CollateAFM
from arrow_flow_matching.v1.masks import (
    _real,
    masked_log_probs,
    move_mask,
    scatter_moves,
    stop_mask,
)
from arrow_flow_matching.v1.model import (
    DECODERS,
    ArrowFlowMatchingEncoder,
    ArrowFlowMatchingNet,
    _beam_step,
    _emit,
    _sample_step,
)
from arrow_flow_matching.v1.moves import (
    ALPHABETS,
    ARROWS,
    BOND_TO_LONE,
    COLLIGATION,
    HOMOLYSIS,
    INCREMENTS,
    LONE_TO_BOND,
    MAX_BETA,
    MAX_BOND,
    MAX_DIAG,
    MOVE_NAMES,
    NUM_MOVES,
    SYMMETRIC,
    apply_move,
    decompose,
    in_sector,
    increments,
    local_state,
    local_table,
    odd_moves,
    order_moves,
    pair_moves,
    probe_smiles,
    radical_moves,
)
from models.base import BaseMechModel
from models.recon import MappedCandidates

#: Re-exported for the analysis scripts, which read the alphabet and the bridge
#: straight out of the model they are studying.
__all__ = [
    "ALPHABETS", "ARROWS", "ArrowFlowMatching", "ArrowFlowMatchingEncoder",
    "ArrowFlowMatchingNet", "BOND_TO_LONE", "COLLIGATION", "CollateAFM", "DECODERS",
    "HOMOLYSIS", "INCREMENTS", "LONE_TO_BOND", "MAX_BETA", "MAX_BOND", "MAX_DIAG", "MOVE_NAMES",
    "NUM_MOVES", "SYMMETRIC", "Score", "_beam_step", "_emit", "_real", "_sample_step",
    "apply_move",
    "decompose", "in_sector", "increments", "local_state", "local_table",
    "masked_log_probs", "move_mask", "odd_moves", "order_moves", "pair_moves",
    "probe_smiles", "radical_moves", "scatter_moves", "stop_mask",
]

#: What the state dict of a checkpoint trained before the network moved into its
#: own package calls the parameters this module now holds under ``net``.
_LEGACY = ("_orig_mod.", "")


class ArrowFlowMatching(MappedCandidates, BaseMechModel):
    """Training and evaluation of :class:`arrow_flow_matching.v1.ArrowFlowMatchingNet`.

    Parameters
    ----------
    emb_dim : int
        Transformer model dimension.
    enc_num_layers : int
        Number of encoder layers.
    enc_heads : int
        Number of attention heads.
    enc_filter_size : int
        Feed-forward hidden size.
    dropout : float
        Dropout probability.
    max_moves : int
        Roll-out budget.  Measured over the test split, 99.4% of steps need at
        most ten moves and none needs more than sixteen.
    alphabet : str
        Key of :data:`arrow_flow_matching.v1.moves.ALPHABETS`, the elementary
        events of a chain.
    """

    def __init__(
        self,
        emb_dim: int = 512,
        enc_num_layers: int = 6,
        enc_heads: int = 16,
        enc_filter_size: int = 2048,
        dropout: float = 0.0,
        max_moves: int = 12,
        alphabet: str = "arrows",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.net = ArrowFlowMatchingNet(
            emb_dim, enc_num_layers, enc_heads, enc_filter_size, dropout, max_moves, alphabet
        )

    @property
    def model_name(self) -> str:
        return "afm"

    @property
    def encoder(self) -> ArrowFlowMatchingEncoder:
        """The network, which analysis scripts read and compile."""
        return self.net.encoder

    @property
    def max_moves(self) -> int:
        return self.net.max_moves

    @property
    def alphabet(self):
        return self.net.alphabet

    @property
    def table(self) -> torch.Tensor:
        """The validity table, which an ablation may replace with another."""
        return self.net.table

    @table.setter
    def table(self, value: torch.Tensor) -> None:
        self.net.table = value

    def setup(self, stage: str) -> None:
        """Compile the encoder once the trainer has placed the model."""
        self.net.compile_encoder()

    def _score(self, atom_ids, lengths, movable, state, source, step, atom_emb=None):
        """Masked log-probabilities over the moves admissible at ``state``, plus stop."""
        return self.net.move_log_probs(atom_ids, lengths, movable, state, source, step, atom_emb)

    def next_log_prob(self, batch: dict, taken: torch.Tensor) -> torch.Tensor:
        """Log-probability of the reference decision after the first ``taken`` moves."""
        return self.net.next_log_prob(batch, taken)

    def reference_log_probs(self, batch: dict) -> torch.Tensor:
        """Log-probability of every decision along each step's reference trajectory."""
        return self.net.reference_log_probs(batch)

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Cross-entropy of the next move at a uniformly drawn point along the path.

        A step's move sequence is a path from the reactant to the product through
        states that are all representable matrices.  A position ``K`` is drawn
        uniformly over the ``M + 1`` points of that path, the first ``K`` moves are
        applied, and the network scores what comes next -- the ``K``-th move, or
        the stop class when the path is already complete.  Drawing a prefix of a
        pre-computed order is what keeps every training state one the sampler can
        actually reach.

        The target is admissible by construction, so it always carries finite mass
        under the mask.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Mean cross-entropy over the batch.
        """
        counts = batch["move_count"]
        taken = (torch.rand(counts.shape[0], device=counts.device) * (counts + 1)).long().clamp(max=counts)
        return -self.net.next_log_prob(batch, taken).mean()

    @torch.no_grad()
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Reconstruct one mapped product per rolled-out move sequence."""
        return self.net.generate(batch, num_samples, self.hparams.decode)[0]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Restore a checkpoint, including one written before the network moved.

        Such a checkpoint names the parameters as the compiled encoder saw them
        and carries no validity table, which is a buffer of the network now.
        """
        state = checkpoint["state_dict"]
        checkpoint["state_dict"] = {
            f"net.{key.replace(*_LEGACY)}" if not key.startswith("net.") else key: value
            for key, value in state.items()
        }
        checkpoint["state_dict"].setdefault("net.table", self.net.table)
        super().on_load_checkpoint(checkpoint)
