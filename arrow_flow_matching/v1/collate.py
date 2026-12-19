"""Collation of a step into the tensors the v1 network reads.

Frozen interface.  The batch layout below is what a released v1 checkpoint was
trained against.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from arrow_flow_matching.featurise import CollateFlower
from arrow_flow_matching.v1.moves import WRITERS, decompose, order_moves


def _dense(n: int, sparse: tuple) -> np.ndarray:
    """Rebuild a dense symmetric bond--electron matrix from its sparse record form."""
    rows, cols, vals = sparse
    matrix = np.zeros((n, n))
    matrix[rows, cols] = vals
    matrix[cols, rows] = vals
    return matrix


class CollateAFM(CollateFlower):
    """FlowER's bond--electron tensors, plus the step's cached move sequence.

    The featurisation is FlowER's, so the input side of the two models is
    identical; the only addition is the ordered move sequence
    (:func:`decompose`), which is the target the head is trained against and far
    too expensive to recompute every epoch.

    Parameters
    ----------
    eval_mode : bool
        See :class:`arrow_flow_matching.featurise._Collate`.
    random_order : bool
        Whether a training batch orders the cached moves of every step afresh,
        greedily from a random permutation, so that each step is seen along every
        admissible order the greedy rule reaches.  The cached order is kept for a
        step whose permutation the greedy rule cannot order.
    alphabet : str
        Key of :data:`ALPHABETS` the batch writes its paths in.  The cached path
        of moves is written as is under ``"arrows"`` and as its events
        (:func:`increments`) under ``"increments"``.
    """

    def __init__(self, eval_mode: bool = True, random_order: bool = False, alphabet: str = "arrows"):
        super().__init__(eval_mode)
        self.random_order = random_order
        self.write = WRITERS[alphabet]

    @staticmethod
    def shuffled(record: dict) -> np.ndarray:
        """The cached moves of a step in a random admissible order."""
        moves = [tuple(int(v) for v in m) for m in record["moves"]]
        ordered = order_moves(_dense(record["n"], record["rbe"]), random.sample(moves, len(moves)))
        return np.array(ordered if ordered is not None else moves, dtype=np.int16).reshape(-1, 3)

    def featurize(self, step: tuple[str, str, str]) -> dict:
        record = super().featurize(step)
        moves = decompose(
            record["atom_index"].astype(np.int64),
            _dense(record["n"], record["rbe"]),
            _dense(record["n"], record["tgt"]),
        )
        record.update(
            moves=np.array(moves if moves else [], dtype=np.int16).reshape(-1, 3),
            usable=moves is not None,
        )
        return record

    @staticmethod
    def trainable(record: dict) -> bool:
        """Keep the steps whose redistribution this alphabet can express."""
        return record["usable"]

    def collate(self, records: list[dict]) -> dict:
        batch = super().collate(records)
        moves = [self.write(self.shuffled(r) if self.random_order else r["moves"]) for r in records]
        # At least one column, so that a batch of purely terminating steps still
        # has a slot for the (unused) move index the loss gathers.
        padded = np.zeros((len(moves), max(1, max(len(m) for m in moves)), 3), dtype=np.int64)
        for row, m in enumerate(moves):
            padded[row, : len(m)] = m
        batch.update(
            moves=torch.as_tensor(padded, dtype=torch.long),
            move_count=torch.as_tensor([len(m) for m in moves], dtype=torch.long),
            usable=torch.as_tensor([r["usable"] for r in records], dtype=torch.bool),
        )
        return batch


# ---------------------------------------------------------------------------
# Masking: which moves keep the matrix representable, and when it may stop
