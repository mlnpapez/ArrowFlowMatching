"""The masks that make validity and conservation properties of the parameterisation.

Inadmissible classes are driven to ``-inf`` before the head is normalised, so no
probability mass whatever reaches a move that would leave the matrix
unrepresentable, or a stop that would emit a state the reconstruction rejects.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch

from arrow_flow_matching.v1.moves import (
    DIAGONAL,
    MAX_BETA,
    MAX_BOND,
    MAX_DIAG,
    NUM_MOVES,
    UPPER,
    ARROWS,
    Alphabet,
)


def _increment(values: tuple, device: torch.device, shape: tuple) -> torch.Tensor:
    """One of the increment tables, as a tensor broadcastable over ``shape``.

    The table is copied to the device once and then reused: a fresh copy on
    every call is a host-to-device transfer, and one per move of a long path
    stalls the training step.
    """
    return _device_table(values, device).view(shape)


@lru_cache(maxsize=None)
def _device_table(values: tuple, device: torch.device) -> torch.Tensor:
    """``values`` as a long tensor on ``device``, made once per table and device."""
    return torch.tensor(values, device=device, dtype=torch.long)


def _real(lengths: torch.Tensor, n: int) -> torch.Tensor:
    """``(B, N)`` True on the real atoms of rows of ``lengths`` atoms padded to ``n``."""
    return torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]


def move_mask(state: torch.Tensor, node_mask: torch.Tensor, alphabet: Alphabet = ARROWS) -> torch.Tensor:
    """Which moves leave ``state`` a representable bond--electron matrix.

    A move is admissible exactly when the three entries it touches stay inside the
    ranges the representation can express: no negative occupation, no bond order
    above :data:`MAX_BOND`, and per-atom counts within the validity table's
    extent.  Because every move type touches the same three entries, the whole
    test is one branch-free expression over a leading move-type axis.

    Parameters
    ----------
    state : torch.Tensor
        ``(B, N, N)`` integer bond--electron matrices.
    node_mask : torch.Tensor
        ``(B, N)`` True on real atoms.
    alphabet : Alphabet
        The move types.

    Returns
    -------
    torch.Tensor
        ``(B, NUM_MOVES, N, N)`` boolean admissibility mask.
    """
    device, shape = state.device, (NUM_MOVES, 1, 1, 1)
    dii, djj, dij = (_increment(v, device, shape) for v in (alphabet.dii, alphabet.djj, alphabet.dij))
    diag = torch.diagonal(state, dim1=-2, dim2=-1)
    beta = state.sum(-1) - diag

    def ranged(value: torch.Tensor, hi: int) -> torch.Tensor:
        return (value >= 0) & (value <= hi)

    # Every per-atom test broadcasts against one axis only, so it costs O(B*N)
    # per move type.  The bond test is the sole O(B*N^2) one, and is reduced to a
    # choice between two boolean grids -- room to grow, or a pair to give up --
    # so that no integer tensor of that size is ever materialised.
    # A move that leaves the bond unchanged, one on the diagonal, passes the bond test.
    bond = state - torch.diag_embed(diag)
    bond_ok = torch.where(dij > 0, (bond <= MAX_BOND - 1)[None], (bond >= 1)[None] | (dij == 0))
    ok = (
        ranged(diag[None, :, :, None] + dii, MAX_DIAG)
        & ranged(diag[None, :, None, :] + djj, MAX_DIAG)
        & ranged(beta[None, :, :, None] + dij, MAX_BETA)
        & ranged(beta[None, :, None, :] + dij, MAX_BETA)
        & bond_ok
    )
    index = torch.arange(state.shape[-1], device=device)
    # A symmetric move type is offered on the upper triangle only, so the same
    # physical move is not two classes of the same softmax, and a move type on one
    # atom on the diagonal only.
    placement = _increment(alphabet.placement, device, shape)
    pair = torch.where(placement == UPPER, index[:, None] < index[None, :],
                       torch.where(placement == DIAGONAL, index[:, None] == index[None, :],
                                   index[:, None] != index[None, :]))
    real = node_mask[:, :, None] & node_mask[:, None, :]
    return (ok & pair & real[None]).permute(1, 0, 2, 3)


def stop_mask(state: torch.Tensor, atom_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Is ``state`` a matrix the reconstruction accepts, atom by atom?

    This is the one place the chemistry enters the model's dynamics, and it enters
    as a *precondition of terminating*: a candidate can only leave the chain from
    a state that is already a molecule.  Padded atoms sit at the all-zero local
    state, which the table admits, so padding never blocks it.

    Parameters
    ----------
    state : torch.Tensor
        ``(B, N, N)`` integer bond--electron matrices.
    atom_ids : torch.Tensor
        ``(B, N)`` element indices.
    table : torch.Tensor
        The device-resident validity table from :func:`local_table`.

    Returns
    -------
    torch.Tensor
        ``(B,)`` boolean; True where the chain may stop.
    """
    diag = torch.diagonal(state, dim1=-2, dim2=-1)
    beta = state.sum(-1) - diag
    # The table covers counts up to its own extents, and a count beyond them is
    # inadmissible by definition; clamping keeps the lookup in bounds so that an
    # out-of-range atom makes the state unstoppable.
    inside = (diag <= MAX_DIAG) & (beta <= MAX_BETA)
    admissible = table[atom_ids, diag.clamp(max=MAX_DIAG), beta.clamp(max=MAX_BETA)]
    return (admissible & inside).all(dim=1)


def scatter_moves(
    state: torch.Tensor, kind: torch.Tensor, i: torch.Tensor, j: torch.Tensor, active: torch.Tensor,
    alphabet: Alphabet = ARROWS,
) -> None:
    """Apply moves to the rows of ``state``, in place, where ``active``.

    Each row takes one move, or a whole sequence of moves at once when the
    move tensors carry a second axis: the moves of a row commute, since each only
    adds its increments, so a prefix of a path is applied in one call.

    Parameters
    ----------
    state : torch.Tensor
        ``(B, N, N)`` matrices, modified in place.
    kind, i, j : torch.Tensor
        ``(B,)`` or ``(B, P)`` move types and atom indices; ignored where
        ``active`` is False.
    active : torch.Tensor
        Boolean, of the shape of ``kind``.
    alphabet : Alphabet
        The alphabet ``kind`` belongs to.
    """
    device = state.device
    rows = torch.arange(state.shape[0], device=device).view(-1, *[1] * (kind.dim() - 1)).expand_as(kind)
    gate = active.to(state.dtype)
    # The stop class indexes one past the move types; it is never active, so
    # clamping keeps the increment lookup in range without a branch.
    safe = kind.clamp(0, NUM_MOVES - 1)
    dii, djj, dij = (
        _increment(v, device, (NUM_MOVES,))[safe].to(state.dtype) * gate
        for v in (alphabet.dii, alphabet.djj, alphabet.dij)
    )
    state.index_put_((rows, i, i), dii, accumulate=True)
    state.index_put_((rows, j, j), djj, accumulate=True)
    state.index_put_((rows, i, j), dij, accumulate=True)
    state.index_put_((rows, j, i), dij, accumulate=True)


def masked_log_probs(
    move_logits: torch.Tensor,
    stop_logit: torch.Tensor,
    moves_ok: torch.Tensor,
    stop_ok: torch.Tensor,
) -> torch.Tensor:
    """Flatten the head into one masked log-softmax over ``NUM_MOVES * N * N + 1``.

    Inadmissible classes are driven to ``-inf`` *before* the normalisation, so no
    probability mass whatever is assigned to a move that would leave the matrix
    unrepresentable, or to a stop that would emit a state the reconstruction
    rejects.  That is the mechanism by which both guarantees are properties of the
    parameterisation and not of the sampler.

    Returns
    -------
    torch.Tensor
        ``(B, NUM_MOVES * N * N + 1)`` log-probabilities; the last class is stop.
    """
    b = move_logits.shape[0]
    logits = torch.cat([move_logits.reshape(b, -1), stop_logit[:, None]], dim=1).float()
    admissible = torch.cat([moves_ok.reshape(b, -1), stop_ok[:, None]], dim=1)
    return logits.masked_fill(~admissible, -math.inf).log_softmax(dim=1)
