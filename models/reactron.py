"""Reactron: graph electron-flow model (Chen et al., 2025).

https://arxiv.org/pdf/2503.10197

"""

from __future__ import annotations

import heapq

import numpy as np
import torch
from torch import nn

from chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    Changes,
    apply_changes,
    product_smiles_from_be,
)
from models.base import BaseMechModel, StepResult, make_step_result
from models.recon import reconstruct

_DELTA_RANGE = 2  #: Bond-order changes span [-2, +2] -> 5 classes.
_NUM_CLASSES = 2 * _DELTA_RANGE + 1
_MAX_DIST_BUCKET = 11  #: 0..8 plus far-same-molecule (9) and different-molecule (10).
_DECODE_CAP = 256  #: Max cell-flip subsets explored per step while seeking conserving decodes.


class MPNN(nn.Module):
    """GRU-based message-passing encoder.

    Parameters
    ----------
    dim : int
        Hidden dimension.
    iters : int
        Message-passing iterations.
    """

    def __init__(self, dim: int, iters: int):
        super().__init__()
        self.atom_emb = nn.Embedding(len(ELEM_LIST), dim, padding_idx=0)
        self.scalar = nn.Linear(NUM_ATOM_SCALARS, dim)
        self.message = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(dim, dim)
        self.iters = iters

    def forward(self, atom_index, atom_scalars, bond_order, node_mask):
        """Return contextualized ``(B, N, dim)`` atom embeddings."""
        # Bond-order-weighted adjacency (not binary): messages scale with bond order
        # so the encoder sees the current orders it must predict changes to.
        # Binarising discarded that information.  Diagonal is already zero.
        adjacency = bond_order
        h = self.atom_emb(atom_index) + self.scalar(atom_scalars)
        b, n, d = h.shape
        for _ in range(self.iters):
            aggregated = torch.matmul(adjacency, self.message(h))
            h = self.gru(aggregated.reshape(b * n, d), h.reshape(b * n, d)).view(b, n, d)
            h = h * node_mask.unsqueeze(-1)
        return h


class Reactron(BaseMechModel):
    """Graph electron-flow model predicting discrete BE-matrix changes.

    Parameters
    ----------
    dim : int
        Hidden dimension.
    mp_iters : int
        Message-passing iterations.
    attn_layers : int
        Number of reactive-attention layers.
    heads : int
        Attention heads.
    aux_weight : float
        Weight of the source/sink auxiliary losses.
    """

    def __init__(
        self,
        dim: int = 128,
        mp_iters: int = 3,
        attn_layers: int = 3,
        heads: int = 4,
        aux_weight: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.aux_weight = aux_weight
        self.encoder = MPNN(dim, mp_iters)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, 0.1, batch_first=True, norm_first=True
        )
        self.attention = nn.TransformerEncoder(layer, attn_layers)
        self.dist_emb = nn.Embedding(_MAX_DIST_BUCKET, dim)
        self.bond_head = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, _NUM_CLASSES))
        self.lone_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, _NUM_CLASSES))
        self.source_head = nn.Linear(dim, 1)
        self.sink_head = nn.Linear(dim, 1)
        # The bond head materialises a dense (B, N, N, dim) pre-activation grid;
        # in eager mode its broadcasts, distance gather and ReLU each launch a
        # separate memory-bound kernel over that grid, which dominated the step
        # time (one epoch ran for hours).  Compiling the training forward fuses
        # them — mirroring FlowER.  Only the **tensor-only** ``_forward_t`` is
        # wrapped (not ``_forward``, which carries the batch dict): dynamo guards
        # on ``len(batch['products'])`` and would recompile on every distinct
        # batch size, thrashing the recompile limit.  ``dynamic=True`` marks the
        # tensor shapes dynamic so the BucketBatchSampler's many molecule sizes
        # share one kernel.  Wrapping a method (not a submodule) leaves the
        # checkpoint state-dict keys unchanged; ``predict`` keeps its eager path.
        self._forward_t = torch.compile(self._forward_t, dynamic=True)

    @property
    def model_name(self) -> str:
        return "reactron"

    def _encode(
        self,
        atom_index: torch.Tensor,
        atom_scalars: torch.Tensor,
        bond_order: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode graph tensors into contextual atom embeddings + node mask.

        Takes explicit tensors (not the batch dict) so the compiled
        :meth:`_forward_t` traces a pure-tensor graph with no Python-object guards.

        Parameters
        ----------
        atom_index, atom_scalars, bond_order : torch.Tensor
            Collated graph tensors.
        lengths : torch.Tensor
            ``(B,)`` true atom counts.

        Returns
        -------
        tuple
            ``(h, node_mask)`` with ``h`` of shape ``(B, N, dim)``.
        """
        n = atom_index.size(1)
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        h = self.encoder(atom_index, atom_scalars, bond_order, node_mask)
        h = self.attention(h, src_key_padding_mask=~node_mask)
        return h, node_mask

    def _bond_logits(self, h: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        """Score every atom pair into ``(·, N, N, num_classes)`` bond-change logits.

        The head's first linear over ``[h_i, h_j, dist_emb]`` is factorised: its
        weight splits into three ``(dim, dim)`` blocks so the per-atom projections
        ``h W_iᵀ`` and ``h W_jᵀ`` are computed once on the ``(·, N, dim)`` tensor
        and broadcast into the pair.  The distance term ``dist_emb(dist) W_dᵀ`` is
        collapsed onto the ``_MAX_DIST_BUCKET`` distinct buckets: the
        ``(buckets, dim)`` projection table ``dist_emb.weight W_dᵀ`` is formed once
        and gathered by ``dist``, so the full ``(·, N, N, dim)`` embedding grid and
        its matmul are never materialised — only the gathered pre-activation grid
        is.  This is algebraically identical to concatenating and projecting the
        ``(·, N, N, 3*dim)`` pair tensor but avoids materialising it, cutting both
        the projection's cost ≈3× and the bond-head's peak memory.  Callers still
        crop to the real atom count to bound memory.

        Parameters
        ----------
        h : torch.Tensor
            ``(·, N, dim)`` atom embeddings.
        dist : torch.Tensor
            ``(·, N, N)`` graph-distance buckets.

        Returns
        -------
        torch.Tensor
            ``(·, N, N, num_classes)`` bond-change logits.
        """
        d = h.shape[-1]
        first, _, last = self.bond_head
        w_i, w_j, w_d = first.weight.split(d, dim=1)
        dist_proj = self.dist_emb.weight @ w_d.t()
        pre = (
            (h @ w_i.t()).unsqueeze(2)
            + (h @ w_j.t()).unsqueeze(1)
            + dist_proj[dist]
            + first.bias
        )
        return last(torch.relu(pre))

    def _forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unpack the batch dict and dispatch to the compiled tensor core.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        tuple
            ``(bond_logits, lone_logits, source_logit, sink_logit, node_mask)``
        """
        return self._forward_t(
            batch["atom_index"], batch["atom_scalars"], batch["bond_order"], batch["dist"], batch["lengths"]
        )

    def _forward_t(
        self,
        atom_index: torch.Tensor,
        atom_scalars: torch.Tensor,
        bond_order: torch.Tensor,
        dist: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tensor-only forward (the ``torch.compile`` target).

        Parameters
        ----------
        atom_index, atom_scalars, bond_order, dist : torch.Tensor
            Collated graph tensors.
        lengths : torch.Tensor
            ``(B,)`` true atom counts.

        Returns
        -------
        tuple
            ``(bond_logits, lone_logits, source_logit, sink_logit, node_mask)``
        """
        h, node_mask = self._encode(atom_index, atom_scalars, bond_order, lengths)
        bond_logits = self._bond_logits(h, dist)
        lone_logits = self.lone_head(h)
        return bond_logits, lone_logits, self.source_head(h).squeeze(-1), self.sink_head(h).squeeze(-1), node_mask

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Cross-entropy over bond/lone-pair change classes plus aux losses.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        bond_logits, lone_logits, source_logit, sink_logit, node_mask = self._forward(batch)
        pair_mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)).reshape(-1)
        bond_loss = nn.functional.cross_entropy(
            bond_logits.reshape(-1, _NUM_CLASSES)[pair_mask], batch["bond_delta"].reshape(-1)[pair_mask]
        )
        node_flat = node_mask.reshape(-1)
        lone_loss = nn.functional.cross_entropy(
            lone_logits.reshape(-1, _NUM_CLASSES)[node_flat], batch["lone_delta"].reshape(-1)[node_flat]
        )
        source_loss = nn.functional.binary_cross_entropy_with_logits(
            source_logit[node_mask], batch["source"][node_mask]
        )
        sink_loss = nn.functional.binary_cross_entropy_with_logits(
            sink_logit[node_mask], batch["sink"][node_mask]
        )
        return bond_loss + lone_loss + self.aux_weight * (source_loss + sink_loss)

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Sample discrete BE-matrix changes from the head distributions.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Number of samples per step.

        Returns
        -------
        list of StepResult
            One result per step.
        """
        h, _ = self._encode(
            batch["atom_index"], batch["atom_scalars"], batch["bond_order"], batch["lengths"]
        )
        lone_logits = self.lone_head(h)
        reactant_mols = batch["reactant_mols"]
        reactant_be = batch["reactant_be"]
        dist = batch["dist"]
        b = len(batch["reactants"])
        sizes = batch["lengths"].tolist()

        # Score the pairwise bond head one molecule at a time, cropped to its real
        # atom count, so the full padded (B, N, N, 3*dim) pair tensor is never
        # materialised — that allocation is what OOM-killed large-N batches.
        # Decode the K most-probable redistributions exactly (k-best over the
        # independent per-cell categoricals) and rank them by joint log-probability.
        # make_step_result drops the invalid ones, so Top-1 becomes the
        # most-probable *valid* redistribution: when the raw argmax (MAP) emits a
        # non-conserving, invalid product, a slightly-less-probable valid neighbour
        # takes its place.  The earlier per-cell stochastic sampling flipped
        # near-certain no-change cells at random and wrecked validity/conservation.
        matrices = []
        cand_scores = []
        for bi in range(b):
            size = sizes[bi]
            bond_logits = self._bond_logits(h[bi : bi + 1, :size], dist[bi : bi + 1, :size, :size])
            bond_prob = torch.softmax(bond_logits[0], dim=-1).cpu().numpy()
            lone_prob = torch.softmax(lone_logits[bi, :size], dim=-1).cpu().numpy()
            decoded = self._topk_changes(bond_prob, lone_prob, size, num_samples)
            matrices.append([apply_changes(reactant_be[bi], changes) for changes, _ in decoded])
            cand_scores.append([score for _, score in decoded])
        candidates = reconstruct(reactant_mols, matrices, cand_scores, product_smiles_from_be)
        return [make_step_result(c, len(c), aggregate="max") for c in candidates]

    @staticmethod
    def _topk_changes(
        bond_prob: np.ndarray, lone_prob: np.ndarray, size: int, k: int
    ) -> list[tuple[Changes, float]]:
        """Enumerate the ``k`` most-probable electron redistributions exactly.

        The bond/lone heads define independent per-cell categoricals, so the joint
        log-probability of a redistribution is the sum of the chosen cells' log
        probabilities.  The most probable joint assignment is the per-cell argmax
        (MAP); every other assignment flips some cells to a lower-ranked class at an
        additive cost.  Restricting each cell to its single best alternative, the
        ``k`` highest-probability assignments are the ``k`` lowest-cost subsets of
        flips, enumerated in increasing total cost with a heap (the classic
        k-smallest-subset-sum recurrence).  Only the upper-triangular bond pairs are
        decoded since the BE matrix is symmetric.

        Parameters
        ----------
        bond_prob : np.ndarray
            ``(N, N, num_classes)`` bond-change probabilities.
        lone_prob : np.ndarray
            ``(N, num_classes)`` lone-pair-change probabilities.
        size : int
            Number of atoms in this molecule.
        k : int
            Number of redistributions to return.

        Returns
        -------
        list of (Changes, float)
            Up to ``k`` electron-conserving redistributions (net BE change zero, as a
            mechanistic step requires) in decreasing joint log-probability, so Top-1
            is the most-probable conserving redistribution.  Falls back to the raw
            MAP if no conserving redistribution is found within the search budget.
        """
        ii, jj = np.triu_indices(size, k=1)
        n_bond = ii.size
        logp = np.log(np.concatenate([bond_prob[:size, :size][ii, jj], lone_prob[:size]], axis=0) + 1e-12)
        rows = np.arange(logp.shape[0])
        best = logp.argmax(1)
        runner = logp.copy()
        runner[rows, best] = -np.inf
        second = runner.argmax(1)
        cost = logp[rows, best] - logp[rows, second]
        order = rows[np.isfinite(cost)][np.argsort(cost[np.isfinite(cost)])]
        c = cost[order]
        map_logp = float(logp[rows, best].sum())

        # Enumerate cell-flip subsets (MAP cell -> its runner-up) in increasing cost,
        # i.e. decreasing joint probability, with a heap driving the classic
        # k-smallest-subset-sum recurrence (the empty subset is the MAP).  Keep only
        # electron-conserving redistributions: a mechanistic step conserves electrons,
        # so the net BE change must be zero.  They surface in decreasing-probability
        # order, so Top-1 is the most-probable conserving redistribution.
        kept: list[tuple[float, tuple[int, ...]]] = []
        if int((best - _DELTA_RANGE).sum()) == 0:
            kept.append((map_logp, ()))
        heap: list[tuple[float, tuple[int, ...]]] = [(float(c[0]), (0,))] if order.size else []
        explored = 0
        while heap and len(kept) < k and explored < _DECODE_CAP:
            total, idxs = heapq.heappop(heap)
            explored += 1
            cls = best.copy()
            cls[order[list(idxs)]] = second[order[list(idxs)]]
            if int((cls - _DELTA_RANGE).sum()) == 0:
                kept.append((map_logp - total, idxs))
            nxt = idxs[-1] + 1
            if nxt < order.size:
                heapq.heappush(heap, (total - float(c[idxs[-1]]) + float(c[nxt]), idxs[:-1] + (nxt,)))
                heapq.heappush(heap, (total + float(c[nxt]), idxs + (nxt,)))

        # Fall back to the MAP if no conserving redistribution was found in budget.
        kept = kept or [(map_logp, ())]
        out = []
        for score, idxs in kept:
            cls = best.copy()
            cls[order[list(idxs)]] = second[order[list(idxs)]]
            delta = cls - _DELTA_RANGE
            bond_delta, lone_delta = delta[:n_bond], delta[n_bond:]
            nz = bond_delta != 0
            bonds = list(zip(ii[nz].tolist(), jj[nz].tolist(), bond_delta[nz].tolist()))
            lone = [(int(a), int(d)) for a, d in enumerate(lone_delta) if d != 0]
            out.append((Changes(bonds=bonds, lone=lone), score))
        return out
