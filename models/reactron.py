"""BE-matrix-delta electron-redistribution model (FlowER family).

Predicts, for the reactant graph, a discrete change to the bond-electron (BE)
matrix: a per-pair bond-order delta (in [-2, +2]) and a per-atom lone-pair
delta.  A mechanistic step is decoded as the most-probable *electron-conserving*
redistribution of those deltas (see :meth:`Reactron._topk_changes`).

The model borrows two ideas from Reactron (Chen et al., 2025,
https://arxiv.org/pdf/2503.10197) -- the GRU message-passing encoder and a
source/sink "reactive" scoring of atoms -- and keeps its name, but it is **not**
a reimplementation of that paper.  Reactron predicts a single electron-pushing
arrow per step via a ``k**2 + 1`` path classifier built from reactive-pooled
source x sink atom candidates, splitting hydrogens/bonds into extra graph
vertices and attending over the constructed paths.  This model instead predicts
the dense BE-matrix delta directly, keeps the graph at |V| heavy atoms, attends
over atoms (not paths), and never constructs arrow paths.  The source/sink heads
here are only an auxiliary training signal that regularises the encoder; they
are not consulted at decode time.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
import torch
from torch import nn

from chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    Changes,
    apply_arrow,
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
        # Messages are weighted by the (non-binary) bond order rather than a binary
        # adjacency, so the encoder sees the current orders it must predict changes
        # to; binarising would discard that, and the diagonal is already zero.  Edge
        # features beyond the scalar order are not embedded -- a deliberate
        # simplification, not Reactron's edge-conditioned message (its Eq. 1).
        h = self.atom_emb(atom_index) + self.scalar(atom_scalars)
        b, n, d = h.shape
        for _ in range(self.iters):
            aggregated = torch.matmul(bond_order, self.message(h))
            h = self.gru(aggregated.reshape(b * n, d), h.reshape(b * n, d)).view(b, n, d)
            h = h * node_mask.unsqueeze(-1)
        return h


class Reactron(BaseMechModel):
    """Graph model predicting discrete BE-matrix changes (see module docstring).

    Named after Reactron (Chen et al., 2025) and reusing its GRU-MPNN encoder and
    source/sink atom scoring, but predicting a dense bond/lone-pair delta rather
    than electron-pushing arrow paths.

    Parameters
    ----------
    dim : int
        Hidden dimension.
    mp_iters : int
        Message-passing iterations.
    attn_layers : int
        Number of transformer self-attention layers over the atom embeddings.
    heads : int
        Attention heads.
    aux_weight : float
        Weight of the auxiliary source/sink classification losses.  These heads
        are a training-only regulariser; they are not used during decoding.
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
        # Auxiliary source/sink atom scoring: trained against per-atom reactive
        # labels to regularise the encoder, but NOT consulted by ``predict`` --
        # decoding reads only the bond/lone delta heads.  (In Reactron the analogous
        # source/sink pooling *constructs* the arrow-path candidates; here it is a
        # discarded training-time signal.)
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
            Up to ``k`` electron-conserving redistributions in decreasing joint
            log-probability, so Top-1 is the most-probable conserving redistribution.
            Conservation here is the *global* constraint that the summed BE delta is
            zero -- necessary for a mechanistic step but not sufficient; per-atom
            valence validity is enforced downstream by RDKit sanitisation in
            ``make_step_result``, which drops the invalid decodes.  Falls back to the
            raw MAP if no conserving redistribution is found within the search budget.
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
        # globally electron-conserving redistributions: a mechanistic step conserves
        # electrons, so the summed BE delta must be zero (a necessary, not sufficient,
        # filter -- per-atom valence is checked downstream by RDKit).  They surface in
        # decreasing-probability order, so Top-1 is the most-probable such candidate.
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


# ===========================================================================
# Faithful Reactron (Chen et al., 2025): reactive pooling + arrow prediction
# ===========================================================================

class ReactiveAttention(nn.Module):
    """Multi-head attention over path candidates with a LocalTransform gated skip.

    Implements Reactron's reactivity-attention block (Chen et al., 2025, Eq. 8):
    standard scaled dot-product multi-head attention over the ``k**2`` pooled path
    candidates, whose output is merged back through a sigmoid-gated residual (the
    skip + gated transformation of LocalTransform) followed by a feed-forward
    sublayer.

    Parameters
    ----------
    dim : int
        Candidate feature dimension.
    heads : int
        Number of attention heads.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gate = nn.Linear(2 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.ReLU(), nn.Linear(dim * 4, dim))
        self.norm_ff = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Update ``(B, k**2, dim)`` path features by gated reactive attention."""
        a, _ = self.attn(x, x, x, need_weights=False)
        g = torch.sigmoid(self.gate(torch.cat([x, a], dim=-1)))
        x = self.norm(x + g * a)
        return self.norm_ff(x + self.ff(x))


class ReactronFaithful(BaseMechModel):
    """Faithful Reactron (Chen et al., 2025): single-arrow ``k**2 + 1`` prediction.

    A reimplementation of Reactron following the paper's actual mechanism --
    *sequentially predicting the electron movements of the arrow-pushing diagram* --
    rather than a dense BE-matrix delta.  Each elementary step is decomposed into an
    ordered sequence of single electron-pair **arrows** ``(source, sink)``
    (:func:`chem.electron_arrows`); the model predicts one arrow at a time and rolls
    them out, re-encoding the intermediate BE matrix after each, until it predicts
    the *null* (stop) class.  The per-step pipeline mirrors the paper:

    1. GRU-MPNN atom encoder (Eq. 1), bond-order-weighted messages, re-run on the
       intermediate graph before every arrow.
    2. **Reactive pooling** (Eqs. 4-5): two MLPs score every atom's source and sink
       reactivity; the top-``pool_k`` source and top-``pool_k`` sink atoms are kept,
       giving ``k**2`` candidate arrows -- the paper's ``O((V+E)**2) -> O(k**2)``
       efficiency win.
    3. **Path candidates** (Eqs. 6-7): each candidate is ``[h_source || h_sink ||
       dist_emb]`` with the graph-distance buckets, projected to ``dim``.
    4. **Reactive attention** (Eq. 8): :class:`ReactiveAttention` layers exchange
       information across the ``k**2`` candidates.
    5. **Path classifier** (Eqs. 9-10): a per-candidate score plus a learned null
       logit, softmaxed over ``k**2 + 1`` classes (null = stop).

    The loss is Eq. 11: ``CE(path) + lambda (CE(source) + CE(sink))`` with path
    label smoothing and ``lambda = 1`` on the first epoch, ``aux_weight`` after.

    Faithfulness note.  Hydrogens are explicit atoms here, so the paper's
    hydrogen-vertex split (Eq. 2) is already provided by the graph.  A single arrow
    ``(source, sink)`` is applied by :func:`chem.apply_arrow`, which *forms* a bond
    (source donates a lone pair) when the two atoms are unbonded and *breaks* one
    (localizing the pair on the sink) otherwise -- so a breaking-bond source is
    represented by its atom pair rather than a separate bond vertex (Eq. 3), and no
    chain interior ever needs reconstructing.  Steps that are not a single
    alternating electron flow are unrepresentable and collapse to null (the
    linear-electron-flow ceiling).

    Parameters
    ----------
    dim : int
        Hidden dimension (paper: 128).
    mp_iters : int
        GRU message-passing iterations (paper: 3).
    attn_layers : int
        Reactive-attention layers (paper: 3).
    heads : int
        Attention heads (paper: 4).
    pool_k : int
        Source/sink atoms kept by pooling (paper: 8).
    aux_weight : float
        Weight ``lambda`` on the pooling loss after the first epoch (paper: 0.5).
    label_smoothing : float
        Path-classifier label smoothing (paper: 0.01).
    max_arrows : int
        Roll-out cap on the number of decoded arrows per step.
    """

    def __init__(
        self,
        dim: int = 128,
        mp_iters: int = 3,
        attn_layers: int = 3,
        heads: int = 4,
        pool_k: int = 8,
        aux_weight: float = 0.5,
        label_smoothing: float = 0.01,
        max_arrows: int = 8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.k = pool_k
        self.aux_weight = aux_weight
        self.label_smoothing = label_smoothing
        self.max_arrows = max_arrows
        self.encoder = MPNN(dim, mp_iters)
        self.source_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))  # Eq 4
        self.sink_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))    # Eq 5
        self.dist_emb = nn.Embedding(_MAX_DIST_BUCKET, dim)                                  # Eq 7
        self.pair_proj = nn.Linear(3 * dim, dim)                                             # Eq 6
        self.reactive = nn.ModuleList([ReactiveAttention(dim, heads) for _ in range(attn_layers)])  # Eq 8
        self.path_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))    # Eq 9
        self.null_logit = nn.Parameter(torch.zeros(1))                                       # Eq 10 null class

    @property
    def model_name(self) -> str:
        return "reactron_faithful"

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _node_mask(self, lengths: torch.Tensor, n: int) -> torch.Tensor:
        """Boolean ``(B, N)`` real-atom mask."""
        return torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]

    def _intermediate_bond_orders(self, batch: dict) -> torch.Tensor:
        """Bond-order adjacencies ``M_0..M_A`` after each ground-truth arrow.

        Applies the arrow sequence one pair at a time: an arrow *forms* a bond
        (+1 order) if the atoms are currently unbonded, else *breaks* one (-1).

        Parameters
        ----------
        batch : dict
            Collated batch with ``bond_order`` ``(B, N, N)``, ``arrows`` ``(B, A, 2)``
            and ``arrow_count`` ``(B,)``.

        Returns
        -------
        torch.Tensor
            ``(B, A + 1, N, N)`` intermediate bond-order adjacencies.
        """
        bo = batch["bond_order"]
        arrows = batch["arrows"]
        count = batch["arrow_count"]
        b, n, _ = bo.shape
        a_max = arrows.size(1)
        batch_idx = torch.arange(b, device=bo.device)
        orders = [bo]
        current = bo
        for p in range(a_max):
            s = arrows[:, p, 0]
            t = arrows[:, p, 1]
            valid = (s >= 0) & (t >= 0) & (p < count)
            ss, tt = s.clamp(min=0), t.clamp(min=0)
            exists = current[batch_idx, ss, tt] > 0
            delta = torch.where(exists, -1.0, 1.0) * valid.float()
            current = current.clone()
            current[batch_idx, ss, tt] = current[batch_idx, ss, tt] + delta
            current[batch_idx, tt, ss] = current[batch_idx, tt, ss] + delta
            orders.append(current)
        return torch.stack(orders, dim=1)

    def _encode(self, batch: dict, bond_orders: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """Encode a ``(B, P, N, N)`` stack of graphs -> ``(B, P, N, dim)`` embeddings."""
        b, p, n, _ = bond_orders.shape
        atom_index = batch["atom_index"].unsqueeze(1).expand(b, p, n).reshape(b * p, n)
        atom_scalars = batch["atom_scalars"].unsqueeze(1).expand(b, p, n, NUM_ATOM_SCALARS).reshape(b * p, n, -1)
        mask = node_mask.unsqueeze(1).expand(b, p, n).reshape(b * p, n)
        h = self.encoder(atom_index, atom_scalars, bond_orders.reshape(b * p, n, n), mask)
        return h.view(b, p, n, -1)

    # ------------------------------------------------------------------
    # Pooling + candidate scoring
    # ------------------------------------------------------------------

    def _pool(self, score: torch.Tensor, node_mask: torch.Tensor, force: torch.Tensor | None) -> torch.Tensor:
        """Top-``k`` reactive-pooling indices, teacher-forcing ``force`` atoms in."""
        neg = torch.finfo(score.dtype).min
        score = score.masked_fill(~node_mask, neg)
        if force is not None:
            score = score.masked_fill(force, -neg)
        return score.topk(min(self.k, score.size(1)), dim=1).indices

    def _candidate_logits(self, h: torch.Tensor, src_pool: torch.Tensor, sink_pool: torch.Tensor,
                          dist: torch.Tensor) -> torch.Tensor:
        """Score the ``k**2`` candidate arrows plus the null class (Eqs 6-10).

        Parameters
        ----------
        h : torch.Tensor
            ``(M, N, dim)`` atom embeddings of the current graph(s).
        src_pool, sink_pool : torch.Tensor
            ``(M, k)`` pooled source and sink atom indices.
        dist : torch.Tensor
            ``(M, N, N)`` graph-distance buckets.

        Returns
        -------
        torch.Tensor
            ``(M, k**2 + 1)`` logits (last column is the null/stop class).
        """
        m, n, d = h.shape
        k = src_pool.size(1)
        hs = h.gather(1, src_pool.unsqueeze(-1).expand(m, k, d))                 # (M,k,d)
        ht = h.gather(1, sink_pool.unsqueeze(-1).expand(m, k, d))               # (M,k,d)
        d_sp = dist.gather(1, src_pool.unsqueeze(-1).expand(m, k, n)).gather(
            2, sink_pool.unsqueeze(1).expand(m, k, k)
        )                                                                       # (M,k,k)
        pair = self.pair_proj(torch.cat([
            hs.unsqueeze(2).expand(m, k, k, d),
            ht.unsqueeze(1).expand(m, k, k, d),
            self.dist_emb(d_sp),
        ], dim=-1))                                                             # (M,k,k,d)  (Eqs 6-7)
        x = pair.reshape(m, k * k, d)
        for layer in self.reactive:                                            # Eq 8
            x = layer(x)
        path_logit = self.path_head(x).squeeze(-1)                             # (M,k*k)  (Eq 9)
        return torch.cat([path_logit, self.null_logit.expand(m, 1)], dim=-1)   # (M,k*k+1)  (Eq 10)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Eq 11: path CE over the arrow roll-out plus the pooling CE.

        Re-encodes every intermediate graph and, at each roll-out position, teacher-
        forces the ground-truth arrow's source/sink into the pools, forms the
        ``k**2`` candidates, and cross-entropies the classifier against the true
        arrow index (or the null class at the terminal position).

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = self._node_mask(lengths, n)
        bond_orders = self._intermediate_bond_orders(batch)          # (B, A+1, N, N)
        h_all = self._encode(batch, bond_orders, node_mask)          # (B, A+1, N, d)
        b, positions = h_all.size(0), h_all.size(1)
        arrows, count, dist = batch["arrows"], batch["arrow_count"], batch["dist"]
        a_max = arrows.size(1)
        batch_idx = torch.arange(b, device=lengths.device)

        ce_sum = h_all.new_zeros(())
        ce_cnt = h_all.new_zeros(())
        pool_sum = h_all.new_zeros(())
        pool_cnt = h_all.new_zeros(())
        for p in range(positions):
            active = p <= count                                      # positions 0..count per example
            is_arrow = p < count                                     # a real arrow (else null/inactive)
            h_p = h_all[:, p]
            src_score = self.source_head(h_p).squeeze(-1)
            sink_score = self.sink_head(h_p).squeeze(-1)
            s_p = (arrows[:, p, 0] if p < a_max else arrows.new_full((b,), -1)).clamp(min=0)
            t_p = (arrows[:, p, 1] if p < a_max else arrows.new_full((b,), -1)).clamp(min=0)
            src_force = torch.zeros(b, n, dtype=torch.bool, device=lengths.device)
            sink_force = torch.zeros(b, n, dtype=torch.bool, device=lengths.device)
            src_force[batch_idx, s_p] = is_arrow
            sink_force[batch_idx, t_p] = is_arrow
            src_pool = self._pool(src_score, node_mask, src_force)
            sink_pool = self._pool(sink_score, node_mask, sink_force)
            logits = self._candidate_logits(h_p, src_pool, sink_pool, dist)
            # A batch of molecules all smaller than ``self.k`` pools fewer than k
            # atoms, so the candidate grid (and null index) shrink to the actual pool
            # width; the target must use that same width or it exceeds the class count.
            kk = src_pool.size(1)
            src_rank = (src_pool == s_p.unsqueeze(1)).float().argmax(1)
            sink_rank = (sink_pool == t_p.unsqueeze(1)).float().argmax(1)
            target = torch.where(is_arrow, src_rank * kk + sink_rank, logits.new_full((b,), kk * kk).long())
            ce = nn.functional.cross_entropy(
                logits, target, reduction="none", label_smoothing=self.label_smoothing
            )
            ce_sum = ce_sum + (ce * active.float()).sum()
            ce_cnt = ce_cnt + active.float().sum()
            # Pooling CE (Eqs 4-5): reactive atoms are this arrow's source/sink; at
            # the null position there are none, teaching the pooling to go quiet.
            node_active = active.unsqueeze(1) & node_mask
            pool_sum = pool_sum + nn.functional.binary_cross_entropy_with_logits(
                src_score[node_active], src_force[node_active].float(), reduction="sum"
            ) + nn.functional.binary_cross_entropy_with_logits(
                sink_score[node_active], sink_force[node_active].float(), reduction="sum"
            )
            pool_cnt = pool_cnt + 2.0 * node_active.sum()

        lam = 1.0 if self.current_epoch == 0 else self.aux_weight
        return ce_sum / ce_cnt.clamp_min(1.0) + lam * (pool_sum / pool_cnt.clamp_min(1.0))

    # ------------------------------------------------------------------
    # Prediction (sequential arrow roll-out with beam search)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Roll out arrows from the reactant, beam-searching over the ``k**2 + 1``.

        Each beam carries its own running BE matrix; at every roll-out step the
        intermediate graph is re-encoded, the classifier scores ``k**2`` arrows plus
        the null (stop) class, and each beam either stops or applies its best arrows.
        A stopped beam's BE matrix is the predicted product.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Beam width.

        Returns
        -------
        list of StepResult
            One result per step.
        """
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = self._node_mask(lengths, n)
        reactant_mols, reactant_be = batch["reactant_mols"], batch["reactant_be"]
        return [
            self._beam_one(batch, bi, node_mask, reactant_be[bi], reactant_mols[bi], num_samples)
            for bi in range(len(reactant_mols))
        ]

    def _beam_one(self, batch, bi, node_mask, rbe, reactant_mol, beam):
        """Arrow-roll-out beam search for one step ``bi`` -> ranked StepResult."""
        device = node_mask.device
        n = node_mask.size(1)
        n_real = rbe.shape[0]
        dist_bi = batch["dist"][bi]
        atom_index = batch["atom_index"][bi : bi + 1]
        atom_scalars = batch["atom_scalars"][bi : bi + 1]
        mask1 = node_mask[bi : bi + 1]
        beams = [(rbe.copy(), 0.0)]                     # (running BE, log-prob)
        finished: list[tuple] = []
        for _ in range(self.max_arrows):
            if not beams:
                break
            bos = torch.zeros(len(beams), n, n, device=device)
            for li, (be, _) in enumerate(beams):
                blk = be.copy()
                np.fill_diagonal(blk, 0.0)
                bos[li, :n_real, :n_real] = torch.as_tensor(blk, dtype=torch.float, device=device)
            h = self.encoder(atom_index.expand(len(beams), n), atom_scalars.expand(len(beams), n, NUM_ATOM_SCALARS),
                             bos, mask1.expand(len(beams), n))
            src_score = self.source_head(h).squeeze(-1)
            sink_score = self.sink_head(h).squeeze(-1)
            src_pool = self._pool(src_score, mask1.expand(len(beams), n), None)
            sink_pool = self._pool(sink_score, mask1.expand(len(beams), n), None)
            logp = torch.log_softmax(
                self._candidate_logits(h, src_pool, sink_pool, dist_bi.unsqueeze(0).expand(len(beams), n, n)), dim=-1
            )
            # Pool width can be < self.k for tiny molecules; the null index and the
            # source/sink unravelling must use the actual width, not self.k.
            k = src_pool.size(1)
            candidates = []
            for li, (be, lp) in enumerate(beams):
                candidates.append((lp + float(logp[li, k * k]), be, True))         # null = stop
                topv, topi = logp[li, : k * k].topk(min(beam, k * k))
                for v, flat in zip(topv.tolist(), topi.tolist()):
                    si, ti = int(src_pool[li, flat // k]), int(sink_pool[li, flat % k])
                    if si < n_real and ti < n_real and si != ti:
                        candidates.append((lp + float(v), apply_arrow(be, si, ti), False))
            candidates.sort(key=lambda c: c[0], reverse=True)
            beams = []
            for score, be, stop in candidates[:beam]:
                if stop:
                    finished.append((be, score))
                else:
                    beams.append((be, score))
            finished = sorted(finished, key=lambda c: c[1], reverse=True)[:beam]
        finished.extend([(be, score) for be, score in beams])
        return self._decode(finished, rbe, reactant_mol, beam)

    def _decode(self, finished, rbe, reactant_mol, beam):
        """Rank finished beams' BE matrices into a StepResult."""
        pairs = sorted(finished, key=lambda c: c[1], reverse=True)[:beam] or [(rbe.copy(), 0.0)]
        matrices = [be for be, _ in pairs]
        top = max(s for _, s in pairs)
        cand_scores = [math.exp(s - top) for _, s in pairs]
        candidates = reconstruct([reactant_mol], [matrices], [cand_scores], product_smiles_from_be)
        return make_step_result(candidates[0], beam, aggregate="max")
