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

import numpy as np
import torch
from torch import nn

from chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    Changes,
    apply_changes,
    path_to_changes,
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
# Faithful Reactron (Chen et al., 2025): reactive pooling + path prediction
# ===========================================================================

def _enumerate_alt_paths(
    bonded: np.ndarray, source: int, sink: int, max_bonds: int, cap: int = 64
) -> list[list[int]]:
    """Enumerate alternating remove/add electron paths from ``source`` to ``sink``.

    An electron path is a chain of atoms whose consecutive edges alternate between
    breaking an existing bond (remove) and forming a new one (add), starting with a
    remove — exactly the linear-electron-flow convention inverted by
    :func:`chem.path_to_changes`.  Reactron predicts only the path *endpoints*
    (the reactive source and sink atoms); the intermediate atoms that realise the
    arrow are recovered here by a bounded depth-first search over the reactant
    bond graph.

    Parameters
    ----------
    bonded : np.ndarray
        ``(N, N)`` boolean reactant adjacency (off-diagonal bond order > 0).
    source : int
        Path start atom (its first edge breaks a bond).
    sink : int
        Path end atom.
    max_bonds : int
        Maximum number of bonds (edges) in an enumerated path.
    cap : int
        Maximum number of paths to return (guards the rare high-degree blow-up).

    Returns
    -------
    list of list of int
        Atom-index paths from ``source`` to ``sink``; empty if none exist.
    """
    n = bonded.shape[0]
    out: list[list[int]] = []

    def dfs(current: int, visited: set[int], path: list[int], remove_next: bool) -> None:
        nbonds = len(path) - 1
        if current == sink and nbonds >= 1:
            out.append(list(path))
            return
        # The endpoints carry the only net change, so a path terminates at the sink;
        # stop once the bond budget is spent or enough paths are collected.
        if nbonds >= max_bonds or len(out) >= cap:
            return
        # On the final allowed bond the path must close onto the sink, so only the
        # sink is considered — this is what bounds the add-edge branching (which
        # could otherwise reach every non-bonded atom).
        targets = [sink] if nbonds == max_bonds - 1 else range(n)
        for b in targets:
            joins = bonded[current, b] if remove_next else (not bonded[current, b] and b != current)
            if joins and b not in visited:
                dfs(b, visited | {b}, path + [b], not remove_next)

    dfs(source, {source}, [source], True)
    return out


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
    """Faithful Reactron: reactive pooling + electron-path prediction.

    A close reimplementation of Reactron (Chen et al., 2025,
    https://arxiv.org/pdf/2503.10197) following its actual prediction mechanism
    rather than a dense bond-electron-matrix delta (see :class:`Reactron` for the
    latter).  The pipeline mirrors the paper:

    1. GRU-MPNN atom encoder (Eq. 1), bond-order-weighted messages.
    2. **Reactive pooling** (Eqs. 4-5): two MLPs score every atom as a reaction
       *source* and *sink*; the top-``k`` of each are kept, reducing the candidate
       set from ``O(N**2)`` to ``O(k**2)``.
    3. **Path candidates** (Eqs. 6-7): the ``k x k`` source-sink pairs, each
       featurised as ``[h_source || h_sink || dist_emb(bucket)]`` with the Eq. 7
       graph-distance buckets.
    4. **Reactive attention** (Eq. 8): :class:`ReactiveAttention` layers exchange
       information across the ``k**2`` candidates.
    5. **Path classifier** (Eqs. 9-10): a ``k**2 + 1`` softmax whose extra null
       class signals "stop" — used here for terminating steps and for steps whose
       electron flow is not a single alternating chain.

    The training target is the electron path's endpoints; the loss is Reactron's
    ``CE(path) + lambda * (CE(source) + CE(sink))`` (Eq. 11) with ``lambda = 1`` on
    the first epoch and ``aux_weight`` thereafter, plus path label smoothing.  At
    inference the predicted source/sink atoms are turned into product molecules by
    enumerating the alternating electron paths between them
    (:func:`_enumerate_alt_paths`).

    Faithfulness notes for this dataset.  Hydrogens are explicit atoms here, so the
    paper's hydrogen-vertex split (Eq. 2) — whose purpose is to expose implicit H
    as arrow termini — is already provided by the graph.  Electron-path endpoints
    are likewise always atoms, so source/sink pooling runs over atoms rather than
    additionally splitting bond vertices (Eq. 3); the core reactive-pooling /
    path-attention / null-path math is preserved.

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
        Source/sink atoms kept by reactive pooling (paper: 8).
    aux_weight : float
        Steady-state weight ``lambda`` on the source/sink losses (paper: 0.5).
    label_smoothing : float
        Label smoothing on the path cross-entropy (paper: 0.01).
    max_path_bonds : int
        Maximum bonds in a decoded electron path.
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
        max_path_bonds: int = 3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.k = pool_k
        self.aux_weight = aux_weight
        self.label_smoothing = label_smoothing
        self.max_path_bonds = max_path_bonds
        self.encoder = MPNN(dim, mp_iters)
        self.source_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.sink_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.dist_emb = nn.Embedding(_MAX_DIST_BUCKET, dim)
        self.path_proj = nn.Linear(3 * dim, dim)
        self.reactive = nn.ModuleList([ReactiveAttention(dim, heads) for _ in range(attn_layers)])
        self.path_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.null_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    @property
    def model_name(self) -> str:
        return "reactron_faithful"

    def _encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the batch graphs into ``(h, node_mask)`` atom embeddings."""
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        h = self.encoder(batch["atom_index"], batch["atom_scalars"], batch["bond_order"], node_mask)
        return h, node_mask

    def _pool_scores(self, h: torch.Tensor, node_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-atom source/sink reactive-pooling scores (Eqs. 4-5), padding masked."""
        neg = torch.finfo(h.dtype).min
        source = self.source_head(h).squeeze(-1).masked_fill(~node_mask, neg)
        sink = self.sink_head(h).squeeze(-1).masked_fill(~node_mask, neg)
        return source, sink

    def _path_logits(
        self,
        h: torch.Tensor,
        node_mask: torch.Tensor,
        src_idx: torch.Tensor,
        snk_idx: torch.Tensor,
        dist: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the ``k**2`` source x sink path candidates plus the null path.

        Parameters
        ----------
        h : torch.Tensor
            ``(B, N, dim)`` atom embeddings.
        node_mask : torch.Tensor
            ``(B, N)`` boolean atom mask.
        src_idx, snk_idx : torch.Tensor
            ``(B, k)`` pooled source / sink atom indices.
        dist : torch.Tensor
            ``(B, N, N)`` graph-distance buckets.
        lengths : torch.Tensor
            ``(B,)`` true atom counts.

        Returns
        -------
        tuple
            ``(path_logits, null_logit)`` of shapes ``(B, k**2)`` and ``(B, 1)``.
        """
        b, n, d = h.shape
        k = self.k
        hs = h.gather(1, src_idx.unsqueeze(-1).expand(b, k, d))
        ht = h.gather(1, snk_idx.unsqueeze(-1).expand(b, k, d))
        d_sn = dist.gather(1, src_idx.unsqueeze(-1).expand(b, k, n)).gather(
            2, snk_idx.unsqueeze(1).expand(b, k, k)
        )
        pair = torch.cat(
            [
                hs.unsqueeze(2).expand(b, k, k, d),
                ht.unsqueeze(1).expand(b, k, k, d),
                self.dist_emb(d_sn),
            ],
            dim=-1,
        )
        x = self.path_proj(pair).reshape(b, k * k, d)
        for layer in self.reactive:
            x = layer(x)
        path_logits = self.path_head(x).squeeze(-1)
        graph = (h * node_mask.unsqueeze(-1)).sum(1) / lengths.clamp_min(1).unsqueeze(-1)
        null_logit = self.null_head(graph)
        return path_logits, null_logit

    def _force_candidates(
        self, scores: torch.Tensor, gt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-``k`` pooling that injects the ground-truth atom (teacher forcing).

        The path target must lie inside the pooled candidate set, so during
        training the ground-truth source/sink atom replaces the lowest-scoring
        candidate whenever reactive pooling missed it.  The returned position is
        the column of the ground-truth atom within the candidate set.

        Parameters
        ----------
        scores : torch.Tensor
            ``(B, N)`` per-atom pooling scores.
        gt : torch.Tensor
            ``(B,)`` ground-truth atom index (``-1`` for null steps).

        Returns
        -------
        tuple
            ``(idx, gt_pos)`` of shapes ``(B, k)`` and ``(B,)``.
        """
        idx = scores.topk(self.k, dim=1).indices
        present = (idx == gt.unsqueeze(1)).any(dim=1)
        replace = (~present) & (gt >= 0)
        idx[replace, -1] = gt[replace]
        gt_pos = (idx == gt.clamp_min(0).unsqueeze(1)).float().argmax(dim=1)
        return idx, gt_pos

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Reactron's path + reactive-pooling cross-entropy (Eq. 11).

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        h, node_mask = self._encode(batch)
        source, sink = self._pool_scores(h, node_mask)
        gt_source, gt_sink, is_null = batch["gt_source"], batch["gt_sink"], batch["is_null"]
        src_idx, src_pos = self._force_candidates(source, gt_source)
        snk_idx, snk_pos = self._force_candidates(sink, gt_sink)
        path_logits, null_logit = self._path_logits(
            h, node_mask, src_idx, snk_idx, batch["dist"], batch["lengths"]
        )
        logits = torch.cat([path_logits, null_logit], dim=-1)
        null_class = torch.full_like(gt_source, self.k * self.k)
        target = torch.where(is_null, null_class, src_pos * self.k + snk_pos)
        path_loss = nn.functional.cross_entropy(logits, target, label_smoothing=self.label_smoothing)
        # Source/sink CE over the non-null steps only.  ``reduction="sum"`` over the
        # ignore-masked targets divided by the non-null count reproduces the mean,
        # but yields 0 (not NaN) for an all-null batch, which the bucketed sampler
        # occasionally produces when terminating steps cluster by length.
        denom = (~is_null).sum().clamp_min(1)
        source_loss = nn.functional.cross_entropy(source, gt_source, ignore_index=-1, reduction="sum") / denom
        sink_loss = nn.functional.cross_entropy(sink, gt_sink, ignore_index=-1, reduction="sum") / denom
        # Eq. 11 schedule: lambda = 1 on the first epoch, aux_weight afterwards.
        lam = 1.0 if self.current_epoch == 0 else self.aux_weight
        return path_loss + lam * (source_loss + sink_loss)

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Decode product candidates from the predicted source/sink path scores.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Number of path candidates to expand into products per step.

        Returns
        -------
        list of StepResult
            One result per step.
        """
        h, node_mask = self._encode(batch)
        source, sink = self._pool_scores(h, node_mask)
        src_idx = source.topk(self.k, dim=1).indices
        snk_idx = sink.topk(self.k, dim=1).indices
        path_logits, null_logit = self._path_logits(
            h, node_mask, src_idx, snk_idx, batch["dist"], batch["lengths"]
        )
        probs = torch.softmax(torch.cat([path_logits, null_logit], dim=-1), dim=-1).cpu().numpy()
        src_np, snk_np = src_idx.cpu().numpy(), snk_idx.cpu().numpy()
        reactant_mols, reactant_be = batch["reactant_mols"], batch["reactant_be"]
        sizes = batch["lengths"].tolist()
        k = self.k
        matrices, cand_scores = [], []
        for bi in range(len(batch["reactants"])):
            size = sizes[bi]
            be = reactant_be[bi]
            bonded = (be - np.diag(np.diagonal(be))) > 0
            p = probs[bi]
            mats, scores, expanded = [], [], 0
            for flat in np.argsort(-p):
                if expanded >= num_samples:
                    break
                if flat == k * k:
                    # Null path: stop / terminating step -> product is the reactant.
                    mats.append(be.copy())
                    scores.append(float(p[flat]))
                    expanded += 1
                    continue
                sa, sb = int(src_np[bi, flat // k]), int(snk_np[bi, flat % k])
                paths = (
                    _enumerate_alt_paths(bonded, sa, sb, self.max_path_bonds)
                    if sa < size and sb < size and sa != sb
                    else []
                )
                for path in paths:
                    mats.append(apply_changes(be, path_to_changes(path)))
                    scores.append(float(p[flat]))
                expanded += int(len(paths) > 0)
            matrices.append(mats)
            cand_scores.append(scores)
        candidates = reconstruct(reactant_mols, matrices, cand_scores, product_smiles_from_be)
        return [make_step_result(c, len(c), aggregate="max") for c in candidates]
