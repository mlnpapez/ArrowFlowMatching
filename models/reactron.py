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
    apply_arrow,
    apply_changes,
    product_mapped_smiles_from_be,
)
from models.base import BaseMechModel, Score
from models.recon import MappedCandidates, reconstruct, select_hypotheses

_DELTA_RANGE = 2  #: Bond-order changes span [-2, +2] -> 5 classes.
_NUM_CLASSES = 2 * _DELTA_RANGE + 1
_MAX_DIST_BUCKET = 11  #: 0..8 plus far-same-molecule (9) and different-molecule (10).
_DECODE_CAP = 256  #: Max cell-flip subsets explored per step while seeking conserving decodes.
_NEG = -1e9  #: Masked-logit fill value.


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


class Reactron(MappedCandidates, BaseMechModel):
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
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Decode discrete BE-matrix changes from the head distributions.

        Under ``decode="beam"`` the ``num_samples`` most probable redistributions
        are enumerated exactly (:meth:`_topk_changes`), which is beam search taken
        to its limit -- an unbounded-width search over the factorised posterior.
        Under ``decode="sample"`` each candidate is an independent draw from the
        same per-cell categoricals.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Candidates to enumerate or draw per step.

        Returns
        -------
        list of list of (str, Score)
            Per step, the ``(mapped_smiles_or_empty, score)`` candidates.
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
        decode = self._sample_changes if self.hparams.decode == "sample" else self._topk_changes
        matrices = []
        cand_scores: list[list[Score]] = []
        for bi in range(b):
            size = sizes[bi]
            bond_logits = self._bond_logits(h[bi : bi + 1, :size], dist[bi : bi + 1, :size, :size])
            bond_prob = torch.softmax(bond_logits[0], dim=-1).cpu().numpy()
            lone_prob = torch.softmax(lone_logits[bi, :size], dim=-1).cpu().numpy()
            decoded = decode(bond_prob, lone_prob, size, num_samples)
            matrices.append([apply_changes(reactant_be[bi], changes) for changes, _ in decoded])
            # The joint log-probability sums one factor per decoded cell -- the
            # upper-triangular bond pairs plus the lone-pair vector -- and every
            # candidate of a step sums the same cells, so the length a
            # length-penalised ranking reads is constant within a step.
            cand_scores.append(
                [Score(score, size * (size + 1) // 2) for _, score in decoded]
            )
        return reconstruct(reactant_mols, matrices, cand_scores, product_mapped_smiles_from_be)

    @staticmethod
    def _changes_from_classes(cls: np.ndarray, ii: np.ndarray, jj: np.ndarray, n_bond: int) -> Changes:
        """Turn a per-cell class assignment into the electron redistribution it encodes."""
        delta = cls - _DELTA_RANGE
        bond_delta, lone_delta = delta[:n_bond], delta[n_bond:]
        nz = bond_delta != 0
        return Changes(
            bonds=list(zip(ii[nz].tolist(), jj[nz].tolist(), bond_delta[nz].tolist())),
            lone=[(int(a), int(d)) for a, d in enumerate(lone_delta) if d != 0],
        )

    @staticmethod
    def _sample_changes(
        bond_prob: np.ndarray, lone_prob: np.ndarray, size: int, k: int
    ) -> list[tuple[Changes, float]]:
        """Draw ``k`` independent redistributions from the per-cell categoricals.

        Every cell of the upper-triangular bond block and of the lone-pair vector is
        sampled from its own categorical, so a draw is an unbiased sample from the
        model's factorised posterior rather than its mode.  Each draw carries weight
        1.0: duplicates are merged by summing, which ranks candidates by how often
        the model drew them.

        Unlike :meth:`_topk_changes` this applies no electron-conservation filter.
        Sampling reports what the distribution actually contains, and screening the
        draws would measure the filter instead of the model -- the conservation
        metrics exist precisely to expose that difference.

        Parameters
        ----------
        bond_prob : np.ndarray
            ``(N, N, num_classes)`` bond-change probabilities.
        lone_prob : np.ndarray
            ``(N, num_classes)`` lone-pair-change probabilities.
        size : int
            Number of atoms in this molecule.
        k : int
            Number of draws.

        Returns
        -------
        list of (Changes, float)
            ``k`` sampled redistributions with their joint log-probabilities.
        """
        ii, jj = np.triu_indices(size, k=1)
        n_bond = ii.size
        prob = np.concatenate([bond_prob[:size, :size][ii, jj], lone_prob[:size]], axis=0)
        # One uniform per cell per draw, turned into a class by inverse-CDF lookup:
        # the whole (k, cells) sample is drawn in a single vectorised pass.
        cumulative = prob.cumsum(axis=-1)
        cumulative[:, -1] = 1.0
        draws = np.random.random((k, prob.shape[0], 1))
        classes = (draws > cumulative[None]).sum(axis=-1)
        # The cells are independent, so a draw's joint log-probability is the sum
        # of the chosen cells' log-probabilities -- the same quantity
        # :meth:`_topk_changes` enumerates by, so the two decoders' scores are
        # directly comparable.
        logp = np.log(np.take_along_axis(prob[None], classes[..., None], axis=-1) + 1e-12)
        return [
            (Reactron._changes_from_classes(row, ii, jj, n_bond), float(total))
            for row, total in zip(classes, logp.sum((1, 2)))
        ]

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
            out.append((Reactron._changes_from_classes(cls, ii, jj, n_bond), score))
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


class ReactronFaithful(MappedCandidates, BaseMechModel):
    """Faithful Reactron (Chen et al., 2025): single-arrow ``k**2 + 1`` prediction.

    A reimplementation of Reactron following the paper's actual mechanism --
    *sequentially predicting the electron movements of the arrow-pushing diagram* --
    rather than a dense BE-matrix delta.  Each elementary step is decomposed into an
    ordered sequence of typed electron-pair **arrows** flowing from an electron-rich
    source (a lone pair or a bond) to an electron-poor sink (an atom or a bond) --
    :func:`chem.electron_arrows`; the model predicts one arrow at a time and rolls
    them out, re-encoding the intermediate graph after each, until it predicts the
    *null* (stop) class.  The per-step pipeline mirrors the paper:

    1. GRU-MPNN atom encoder (Eq. 1), bond-order-weighted messages, re-run on the
       intermediate graph before every arrow.  Hydrogens are explicit atoms here,
       so the paper's hydrogen-vertex split (Eq. 2) is already provided.
    2. **Bond vertices** (Eq. 3): every current bond becomes a vertex with feature
       ``relu(W_b [h_u || h_v])``, so arrow sources and sinks range over atoms
       *and* bonds -- what disambiguates heterolysis, formation and bond migration.
    3. **Reactive pooling** (Eqs. 4-5): two MLPs score every vertex's source and
       sink reactivity; the top-``pool_k`` source and sink vertices are kept,
       giving ``k**2`` candidate arrows -- the paper's ``O((V+E)**2) -> O(k**2)``
       efficiency win.
    4. **Path candidates** (Eqs. 6-7): each candidate is ``[x_source || x_sink ||
       dist_emb]`` with the graph-distance buckets, projected to ``dim``.
    5. **Reactive attention** (Eq. 8): :class:`ReactiveAttention` layers exchange
       information across the ``k**2`` candidates.
    6. **Path classifier** (Eqs. 9-10): a per-candidate score plus a learned null
       logit, softmaxed over ``k**2 + 1`` classes (null = stop); chemically
       impossible source/sink type combinations are masked out.

    The loss is Eq. 11: ``CE(path) + lambda (CE(source) + CE(sink))`` with path
    label smoothing and ``lambda = 1`` on the first epoch, ``aux_weight`` after.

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
        Source/sink vertices kept by pooling (paper: 8).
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
        max_arrows: int = 12,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.k = pool_k
        self.aux_weight = aux_weight
        self.label_smoothing = label_smoothing
        self.max_arrows = max_arrows
        self.encoder = MPNN(dim, mp_iters)
        self.bond_feat = nn.Linear(2 * dim, dim)                                             # Eq 3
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
        """Bond-order adjacencies ``M_0..M_A`` after each ground-truth typed arrow.

        An atom->atom arrow forms/increments the bond between the two atoms, a
        bond->atom arrow breaks one order of the source bond, and a bond->bond
        arrow moves one order from the source to the sink bond (lone pairs live on
        the BE diagonal, which the encoder does not see).

        Parameters
        ----------
        batch : dict
            Collated batch with ``bond_order`` ``(B, N, N)``, ``arrows`` ``(B, A, 4)``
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
            si, sj, ti, tj = arrows[:, p].unbind(-1)
            valid = (si >= 0) & (p < count)
            atom_src = si == sj
            breaks = ((~atom_src) & valid).float()
            forms = ((atom_src | (ti != tj)) & valid).float()
            form_i = torch.where(atom_src, si, ti).clamp(min=0)
            form_j = torch.where(atom_src, ti, tj).clamp(min=0)
            br_i, br_j = si.clamp(min=0), sj.clamp(min=0)
            current = current.clone()
            current[batch_idx, br_i, br_j] = current[batch_idx, br_i, br_j] - breaks
            current[batch_idx, br_j, br_i] = current[batch_idx, br_j, br_i] - breaks
            current[batch_idx, form_i, form_j] = current[batch_idx, form_i, form_j] + forms
            current[batch_idx, form_j, form_i] = current[batch_idx, form_j, form_i] + forms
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
    # Vertices, pooling + candidate scoring
    # ------------------------------------------------------------------

    def _vertices(
        self, h: torch.Tensor, bond_order: torch.Tensor, node_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the vertex set of the current graph(s): atoms then bonds (Eq 3).

        Parameters
        ----------
        h : torch.Tensor
            ``(M, N, dim)`` atom embeddings.
        bond_order : torch.Tensor
            ``(M, N, N)`` current bond orders.
        node_mask : torch.Tensor
            ``(M, N)`` real-atom mask.

        Returns
        -------
        tuple
            ``(vfeat, vidx, vmask)``: ``(M, V, dim)`` vertex features, ``(M, V, 2)``
            vertex atom pairs (an atom vertex is ``(a, a)``, a bond vertex ``(u, v)``
            with ``u < v``) and the ``(M, V)`` real-vertex mask, with ``V = N + B``.
        """
        m, n, d = h.shape
        tri = torch.triu(bond_order > 0, diagonal=1)
        counts = tri.sum(dim=(1, 2))
        b_max = int(counts.max())
        g, i, j = tri.nonzero(as_tuple=True)
        slot = torch.arange(g.numel(), device=h.device) - (counts.cumsum(0) - counts)[g]
        bond_idx = torch.zeros(m, b_max, 2, dtype=torch.long, device=h.device)
        bond_idx[g, slot, 0] = i
        bond_idx[g, slot, 1] = j
        bond_mask = torch.arange(b_max, device=h.device)[None, :] < counts[:, None]
        hi = h.gather(1, bond_idx[:, :, 0:1].expand(m, b_max, d))
        hj = h.gather(1, bond_idx[:, :, 1:2].expand(m, b_max, d))
        hb = torch.relu(self.bond_feat(torch.cat([hi, hj], dim=-1))) * bond_mask.unsqueeze(-1)
        atom_idx = torch.arange(n, device=h.device)[None, :, None].expand(m, n, 2)
        vfeat = torch.cat([h, hb], dim=1)
        vidx = torch.cat([atom_idx, bond_idx], dim=1)
        vmask = torch.cat([node_mask, bond_mask], dim=1)
        return vfeat, vidx, vmask

    @staticmethod
    def _vertex_pos(vidx: torch.Tensor, pair: torch.Tensor, n: int) -> torch.Tensor:
        """Locate ``(M, 2)`` vertex atom-pairs in the vertex list -> ``(M,)`` indices."""
        is_atom = pair[:, 0] == pair[:, 1]
        match = (vidx[:, n:] == pair.unsqueeze(1)).all(-1)
        bond_pos = n + match.float().argmax(1)
        return torch.where(is_atom, pair[:, 0], bond_pos)

    def _pool(self, score: torch.Tensor, vmask: torch.Tensor, force: torch.Tensor | None) -> torch.Tensor:
        """Top-``k`` reactive-pooling vertex indices, teacher-forcing ``force`` in."""
        neg = torch.finfo(score.dtype).min
        score = score.masked_fill(~vmask, neg)
        if force is not None:
            score = score.masked_fill(force, -neg)
        return score.topk(min(self.k, score.size(1)), dim=1).indices

    def _path_ce(self, logits: torch.Tensor, valid: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Label-smoothed cross-entropy that ignores masked-invalid classes.

        Plain ``cross_entropy(..., label_smoothing)`` would spread the smoothing
        mass over every class, including the ``_NEG``-filled invalid candidates,
        making the loss ``~eps * 1e9``.  Here the uniform smoothing target is
        restricted to the valid classes, so masked logits never enter the sum.

        Parameters
        ----------
        logits : torch.Tensor
            ``(M, C)`` candidate logits (invalid entries at ``_NEG``).
        valid : torch.Tensor
            ``(M, C)`` boolean validity mask.
        target : torch.Tensor
            ``(M,)`` ground-truth class index (always a valid class).

        Returns
        -------
        torch.Tensor
            ``(M,)`` per-example loss.
        """
        logp = torch.log_softmax(logits, dim=-1)
        eps = self.label_smoothing
        primary = logp[torch.arange(logits.size(0), device=logits.device), target]
        smooth = torch.where(valid, logp, logp.new_zeros(())).sum(-1) / valid.sum(-1)
        return -((1.0 - eps) * primary + eps * smooth)

    @staticmethod
    def _arrow_valid(
        src_pair: torch.Tensor, sink_pair: torch.Tensor, src_real: torch.Tensor, sink_real: torch.Tensor
    ) -> torch.Tensor:
        """Chemical validity of every pooled source/sink combination.

        Valid arrows are atom->atom between distinct atoms (formation),
        bond->endpoint-atom (heterolysis) and bond->bond sharing exactly one atom
        (migration); everything else — including combinations touching a padded
        vertex — is masked.

        Parameters
        ----------
        src_pair, sink_pair : torch.Tensor
            ``(M, k, 2)`` pooled vertex atom pairs.
        src_real, sink_real : torch.Tensor
            ``(M, k)`` real-vertex masks of the pooled slots.

        Returns
        -------
        torch.Tensor
            ``(M, k, k)`` boolean validity.
        """
        src_atom = (src_pair[:, :, 0] == src_pair[:, :, 1]).unsqueeze(2)   # (M,k,1)
        sink_atom = (sink_pair[:, :, 0] == sink_pair[:, :, 1]).unsqueeze(1)  # (M,1,k)
        eq = [
            src_pair[:, :, p].unsqueeze(2) == sink_pair[:, :, q].unsqueeze(1)
            for p in (0, 1)
            for q in (0, 1)
        ]
        formation = src_atom & sink_atom & ~eq[0]
        heterolysis = ~src_atom & sink_atom & (eq[0] | eq[2])
        shared = sum(e.long() for e in eq)
        migration = ~src_atom & ~sink_atom & (shared == 1)
        return (formation | heterolysis | migration) & src_real.unsqueeze(2) & sink_real.unsqueeze(1)

    def _candidate_logits(
        self,
        vfeat: torch.Tensor,
        vidx: torch.Tensor,
        vmask: torch.Tensor,
        src_pool: torch.Tensor,
        sink_pool: torch.Tensor,
        dist: torch.Tensor,
    ) -> torch.Tensor:
        """Score the ``k**2`` candidate arrows plus the null class (Eqs 6-10).

        Parameters
        ----------
        vfeat : torch.Tensor
            ``(M, V, dim)`` vertex features of the current graph(s).
        vidx : torch.Tensor
            ``(M, V, 2)`` vertex atom pairs.
        vmask : torch.Tensor
            ``(M, V)`` real-vertex mask.
        src_pool, sink_pool : torch.Tensor
            ``(M, k)`` pooled source and sink vertex indices.
        dist : torch.Tensor
            ``(M, N, N)`` graph-distance buckets between atoms.

        Returns
        -------
        tuple
            ``(logits, valid)``: ``(M, k**2 + 1)`` logits (last column is the
            null/stop class) with chemically invalid combinations filled to
            ``_NEG``, and the matching ``(M, k**2 + 1)`` boolean validity mask
            (the null class is always valid).
        """
        m, _, d = vfeat.shape
        k = src_pool.size(1)
        fs = vfeat.gather(1, src_pool.unsqueeze(-1).expand(m, k, d))            # (M,k,d)
        ft = vfeat.gather(1, sink_pool.unsqueeze(-1).expand(m, k, d))           # (M,k,d)
        src_pair = vidx.gather(1, src_pool.unsqueeze(-1).expand(m, k, 2))       # (M,k,2)
        sink_pair = vidx.gather(1, sink_pool.unsqueeze(-1).expand(m, k, 2))     # (M,k,2)
        batch = torch.arange(m, device=vfeat.device)[:, None, None]
        d_sp = torch.stack(
            [
                dist[batch, src_pair[:, :, p].unsqueeze(2), sink_pair[:, :, q].unsqueeze(1)]
                for p in (0, 1)
                for q in (0, 1)
            ]
        ).amin(0)                                                               # (M,k,k)
        pair = self.pair_proj(torch.cat([
            fs.unsqueeze(2).expand(m, k, k, d),
            ft.unsqueeze(1).expand(m, k, k, d),
            self.dist_emb(d_sp),
        ], dim=-1))                                                             # (M,k,k,d)  (Eqs 6-7)
        x = pair.reshape(m, k * k, d)
        for layer in self.reactive:                                            # Eq 8
            x = layer(x)
        path_logit = self.path_head(x).squeeze(-1)                             # (M,k*k)  (Eq 9)
        src_real = vmask.gather(1, src_pool)
        sink_real = vmask.gather(1, sink_pool)
        valid = self._arrow_valid(src_pair, sink_pair, src_real, sink_real).reshape(m, k * k)
        valid = torch.cat([valid, valid.new_ones(m, 1)], dim=-1)               # null always valid
        logits = torch.cat([path_logit, self.null_logit.expand(m, 1)], dim=-1)  # (M,k*k+1)  (Eq 10)
        return logits.masked_fill(~valid, _NEG), valid

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Eq 11: path CE over the arrow roll-out plus the pooling CE.

        Re-encodes every intermediate graph, builds its atom+bond vertex set and,
        at each roll-out position, teacher-forces the ground-truth arrow's source
        and sink vertices into the pools, forms the ``k**2`` candidates, and
        cross-entropies the classifier against the true arrow index (or the null
        class at the terminal position).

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
            vfeat, vidx, vmask = self._vertices(h_all[:, p], bond_orders[:, p], node_mask)
            v = vfeat.size(1)
            src_score = self.source_head(vfeat).squeeze(-1)
            sink_score = self.sink_head(vfeat).squeeze(-1)
            arrow_p = arrows[:, p] if p < a_max else arrows.new_full((b, 4), -1)
            src_vpos = self._vertex_pos(vidx, arrow_p[:, 0:2].clamp(min=0), n)
            sink_vpos = self._vertex_pos(vidx, arrow_p[:, 2:4].clamp(min=0), n)
            src_force = torch.zeros(b, v, dtype=torch.bool, device=lengths.device)
            sink_force = torch.zeros(b, v, dtype=torch.bool, device=lengths.device)
            src_force[batch_idx, src_vpos] = is_arrow
            sink_force[batch_idx, sink_vpos] = is_arrow
            src_pool = self._pool(src_score, vmask, src_force)
            sink_pool = self._pool(sink_score, vmask, sink_force)
            logits, valid = self._candidate_logits(vfeat, vidx, vmask, src_pool, sink_pool, dist)
            # A batch of graphs all smaller than ``self.k`` pools fewer than k
            # vertices, so the candidate grid (and null index) shrink to the actual
            # pool width; the target must use that same width.
            kk = src_pool.size(1)
            src_rank = (src_pool == src_vpos.unsqueeze(1)).float().argmax(1)
            sink_rank = (sink_pool == sink_vpos.unsqueeze(1)).float().argmax(1)
            target = torch.where(is_arrow, src_rank * kk + sink_rank, logits.new_full((b,), kk * kk).long())
            ce = self._path_ce(logits, valid, target)
            ce_sum = ce_sum + (ce * active.float()).sum()
            ce_cnt = ce_cnt + active.float().sum()
            # Pooling CE (Eqs 4-5): reactive vertices are this arrow's source/sink;
            # at the null position there are none, teaching the pooling to go quiet.
            vert_active = active.unsqueeze(1) & vmask
            pool_sum = pool_sum + nn.functional.binary_cross_entropy_with_logits(
                src_score[vert_active], src_force[vert_active].float(), reduction="sum"
            ) + nn.functional.binary_cross_entropy_with_logits(
                sink_score[vert_active], sink_force[vert_active].float(), reduction="sum"
            )
            pool_cnt = pool_cnt + 2.0 * vert_active.sum()

        lam = 1.0 if self.current_epoch == 0 else self.aux_weight
        return ce_sum / ce_cnt.clamp_min(1.0) + lam * (pool_sum / pool_cnt.clamp_min(1.0))

    # ------------------------------------------------------------------
    # Prediction (sequential arrow roll-out with beam search)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Roll out arrows from the reactant over the ``k**2 + 1`` arrow classes.

        Each hypothesis carries its own running BE matrix; at every roll-out step
        the intermediate graph is re-encoded, the classifier scores ``k**2`` arrows
        plus the null (stop) class, and each hypothesis either stops or applies an
        arrow.  A stopped hypothesis' BE matrix is the predicted product.  Under
        ``decode="beam"`` hypotheses compete for the ``num_samples`` best
        continuations; under ``decode="sample"`` each is an independent ancestral
        draw over arrow sequences.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Beams to search or arrow sequences to sample.

        Returns
        -------
        list of list of (str, Score)
            Per step, the ``(mapped_smiles_or_empty, score)`` candidates.
        """
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = self._node_mask(lengths, n)
        reactant_mols, reactant_be = batch["reactant_mols"], batch["reactant_be"]
        decoded = [
            self._beam_one(batch, bi, node_mask, reactant_be[bi], num_samples)
            for bi in range(len(reactant_mols))
        ]
        return reconstruct(
            reactant_mols,
            [matrices for matrices, _ in decoded],
            [scores for _, scores in decoded],
            product_mapped_smiles_from_be,
        )

    def _beam_one(self, batch, bi, node_mask, rbe, beam):
        """Arrow roll-out for one step ``bi`` -> (candidate matrices, scores)."""
        device = node_mask.device
        n = node_mask.size(1)
        n_real = rbe.shape[0]
        dist_bi = batch["dist"][bi]
        atom_index = batch["atom_index"][bi : bi + 1]
        atom_scalars = batch["atom_scalars"][bi : bi + 1]
        mask1 = node_mask[bi : bi + 1]
        # ((running BE, arrows drawn so far), log-prob).  The arrow count rides
        # along because it is the trajectory's length, which a length-penalised
        # ranking has to divide by; beam search grows one root into the ``beam``
        # best continuations, sampling runs ``beam`` chains that never compete.
        sampling = self.hparams.decode == "sample"
        roots = beam if sampling else 1
        beams = [((rbe.copy(), 0), 0.0) for _ in range(roots)]
        finished: list[tuple] = []
        for _ in range(self.max_arrows):
            if not beams:
                break
            m = len(beams)
            bos = torch.zeros(m, n, n, device=device)
            for li, ((be, _), _) in enumerate(beams):
                blk = be.copy()
                np.fill_diagonal(blk, 0.0)
                bos[li, :n_real, :n_real] = torch.as_tensor(blk, dtype=torch.float, device=device)
            h = self.encoder(atom_index.expand(m, n), atom_scalars.expand(m, n, NUM_ATOM_SCALARS),
                             bos, mask1.expand(m, n))
            vfeat, vidx, vmask = self._vertices(h, bos, mask1.expand(m, n))
            src_pool = self._pool(self.source_head(vfeat).squeeze(-1), vmask, None)
            sink_pool = self._pool(self.sink_head(vfeat).squeeze(-1), vmask, None)
            logits, _ = self._candidate_logits(
                vfeat, vidx, vmask, src_pool, sink_pool, dist_bi.unsqueeze(0).expand(m, n, n)
            )
            logp = torch.log_softmax(logits, dim=-1)
            # Pool width can be < self.k for tiny graphs; the null index and the
            # source/sink unravelling must use the actual width, not self.k.
            k = src_pool.size(1)
            src_pairs = vidx.gather(1, src_pool.unsqueeze(-1).expand(m, k, 2)).cpu().numpy()
            sink_pairs = vidx.gather(1, sink_pool.unsqueeze(-1).expand(m, k, 2)).cpu().numpy()
            per_live: list[list[tuple]] = []
            for li, ((be, arrows), lp) in enumerate(beams):
                # Stopping is itself a decision the score pays for, so a stopped
                # trajectory is one step longer than the arrows it drew.
                options = [(lp + float(logp[li, k * k]), (be, arrows + 1), True)]   # null = stop
                # Beam search needs only its own width in continuations; a sampling
                # chain draws from the whole arrow distribution, so it keeps them all.
                width = k * k if sampling else min(beam, k * k)
                topv, topi = logp[li, : k * k].topk(width)
                for value, flat in zip(topv.tolist(), topi.tolist()):
                    # Chemically invalid combinations carry the _NEG mask fill.
                    if value > 0.5 * _NEG:
                        arrow = (*src_pairs[li, flat // k], *sink_pairs[li, flat % k])
                        if max(arrow) < n_real:
                            options.append(
                                (lp + float(value), (apply_arrow(be, arrow), arrows + 1), False)
                            )
                per_live.append(options)
            survivors = select_hypotheses(per_live, beams, beam, sampling)
            beams = []
            for payload, score, stop in survivors:
                (finished if stop else beams).append((payload, score))
            finished = sorted(finished, key=lambda c: c[1], reverse=True)[:beam]
        finished.extend(beams)
        return self._decode(finished, rbe, beam)

    def _decode(self, finished, rbe, beam):
        """Rank finished hypotheses' BE matrices into ``(matrices, Scores)``."""
        pairs = sorted(finished, key=lambda c: c[1], reverse=True)[:beam] or [((rbe.copy(), 1), 0.0)]
        # Shifted to put the best candidate of a step at 0.  The shift is common to
        # the step, so it changes no ordering; it keeps the log-probabilities of
        # steps with very different arrow counts on a comparable scale.
        top = max(score for _, score in pairs)
        return (
            [be for (be, _), _ in pairs],
            [Score(score - top, arrows) for (_, arrows), score in pairs],
        )
