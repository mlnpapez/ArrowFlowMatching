"""ELECTRO: generative model of electron paths (Bradshaw et al., ICLR 2019).

ELECTRO models a linear-electron-flow (LEF) reaction as an ordered electron path
- a sequence of atoms along which bonds are alternately broken and formed.  This
is a **faithful** reimplementation of the paper's conditional structure
(github.com/john-bradshaw/electro, module ``rxn_steps``):

* a Gated Graph Neural Network ``h_A(M_t)`` re-encodes the **intermediate** graph
  ``M_t`` at every path step (the graph changes as bonds break/form);
* the start atom ``a_0`` is scored by ``f^start(h_A(M_0), g^reagent(M_e))``
  (Eq 1), where ``g^reagent`` is an attention-pooled embedding of the reagent
  (spectator) molecules of the step;
* subsequent atoms are scored by **separate** ``f^remove``/``f^add`` heads chosen
  by step parity (Eqs 2-3), each conditioned on the previous atom ``a_{t-1}`` and
  restricted by the ``beta^remove``/``beta^add`` validity masks;
* a per-graph continuation head ``g^cont(M_t) = sigma(...)`` (Eq 4) decides at
  every intermediate graph whether the path continues or stops.

A per-atom lone-pair head localizes the freed/consumed electron pair so the atom
path decodes losslessly to a product BE matrix.

https://arxiv.org/pdf/1805.10970
https://github.com/john-bradshaw/electro

"""

from __future__ import annotations

import math

import torch
from torch import nn

from chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    Changes,
    apply_changes,
    path_bond_changes,
    product_smiles_from_be,
)
from models.base import BaseMechModel, StepResult, make_step_result
from models.recon import reconstruct

STOP = -1  #: Sentinel appended to every target path to mark termination.
_LONE_RANGE = 2  #: Lone-pair-electron changes are clipped to [-2, +2] -> 5 classes.
_LONE_CLASSES = 2 * _LONE_RANGE + 1
_NEG = -1e9  #: Masked-logit fill value.


class GGNN(nn.Module):
    """Gated graph neural network over a dense bond-order adjacency.

    Parameters
    ----------
    dim : int
        Node embedding dimension.
    layers : int
        Number of propagation steps.
    """

    def __init__(self, dim: int, layers: int):
        super().__init__()
        self.atom_emb = nn.Embedding(len(ELEM_LIST), dim, padding_idx=0)
        self.scalar = nn.Linear(NUM_ATOM_SCALARS, dim)
        self.message = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(dim, dim)
        self.layers = layers

    def forward(self, atom_index, atom_scalars, bond_order, node_mask):
        """Return node embeddings for a (possibly flattened) batch of graphs.

        Parameters
        ----------
        atom_index : torch.Tensor
            ``(M, N)`` element ids.
        atom_scalars : torch.Tensor
            ``(M, N, 6)`` per-atom scalar features.
        bond_order : torch.Tensor
            ``(M, N, N)`` bond-order-weighted adjacency of the graph ``M_t``.
        node_mask : torch.Tensor
            ``(M, N)`` boolean real-atom mask.

        Returns
        -------
        torch.Tensor
            ``(M, N, dim)`` node embeddings.
        """
        # Bond-order-weighted adjacency: a double bond passes twice the message of
        # a single bond, so the encoder sees the very orders the path edits.  The
        # diagonal is already zero (lone pairs live on the BE diagonal, stripped
        # from ``bond_order``).
        h = self.atom_emb(atom_index) + self.scalar(atom_scalars)
        b, n, d = h.shape
        for _ in range(self.layers):
            aggregated = torch.matmul(bond_order, self.message(h))
            h = self.gru(aggregated.reshape(b * n, d), h.reshape(b * n, d)).view(b, n, d)
            h = h * node_mask.unsqueeze(-1)
        return h


class GraphAggregator(nn.Module):
    """Attention-gated sum pooling of node embeddings to a graph vector.

    Mirrors the reference ``GraphAggregator`` (a gated sum followed by an output
    MLP).  Used both for the reagent context ``g^reagent`` (Eq 1) and the
    continuation head ``g^cont`` (Eq 4).

    Parameters
    ----------
    dim : int
        Node embedding dimension.
    out_dim : int
        Output (graph-vector) dimension.
    """

    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.up = nn.Linear(dim, 2 * dim)
        self.gate = nn.Linear(dim, 1)
        self.func = nn.Linear(2 * dim, out_dim)

    def forward(self, h: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """Pool ``(M, N, dim)`` node embeddings to ``(M, out_dim)`` graph vectors.

        Uses a size-normalized (mean) gated sum so the pooled magnitude does not
        grow with the atom count -- an unnormalized sum over ~100 atoms produced
        large graph vectors that destabilized the continuation and reagent heads.
        """
        gate = torch.sigmoid(self.gate(h))
        weighted = gate * self.up(h) * node_mask.unsqueeze(-1)
        pooled = weighted.sum(dim=1) / node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.func(pooled)


class Electro(BaseMechModel):
    """Faithful pointer-network electron-path model for single-step prediction.

    Parameters
    ----------
    dim : int
        Hidden dimension.
    ggnn_layers : int
        Number of GGNN propagation steps.
    max_path : int
        Maximum number of atoms in a decoded path.
    length_penalty : float
        Beam re-ranking exponent (decode-only).
    score_aggregate : str
        Candidate aggregation, ``"max"`` or ``"sum"``.
    lone_weight : float
        Weight on the per-atom lone-pair localization loss.
    cont_weight : float
        Weight on the continuation (stop/continue) loss ``g^cont`` (Eq 4).
    """

    def __init__(self, dim: int = 256, ggnn_layers: int = 4, max_path: int = 10,
                 length_penalty: float = 0.0, score_aggregate: str = "max",
                 lone_weight: float = 0.3, cont_weight: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.max_path = max_path
        self.length_penalty = length_penalty
        self.score_aggregate = score_aggregate
        self.lone_weight = lone_weight
        self.cont_weight = cont_weight
        self.encoder = GGNN(dim, ggnn_layers)
        # Reagent context g^reagent(M_e): a graph-level embedding of the spectator
        # molecules, concatenated into the start head (Eq 1).
        self.reagent_agg = GraphAggregator(dim, dim)
        # Continuation head g^cont(M_t): one continue/stop logit per graph (Eq 4).
        self.cont_head = GraphAggregator(dim, 1)
        # Three action heads (Eqs 1-3).  Each scores every node against the decoder
        # context: start uses [h_node || reagent_context]; remove/add use
        # [h_node || h_{a_{t-1}}].
        self.start_head = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.remove_head = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.add_head = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        # Per-atom lone-pair-change head: makes the chain decode lossless by
        # predicting where the freed/consumed electron pair localizes.
        self.lone_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, _LONE_CLASSES))

    @property
    def model_name(self) -> str:
        return "electro"

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def _node_mask(self, lengths: torch.Tensor, n: int) -> torch.Tensor:
        """Boolean ``(B, N)`` real-atom mask from per-graph atom counts."""
        return torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]

    def _encode_graphs(self, batch: dict, bond_orders: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """Encode a stack of intermediate graphs sharing atom features.

        Parameters
        ----------
        batch : dict
            Collated batch (supplies the static atom features).
        bond_orders : torch.Tensor
            ``(B, S, N, N)`` bond-order adjacencies of the ``S`` intermediate
            graphs ``M_0..M_{S-1}`` per step.
        node_mask : torch.Tensor
            ``(B, N)`` real-atom mask.

        Returns
        -------
        torch.Tensor
            ``(B, S, N, dim)`` node embeddings of every intermediate graph.
        """
        b, s, n, _ = bond_orders.shape
        atom_index = batch["atom_index"].unsqueeze(1).expand(b, s, n).reshape(b * s, n)
        atom_scalars = batch["atom_scalars"].unsqueeze(1).expand(b, s, n, NUM_ATOM_SCALARS).reshape(b * s, n, -1)
        mask = node_mask.unsqueeze(1).expand(b, s, n).reshape(b * s, n)
        h = self.encoder(atom_index, atom_scalars, bond_orders.reshape(b * s, n, n), mask)
        return h.view(b, s, n, -1)

    def _intermediate_bond_orders(self, batch: dict, node_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the intermediate-graph bond orders ``M_0..M_E`` for the GT path.

        Applies the ground-truth path's bond changes one edge at a time (signs read
        from the reactant BE, then alternating) to produce ``E + 1`` cumulative
        adjacencies, where ``E`` is the padded number of path edges.

        Parameters
        ----------
        batch : dict
            Collated batch with ``bond_order`` ``(B, N, N)`` and ``path`` ``(B, T)``.
        node_mask : torch.Tensor
            ``(B, N)`` real-atom mask.

        Returns
        -------
        tuple
            ``(bond_orders, edge_sign)`` with ``bond_orders`` ``(B, E+1, N, N)`` and
            ``edge_sign`` ``(B, E)`` the bond-order delta (+/-1) of each path edge.
        """
        bo = batch["bond_order"]
        path = batch["path"]
        b, n, _ = bo.shape
        t = path.size(1)
        num_edges = t - 2  # atoms = t - 1 (path holds a trailing STOP); edges = atoms - 1
        batch_idx = torch.arange(b, device=bo.device)
        # First edge sign in bond-order units: -1 if the bond exists in the reactant
        # (removal), else +1 (formation); subsequent edges strictly alternate.
        i0 = path[:, 0].clamp(min=0)
        j0 = path[:, 1].clamp(min=0) if t > 1 else i0
        first_sign = torch.where(bo[batch_idx, i0, j0] > 0, -1.0, 1.0)
        orders = [bo]
        signs = []
        current = bo
        for k in range(max(num_edges, 0)):
            a = path[:, k].clamp(min=0)
            c = path[:, k + 1]
            valid = (path[:, k] >= 0) & (c >= 0)
            cc = c.clamp(min=0)
            sign = first_sign * ((-1.0) ** k) * valid.float()
            current = current.clone()
            current[batch_idx, a, cc] = current[batch_idx, a, cc] + sign
            current[batch_idx, cc, a] = current[batch_idx, cc, a] + sign
            orders.append(current)
            signs.append(sign)
        bond_orders = torch.stack(orders, dim=1) if len(orders) > 1 else bo.unsqueeze(1)
        edge_sign = torch.stack(signs, dim=1) if signs else torch.zeros(b, 0, device=bo.device)
        return bond_orders, edge_sign

    # ------------------------------------------------------------------
    # Action scoring
    # ------------------------------------------------------------------

    def _action_logits(self, head: nn.Module, h: torch.Tensor, context: torch.Tensor,
                       node_mask: torch.Tensor, extra_mask: torch.Tensor | None) -> torch.Tensor:
        """Score every node with ``head`` on ``[h_node || context]`` under a mask.

        Parameters
        ----------
        head : nn.Module
            One of the start/remove/add MLPs.
        h : torch.Tensor
            ``(B, N, dim)`` node embeddings of the current graph.
        context : torch.Tensor
            ``(B, dim)`` broadcast context (reagent vector or previous-atom embedding).
        node_mask : torch.Tensor
            ``(B, N)`` real-atom mask.
        extra_mask : torch.Tensor or None
            ``(B, N)`` boolean beta-mask of allowed atoms (``None`` = all real atoms).

        Returns
        -------
        torch.Tensor
            ``(B, N)`` log-probabilities over atoms.
        """
        b, n, _ = h.shape
        feats = torch.cat([h, context.unsqueeze(1).expand(b, n, context.size(-1))], dim=-1)
        logits = head(feats).squeeze(-1)
        allowed = node_mask if extra_mask is None else (node_mask & extra_mask)
        logits = logits.masked_fill(~allowed, _NEG)
        return torch.log_softmax(logits, dim=-1)

    def _remove_mask(self, bond_order: torch.Tensor, prev: torch.Tensor, node_mask: torch.Tensor,
                    first_step: bool) -> torch.Tensor:
        """beta^remove: atoms bonded to ``prev`` (plus self on the first remove)."""
        b = bond_order.size(0)
        batch_idx = torch.arange(b, device=bond_order.device)
        mask = bond_order[batch_idx, prev] > 0
        if first_step:
            mask[batch_idx, prev] = True
        return mask & node_mask

    def _add_mask(self, prev: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """beta^add: any real atom except ``prev``."""
        b, n = node_mask.shape
        mask = node_mask.clone()
        mask[torch.arange(b, device=node_mask.device), prev] = False
        return mask

    def _prev_embedding(self, h: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """Gather the previous atom's embedding ``h[a_{t-1}]`` -> ``(B, dim)``."""
        b, n, d = h.shape
        return h[torch.arange(b, device=h.device), prev]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Negative path log-likelihood (Eqs 1-4) plus the lone-pair loss.

        Re-encodes every intermediate graph ``M_g`` and sums, over the ground-truth
        path: the start/remove/add action cross-entropies (with beta-masks and the
        reagent context) and the per-graph continue/stop cross-entropy.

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
        path, path_len = batch["path"], batch["path_len"]
        b = path.size(0)
        num_atoms = (path_len - 1).clamp(min=0)  # path holds a trailing STOP
        batch_idx = torch.arange(b, device=path.device)

        bond_orders, _ = self._intermediate_bond_orders(batch, node_mask)  # (B, E+1, N, N)
        h_all = self._encode_graphs(batch, bond_orders, node_mask)          # (B, E+1, N, d)
        s = h_all.size(1)

        # --- Continuation head g^cont over every intermediate graph (Eq 4).
        # Continue at graphs 0..num_edges-1, stop at graph num_edges (the product).
        cont_logits = self.cont_head(
            h_all.reshape(b * s, n, -1),
            node_mask.unsqueeze(1).expand(b, s, n).reshape(b * s, n),
        ).view(b, s)
        num_edges = (num_atoms - 1).clamp(min=0)
        g_idx = torch.arange(s, device=path.device)
        cont_target = (g_idx.unsqueeze(0) < num_edges.unsqueeze(1)).float()   # 1 = continue
        cont_active = g_idx.unsqueeze(0) <= num_edges.unsqueeze(1)
        cont_loss = nn.functional.binary_cross_entropy_with_logits(
            cont_logits[cont_active], cont_target[cont_active]
        )

        # --- Action heads (start / remove / add).
        reagent_ctx = self.reagent_agg(h_all[:, 0], batch["reagent_mask"].bool())  # (B, d)
        # Per-example step parity: whether the path's first edge is a bond removal
        # (it exists in the reactant) or a formation.  A remove step happens when
        # ``i`` is odd XNOR the first edge is a removal, so remove/add cannot be
        # scheduled by a batch-wide parity -- both heads are scored and selected
        # per example.  Getting this wrong would mask the ground-truth atom.
        a0 = path[:, 0].clamp(min=0)
        a1 = (path[:, 1] if path.size(1) > 1 else path[:, 0]).clamp(min=0)
        first_is_remove = batch["bond_order"][batch_idx, a0, a1] > 0           # (B,)
        max_atoms = int(num_atoms.max().item())
        action_nll = path.new_zeros((), dtype=torch.float)
        action_count = path.new_zeros((), dtype=torch.float)
        for i in range(max_atoms):
            active = num_atoms > i
            g = max(i - 1, 0)
            h_g = h_all[:, g]                                              # (B, N, d)
            if i == 0:
                logp = self._action_logits(self.start_head, h_g, reagent_ctx, node_mask, None)
            else:
                prev = path[:, i - 1].clamp(min=0)
                context = self._prev_embedding(h_g, prev)
                is_remove = ((i % 2 == 1) == first_is_remove)                  # (B,)
                rem_mask = self._remove_mask(bond_orders[:, g], prev, node_mask, first_step=False)
                add_mask = self._add_mask(prev, node_mask)
                # Teacher-force the ground-truth atom into the allowed set so the beta
                # mask never zeroes the target (which would drive its log-prob to the
                # mask fill and explode the loss); every other atom is still masked.
                tgt_oh = torch.zeros_like(node_mask)
                tgt_oh[batch_idx, path[:, i].clamp(min=0)] = active
                rem_logp = self._action_logits(self.remove_head, h_g, context, node_mask, rem_mask | tgt_oh)
                add_logp = self._action_logits(self.add_head, h_g, context, node_mask, add_mask | tgt_oh)
                logp = torch.where(is_remove.unsqueeze(1), rem_logp, add_logp)
            target = path[:, i].clamp(min=0)
            nll = -logp[batch_idx, target] * active.float()
            action_nll = action_nll + nll.sum()
            action_count = action_count + active.float().sum()
        action_loss = action_nll / action_count.clamp_min(1.0)

        # --- Per-atom lone-pair localization (lossless-decode head).
        lone_flat = node_mask.reshape(-1)
        lone_logits = self.lone_head(h_all[:, 0]).reshape(-1, _LONE_CLASSES)
        lone_loss = nn.functional.cross_entropy(
            lone_logits[lone_flat], batch["lone_delta"].reshape(-1)[lone_flat]
        )
        return action_loss + self.cont_weight * cont_loss + self.lone_weight * lone_loss

    # ------------------------------------------------------------------
    # Prediction (beam search with per-step re-encoding)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Beam-search electron paths, re-encoding ``M_t`` at every step.

        Each beam carries its own partial path; at every step the intermediate
        graph implied by that path is rebuilt, re-encoded, and scored by the
        continuation head plus the parity-selected action head (with beta-mask).
        A beam either stops (paying ``log(1 - p^cont)``) or extends to an allowed
        atom (paying ``log p^cont + log p(atom)``).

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
        reactant_be = batch["reactant_be"]
        reactant_mols = batch["reactant_mols"]
        b = len(reactant_mols)
        beam = num_samples

        # Reagent context is computed once on the reactant graph M_0.
        h0 = self._encode_graphs(batch, batch["bond_order"].unsqueeze(1), node_mask)[:, 0]
        reagent_ctx = self.reagent_agg(h0, batch["reagent_mask"].bool())          # (B, d)
        lone_pred = (self.lone_head(h0).argmax(-1) - _LONE_RANGE).cpu().numpy()   # (B, N)

        # Per-molecule beam search on CPU-side bookkeeping; graph scoring on GPU.
        results = []
        for bi in range(b):
            results.append(self._beam_one(batch, bi, node_mask, reagent_ctx, reactant_be, reactant_mols, lone_pred, beam))
        return results

    def _beam_one(self, batch, bi, node_mask, reagent_ctx, reactant_be, reactant_mols, lone_pred, beam):
        """Beam search for a single step ``bi``; returns its ranked StepResult."""
        device = node_mask.device
        rbe = reactant_be[bi]
        n_real = rbe.shape[0]
        n = node_mask.size(1)
        # Pad the reactant bond-order block to the batch atom count N so the encoder
        # (whose atom features are padded to N) receives a matching (N, N) adjacency.
        blk = torch.as_tensor(rbe, dtype=torch.float, device=device).clone()
        blk.fill_diagonal_(0.0)
        bo0 = torch.zeros(n, n, device=device)
        bo0[:n_real, :n_real] = blk
        # Each beam: (partial_path, logprob, finished).
        beams = [([], 0.0, False)]
        finished_paths: list[tuple[list[int], float]] = []
        for step in range(self.max_path):
            live = [(p, lp) for p, lp, fin in beams if not fin]
            if not live:
                break
            # Build and encode the intermediate graph of every live beam.
            bos = torch.stack([self._partial_bond_order(bo0, p, n) for p, _ in live])   # (L, N, N)
            atom_index = batch["atom_index"][bi : bi + 1].expand(len(live), n)
            atom_scalars = batch["atom_scalars"][bi : bi + 1].expand(len(live), n, NUM_ATOM_SCALARS)
            mask = node_mask[bi : bi + 1].expand(len(live), n)
            h = self.encoder(atom_index, atom_scalars, bos, mask)                       # (L, N, d)
            cont_logit = self.cont_head(h, mask).squeeze(-1)                            # (L,)
            log_cont = nn.functional.logsigmoid(cont_logit)
            log_stop = nn.functional.logsigmoid(-cont_logit)
            candidates: list[tuple[float, list[int], bool]] = []
            for li, (p, lp) in enumerate(live):
                pos = len(p)
                if self._can_stop(pos):
                    candidates.append((lp + float(log_stop[li]), p, True))
                # Step parity: t=1 is a removal by convention; from t>=2 it is fixed
                # by whether the beam's first edge exists in the reactant.
                first_is_remove = True if pos < 2 else bool(bo0[p[0], p[1]] > 0)
                is_remove = (pos % 2 == 1) == first_is_remove
                logp = self._score_step(h[li : li + 1], p, bos[li : li + 1], mask[li : li + 1],
                                        reagent_ctx[bi : bi + 1], pos, is_remove)
                topv, topi = logp.squeeze(0).topk(min(beam, n))
                for v, a in zip(topv.tolist(), topi.tolist()):
                    if a < n_real:
                        candidates.append((lp + float(log_cont[li]) + v, p + [a], False))
            candidates.sort(key=lambda c: c[0], reverse=True)
            beams = [(p, s, fin) for s, p, fin in candidates[:beam]]
            for p, s, fin in beams:
                if fin:
                    finished_paths.append((p, s))
            beams = [(p, s, fin) for p, s, fin in beams if not fin]
            finished_paths = sorted(finished_paths, key=lambda c: c[1], reverse=True)[:beam]
        finished_paths.extend([(p, s) for p, s, _ in beams])
        return self._decode_paths(finished_paths, rbe, reactant_mols[bi], lone_pred[bi], beam)

    def _partial_bond_order(self, bo0: torch.Tensor, path: list[int], n: int) -> torch.Tensor:
        """Bond-order adjacency after applying ``path``'s alternating edges to ``M_0``."""
        bo = bo0.clone()
        if len(path) < 2:
            return bo
        i0, j0 = path[0], path[1]
        sign = -1.0 if bo0[i0, j0] > 0 else 1.0
        for a, c in zip(path[:-1], path[1:]):
            bo[a, c] = bo[a, c] + sign
            bo[c, a] = bo[c, a] + sign
            sign = -sign
        return bo

    def _score_step(self, h, path, bo, mask, reagent_ctx, pos, is_remove):
        """Log-prob over atoms for the action at position ``pos`` of one beam."""
        node_mask = mask
        if pos == 0:
            return self._action_logits(self.start_head, h, reagent_ctx, node_mask, None)
        prev = torch.tensor([path[-1]], device=h.device)
        context = self._prev_embedding(h, prev)
        if is_remove:
            beta = self._remove_mask(bo, prev, node_mask, first_step=False)
            return self._action_logits(self.remove_head, h, context, node_mask, beta)
        beta = self._add_mask(prev, node_mask)
        return self._action_logits(self.add_head, h, context, node_mask, beta)

    @staticmethod
    def _can_stop(pos: int) -> bool:
        """Stop rules: never after a single atom (pos<2); free otherwise."""
        return pos == 0 or pos >= 2

    def _decode_paths(self, paths, rbe, reactant_mol, lone_pred, beam):
        """Turn ranked ``(path, score)`` beams into a ranked StepResult."""
        matrices, norm = [], []
        for path, score in paths[:beam]:
            if len(path) >= 2:
                lone = [(a, int(lone_pred[a])) for a in path if lone_pred[a] != 0]
                changes = Changes(bonds=path_bond_changes(path, rbe), lone=lone)
            else:
                changes = Changes()
            matrices.append(apply_changes(rbe, changes))
            norm.append(score / (len(path) + 1) ** self.length_penalty)
        if not matrices:
            matrices.append(rbe.copy())
            norm.append(0.0)
        top = max(norm)
        cand_scores = [math.exp(s - top) for s in norm]
        candidates = reconstruct([reactant_mol], [matrices], [cand_scores], product_smiles_from_be)
        return make_step_result(candidates[0], beam, aggregate=self.score_aggregate)
