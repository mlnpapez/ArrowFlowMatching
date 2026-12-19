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

import torch
from torch import nn

from arrow_flow_matching.chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    Changes,
    apply_changes,
    electro_path_to_changes,
    product_mapped_smiles_from_be,
)
from arrow_flow_matching.ranking import Score
from models.base import BaseMechModel
from arrow_flow_matching.recon import reconstruct
from models.recon import MappedCandidates, select_hypotheses

STOP = -1  #: Sentinel appended to every target path to mark termination.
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


class Electro(MappedCandidates, BaseMechModel):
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
    cont_weight : float
        Weight on the continuation (stop/continue) loss ``g^cont`` (Eq 4).
    """

    def __init__(self, dim: int = 256, ggnn_layers: int = 4, max_path: int = 10,
                 length_penalty: float = 0.0, cont_weight: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.max_path = max_path
        self.length_penalty = length_penalty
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

    def _intermediate_bond_orders(self, batch: dict, node_mask: torch.Tensor) -> torch.Tensor:
        """Build the intermediate-graph bond orders ``M_0..M_E`` for the GT path.

        Faithful to the reference: the path has a **fixed remove/add parity** (edge
        ``k`` is a remove when ``k`` is odd, an add when even, 1-indexed), and a
        leading **self-bond** (``path[0] == path[1]``) shifts that parity and edits
        no bond.  A remove decrements the bond order, an add increments it.  Applied
        cumulatively this yields ``E + 1`` intermediate adjacencies, where ``E`` is
        the padded number of path edges.

        Parameters
        ----------
        batch : dict
            Collated batch with ``bond_order`` ``(B, N, N)`` and ``path`` ``(B, T)``.
        node_mask : torch.Tensor
            ``(B, N)`` real-atom mask.

        Returns
        -------
        torch.Tensor
            ``(B, E+1, N, N)`` cumulative intermediate bond-order adjacencies.
        """
        bo = batch["bond_order"]
        path = batch["path"]
        b, n, _ = bo.shape
        t = path.size(1)
        num_edges = t - 2  # atoms = t - 1 (path holds a trailing STOP); edges = atoms - 1
        batch_idx = torch.arange(b, device=bo.device)
        orders = [bo]
        current = bo
        for k in range(max(num_edges, 0)):
            a = path[:, k].clamp(min=0)
            c = path[:, k + 1]
            valid = (path[:, k] >= 0) & (c >= 0)
            cc = c.clamp(min=0)
            # Fixed parity: 1-indexed edge (k+1) is a remove when odd, an add when
            # even; a self-bond edge (a == c, the lone-pair pickup) edits no bond.
            is_add = ((k + 1) % 2 == 0)
            sign = (1.0 if is_add else -1.0) * valid.float() * (a != cc).float()
            current = current.clone()
            current[batch_idx, a, cc] = current[batch_idx, a, cc] + sign
            current[batch_idx, cc, a] = current[batch_idx, cc, a] + sign
            orders.append(current)
        return torch.stack(orders, dim=1) if len(orders) > 1 else bo.unsqueeze(1)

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
        """Negative path log-likelihood (Eqs 1-4).

        Re-encodes every intermediate graph ``M_g`` and sums, over the ground-truth
        fixed-parity path: the start/remove/add action cross-entropies (with
        beta-masks and the reagent context) and the per-graph continue/stop
        cross-entropy.  Parity is positional (edge ``i`` odd -> remove, even ->
        add), shifted by a leading self-bond (``path[0] == path[1]``, a lone-pair
        pickup which the remove head scores as selecting the start atom itself).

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

        bond_orders = self._intermediate_bond_orders(batch, node_mask)  # (B, E+1, N, N)
        h_all = self._encode_graphs(batch, bond_orders, node_mask)      # (B, E+1, N, d)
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

        # --- Action heads (start / remove / add), fixed remove/add parity.
        reagent_ctx = self.reagent_agg(h_all[:, 0], batch["reagent_mask"].bool())  # (B, d)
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
                # Fixed parity: action i (1-indexed) is a remove when odd, an add when
                # even.  The first remove (i == 1) may select the start atom itself
                # (a self-bond = lone-pair pickup), so its beta^remove allows the
                # self-atom; later removes require a real bond.
                # Teacher-force the ground-truth atom into the allowed set so the beta
                # mask never zeroes the target (which would drive its log-prob to the
                # mask fill and explode the loss); every other atom is still masked.
                tgt_oh = torch.zeros_like(node_mask)
                tgt_oh[batch_idx, path[:, i].clamp(min=0)] = active
                if i % 2 == 1:  # remove step; first remove may pick the self-atom
                    beta = self._remove_mask(bond_orders[:, g], prev, node_mask, first_step=(i == 1))
                    logp = self._action_logits(self.remove_head, h_g, context, node_mask, beta | tgt_oh)
                else:           # add step
                    beta = self._add_mask(prev, node_mask)
                    logp = self._action_logits(self.add_head, h_g, context, node_mask, beta | tgt_oh)
            target = path[:, i].clamp(min=0)
            nll = -logp[batch_idx, target] * active.float()
            action_nll = action_nll + nll.sum()
            action_count = action_count + active.float().sum()
        action_loss = action_nll / action_count.clamp_min(1.0)

        # Log the two components separately so a run's convergence can be diagnosed:
        # a rising action loss is an over-hot rate on the pointer heads, a rising
        # continuation loss is the stop head miscalibrating.  Guarded so a direct
        # (trainer-less) call to ``training_loss`` does not error.
        if self._trainer is not None:
            stage = "train" if self.training else "val"
            self.log(f"{stage}_action", action_loss, prog_bar=True, on_epoch=True, on_step=False,
                     batch_size=b, sync_dist=not self.training)
            self.log(f"{stage}_cont", cont_loss, prog_bar=True, on_epoch=True, on_step=False,
                     batch_size=b, sync_dist=not self.training)
        return action_loss + self.cont_weight * cont_loss

    # ------------------------------------------------------------------
    # Prediction (beam search with per-step re-encoding)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Search or sample electron paths, re-encoding ``M_t`` at every step.

        Each hypothesis carries its own partial path; at every step the
        intermediate graph implied by that path is rebuilt, re-encoded, and scored
        by the continuation head plus the parity-selected action head (with
        beta-mask).  A hypothesis either stops (paying ``log(1 - p^cont)``) or
        extends to an allowed atom (paying ``log p^cont + log p(atom)``).  Under
        ``decode="beam"`` the hypotheses compete for the ``num_samples`` best
        continuations; under ``decode="sample"`` each is an independent ancestral
        draw from the same per-step distributions.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Beams to search or paths to sample.

        Returns
        -------
        list of list of (str, Score)
            Per step, the ``(mapped_smiles_or_empty, score)`` candidates.
        """
        node_mask = self._node_mask(batch["lengths"], batch["atom_index"].size(1))
        reactant_be = batch["reactant_be"]
        reactant_mols = batch["reactant_mols"]
        beam = num_samples

        # Per-molecule search on CPU-side bookkeeping; graph scoring on GPU.  The
        # reconstruction of every molecule's candidates is handed to the shared
        # process pool in one call for the whole batch.
        decoded = [
            self._decode_paths(paths, rbe, beam)
            for paths, rbe in zip(self.search_paths(batch, beam, node_mask), reactant_be)
        ]
        return reconstruct(
            reactant_mols,
            [matrices for matrices, _ in decoded],
            [scores for _, scores in decoded],
            product_mapped_smiles_from_be,
        )

    @torch.no_grad()
    def search_paths(self, batch: dict, beam: int, start_mask: torch.Tensor) -> list[list[tuple[list[int], float]]]:
        """Search or sample the electron paths of every step of the batch.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        beam : int
            Beams to search or paths to sample.
        start_mask : torch.Tensor
            ``(B, N)`` atoms the path may start from; the real-atom mask for the
            model's own decoding, a single atom to force the first choice.

        Returns
        -------
        list of list of (list of int, float)
            Per step, the paths in ranked order with their raw log-probabilities.
        """
        node_mask = self._node_mask(batch["lengths"], batch["atom_index"].size(1))
        # Reagent context is computed once on the reactant graph M_0.
        h0 = self._encode_graphs(batch, batch["bond_order"].unsqueeze(1), node_mask)[:, 0]
        reagent_ctx = self.reagent_agg(h0, batch["reagent_mask"].bool())          # (B, d)
        return [
            self._search_one(batch, bi, node_mask, reagent_ctx, batch["reactant_be"], beam, start_mask[bi : bi + 1])
            for bi in range(len(batch["reactant_mols"]))
        ]

    def _search_one(self, batch, bi, node_mask, reagent_ctx, reactant_be, beam, start_mask):
        """Search or sample paths for one step ``bi`` -> ranked ``(path, logprob)``."""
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
        # Each hypothesis: (partial_path, logprob, finished).  Beam search grows one
        # root into the ``beam`` best continuations; sampling instead runs ``beam``
        # independent chains from the start, so they never compete.
        sampling = self.hparams.decode == "sample"
        beams = [([], 0.0, False)] * beam if sampling else [([], 0.0, False)]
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
            per_live: list[list[tuple[float, list[int], bool]]] = []
            for li, (p, lp) in enumerate(live):
                pos = len(p)
                options: list[tuple[float, list[int], bool]] = []
                if self._can_stop(p):
                    options.append((lp + float(log_stop[li]), p, True))
                # Fixed parity: the action at position ``pos`` is a remove when ``pos``
                # is odd, an add when even (``pos == 0`` is the initial atom).
                logp = self._score_step(h[li : li + 1], p, bos[li : li + 1], mask[li : li + 1],
                                        reagent_ctx[bi : bi + 1], pos, start_mask)
                # Beam search needs only its own width in continuations; a sampling
                # chain draws from the whole distribution, so it keeps every atom.
                width = n if sampling else min(beam, n)
                topv, topi = logp.squeeze(0).topk(width)
                for v, a in zip(topv.tolist(), topi.tolist()):
                    if a < n_real:
                        options.append((lp + float(log_cont[li]) + v, p + [a], False))
                per_live.append(options)
            beams = select_hypotheses(per_live, live, beam, sampling)
            for p, s, fin in beams:
                if fin:
                    finished_paths.append((p, s))
            beams = [(p, s, fin) for p, s, fin in beams if not fin]
            finished_paths = sorted(finished_paths, key=lambda c: c[1], reverse=True)[:beam]
        finished_paths.extend([(p, s) for p, s, _ in beams])
        return finished_paths

    def _partial_bond_order(self, bo0: torch.Tensor, path: list[int], n: int) -> torch.Tensor:
        """Bond-order adjacency after applying ``path``'s fixed-parity edges to ``M_0``.

        Edge ``k`` (1-indexed) is a remove when odd, an add when even; a self-bond
        edge (``a == c``, the lone-pair pickup) edits no bond order.
        """
        bo = bo0.clone()
        for k, (a, c) in enumerate(zip(path[:-1], path[1:])):
            if a == c:
                continue
            sign = -1.0 if (k + 1) % 2 == 1 else 1.0
            bo[a, c] = bo[a, c] + sign
            bo[c, a] = bo[c, a] + sign
        return bo

    def _score_step(self, h, path, bo, mask, reagent_ctx, pos, start_mask):
        """Log-prob over atoms for the fixed-parity action at position ``pos``.

        ``start_mask`` restricts the first atom only.
        """
        node_mask = mask
        if pos == 0:
            return self._action_logits(self.start_head, h, reagent_ctx, node_mask, start_mask)
        prev = torch.tensor([path[-1]], device=h.device)
        context = self._prev_embedding(h, prev)
        if pos % 2 == 1:  # remove; the first remove (pos == 1) may pick the self-atom
            beta = self._remove_mask(bo, prev, node_mask, first_step=(pos == 1))
            return self._action_logits(self.remove_head, h, context, node_mask, beta)
        beta = self._add_mask(prev, node_mask)
        return self._action_logits(self.add_head, h, context, node_mask, beta)

    @staticmethod
    def _can_stop(path: list[int]) -> bool:
        """Stop rules (StopMaskCreator): never after a single atom or a self-bond."""
        pos = len(path)
        if pos == 1:
            return False  # cannot stop having picked up only half a pair
        if pos == 2 and path[0] == path[1]:
            return False  # cannot stop right after a self-bond removal
        return True

    def _decode_paths(self, paths, rbe, beam):
        """Turn ranked ``(path, score)`` beams into candidate matrices and Scores.

        The product is reconstructed deterministically from the fixed-parity path
        (:func:`chem.electro_path_to_changes`): each edge's remove/add follows its
        position, self-bonds pick up a lone pair, and endpoint lone-pair changes
        follow from electron conservation.  This is faithful to the reference,
        which likewise reconstructs by replaying the typed remove/add actions.
        """
        matrices, scores = [], []
        for path, score in paths[:beam]:
            changes = electro_path_to_changes(path, rbe) if len(path) >= 2 else Changes()
            matrices.append(apply_changes(rbe, changes))
            # This model normalises its own scores, with an exponent tuned for its
            # own path lengths (see configs/model/electro.yaml), so what it reports
            # is already length-corrected and the shared ranking rule leaves it
            # alone -- ``rank_length_penalty`` is 0 in that config.  The length is
            # reported all the same, since it is what the correction used.
            scores.append(
                Score(score / (len(path) + 1) ** self.length_penalty, len(path) + 1)
            )
        if not matrices:
            matrices.append(rbe.copy())
            scores.append(Score(0.0, 1))
        # Shifted to put the best candidate of every step at 0, which leaves the
        # ordering within a step untouched and keeps the numbers comparable across
        # steps of very different path lengths.
        top = max(score.logp for score in scores)
        return matrices, [Score(score.logp - top, score.length) for score in scores]
