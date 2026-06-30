"""ELECTRO: generative model of electron paths (Bradshaw et al., ICLR 2019).

ELECTRO models a linear-electron-flow reaction as an ordered electron path -
a sequence of atoms along which bonds are alternately broken and formed.  A gated
graph neural network (GGNN) encodes the reactant; an autoregressive pointer
decoder then selects the start atom and each subsequent step, reproducing the
start / move / continue factorization of the paper.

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
    path_to_changes,
    product_smiles_from_be,
)
from models.base import BaseMechModel, StepResult, make_step_result
from models.recon import reconstruct

STOP = -1  #: Sentinel appended to every target path to mark termination.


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
        """Return ``(B, N, dim)`` node embeddings for the batch of graphs."""
        # Bond-order-weighted adjacency (not binary): the message a node receives
        # along a bond scales with that bond's order, so a double/triple bond passes
        # a stronger message than a single bond.  Binarising it discarded the bond
        # order entirely — the one feature an electron-flow model most needs, since
        # it predicts changes to those very orders.  Diagonal is already zero.
        adjacency = bond_order
        h = self.atom_emb(atom_index) + self.scalar(atom_scalars)
        b, n, d = h.shape
        for _ in range(self.layers):
            aggregated = torch.matmul(adjacency, self.message(h))
            h = self.gru(aggregated.reshape(b * n, d), h.reshape(b * n, d)).view(b, n, d)
            h = h * node_mask.unsqueeze(-1)
        return h


class Electro(BaseMechModel):
    """Pointer-network electron-path model for single-step prediction.

    Parameters
    ----------
    dim : int
        Hidden dimension.
    ggnn_layers : int
        Number of GGNN propagation steps.
    max_path : int
        Maximum number of atoms in a decoded path.
    length_penalty : float
        Beam re-ranking exponent.  Final candidates are ranked by
        ``summed_logprob / (path_len + 1) ** length_penalty``; ``0.0`` recovers
        the raw summed-log-prob ranking, larger values counteract beam search's
        bias toward shorter paths (which accumulate fewer negative log-probs).
    """

    def __init__(self, dim: int = 256, ggnn_layers: int = 4, max_path: int = 10,
                 length_penalty: float = 0.0, score_aggregate: str = "max", **kwargs):
        super().__init__(**kwargs)
        self.max_path = max_path
        self.length_penalty = length_penalty
        self.score_aggregate = score_aggregate
        self.encoder = GGNN(dim, ggnn_layers)
        # nn.GRU instead of GRUCell: the training path runs the full T-step
        # sequence in one CUDNN kernel, eliminating T Python dispatch calls.
        self.decoder = nn.GRU(dim, dim)
        self.start_query = nn.Parameter(torch.randn(dim))
        self.stop_vector = nn.Parameter(torch.randn(dim))
        self.query_proj = nn.Linear(dim, dim)

    @property
    def model_name(self) -> str:
        return "electro"

    def _node_embeddings(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode graphs and return ``(node_embeddings, node_mask)``."""
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        h = self.encoder(batch["atom_index"], batch["atom_scalars"], batch["bond_order"], node_mask)
        return h, node_mask

    def _pointer_logits(self, query: torch.Tensor, h: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """Score every atom plus a STOP slot against the decoder ``query``.

        Parameters
        ----------
        query : torch.Tensor
            ``(B, dim)`` decoder query.
        h : torch.Tensor
            ``(B, N, dim)`` node embeddings.
        node_mask : torch.Tensor
            ``(B, N)`` boolean mask.

        Returns
        -------
        torch.Tensor
            ``(B, N + 1)`` log-probabilities (last column is STOP).
        """
        query = self.query_proj(query)
        atom_scores = torch.bmm(h, query.unsqueeze(-1)).squeeze(-1)
        atom_scores = atom_scores.masked_fill(~node_mask, -1e9)
        stop_scores = (query * self.stop_vector).sum(-1, keepdim=True)
        return torch.log_softmax(torch.cat([atom_scores, stop_scores], dim=-1), dim=-1)

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Cross-entropy over ground-truth electron paths.

        The loop over time steps is replaced by a single nn.GRU call over the
        T-step sequence followed by a batched einsum for all pointer logits,
        reducing Python dispatch from O(T) kernel launches to O(1).

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar cross-entropy loss.
        """
        h, node_mask = self._node_embeddings(batch)
        b, n, d = h.shape
        path, path_len = batch["path"], batch["path_len"]
        T = path.size(1)

        # GRU input at step t is h[path[t-1]]; step 0 uses start_query (no GRU).
        # Build T-1 inputs for steps 1..T-1.
        path_idx = path.clamp(min=0)                                        # (B, T)
        start = self.start_query.expand(b, 1, d)                           # (B, 1, d)

        # A batch of only terminating steps (reactant == product) pads to
        # max_path == 1, so there are zero decoder steps. CUDNN's GRU rejects a
        # length-0 sequence, so skip it: the lone query is then the start query
        # and every target is STOP.
        if T > 1:
            gru_inputs = h.gather(1, path_idx[:, :-1].unsqueeze(-1).expand(b, T - 1, d))
            # Single CUDNN RNN call over all T-1 decoder steps.
            h0 = h.mean(dim=1).unsqueeze(0)                                 # (1, B, d)
            decoder_out, _ = self.decoder(gru_inputs.transpose(0, 1), h0)   # (T-1, B, d)
            # Queries: start_query at t=0, GRU output at t=1..T-1.
            all_queries = torch.cat([start, decoder_out.transpose(0, 1)], dim=1)  # (B, T, d)
        else:
            all_queries = start                                            # (B, 1, d)

        # Compute all T pointer distributions in parallel with einsum.
        q_proj = self.query_proj(all_queries)                               # (B, T, d)
        atom_scores = torch.einsum("btd,bnd->btn", q_proj, h)               # (B, T, N)
        atom_scores = atom_scores.masked_fill(~node_mask.unsqueeze(1), -1e9)
        stop_scores = (q_proj * self.stop_vector).sum(-1, keepdim=True)     # (B, T, 1)
        logp = torch.log_softmax(
            torch.cat([atom_scores, stop_scores], dim=-1), dim=-1
        )                                                                    # (B, T, N+1)

        target = torch.where(path == STOP, torch.full_like(path_idx, n), path_idx)
        t_idx = torch.arange(T, device=h.device)
        active = (t_idx.unsqueeze(0) < path_len.unsqueeze(1)).float()       # (B, T)
        loss = -(logp.gather(2, target.unsqueeze(-1)).squeeze(-1) * active).sum()
        return loss / active.sum().clamp_min(1.0)

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Beam-search over electron paths, then convert paths to products.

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
        h, node_mask = self._node_embeddings(batch)
        b, n, d = h.shape
        beam = num_samples
        h_exp = h.repeat_interleave(beam, dim=0)
        mask_exp = node_mask.repeat_interleave(beam, dim=0)
        state = h_exp.mean(dim=1).unsqueeze(0)                              # (1, B*beam, d)
        query = self.start_query.expand(b * beam, d)
        seqs = [[[] for _ in range(beam)] for _ in range(b)]
        scores = torch.zeros(b, beam, device=h.device)
        scores[:, 1:] = float("-inf")
        finished = torch.zeros(b * beam, dtype=torch.bool, device=h.device)

        for _ in range(self.max_path):
            logp = self._pointer_logits(query, h_exp, mask_exp)
            logp = logp.masked_fill(finished.unsqueeze(-1), float("-inf"))
            logp[finished, n] = 0.0
            cand = scores.view(-1, 1) + logp
            vocab = cand.size(-1)
            top_scores, top_idx = cand.view(b, beam * vocab).topk(beam, dim=-1)
            beam_idx = top_idx // vocab
            token_idx = top_idx % vocab
            flat = (torch.arange(b, device=h.device).unsqueeze(1) * beam + beam_idx).view(-1)
            new_seqs = [[None] * beam for _ in range(b)]
            for bi in range(b):
                for k in range(beam):
                    src = int(beam_idx[bi, k])
                    tok = int(token_idx[bi, k])
                    path = list(seqs[bi][src])
                    if tok != n:
                        path = path + [tok]
                    new_seqs[bi][k] = path
            seqs = new_seqs
            scores = top_scores
            finished = finished[flat] | (token_idx.view(-1) == n)
            chosen = token_idx.view(-1).clamp(max=n - 1)
            prev_emb = h_exp.gather(1, chosen.view(b * beam, 1, 1).expand(b * beam, 1, d)).squeeze(1)
            # Single-step GRU: (1, B*beam, d) input, (1, B*beam, d) hidden.
            out, state = self.decoder(prev_emb.unsqueeze(0), state[:, flat])
            state = state                                                    # (1, B*beam, d)
            query = out.squeeze(0)                                          # (B*beam, d)
            if finished.all():
                break

        reactant_mols = batch["reactant_mols"]
        reactant_be = batch["reactant_be"]
        matrices = [
            [
                apply_changes(reactant_be[bi], path_to_changes(seqs[bi][k]) if seqs[bi][k] else Changes())
                for k in range(beam)
            ]
            for bi in range(b)
        ]
        # Length-penalised path scores, then exponentiated to per-molecule
        # probabilities (stabilised by subtracting each molecule's max).  The exp
        # is monotonic so ``"max"`` aggregation ranks identically to the raw
        # log-prob ranking, while ``"sum"`` aggregation marginalises the
        # probability over every beam path that decodes to the same product.
        norm = [
            [float(scores[bi, k]) / (len(seqs[bi][k]) + 1) ** self.length_penalty for k in range(beam)]
            for bi in range(b)
        ]
        cand_scores = [[math.exp(s - max(norm[bi])) for s in norm[bi]] for bi in range(b)]
        candidates = reconstruct(reactant_mols, matrices, cand_scores, product_smiles_from_be)
        return [make_step_result(candidates[bi], beam, aggregate=self.score_aggregate) for bi in range(b)]
