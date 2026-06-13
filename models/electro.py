"""ELECTRO: generative model of electron paths (Bradshaw et al., ICLR 2019).

ELECTRO models a linear-electron-flow reaction as an ordered electron path -
a sequence of atoms along which bonds are alternately broken and formed.  A gated
graph neural network (GGNN) encodes the reactant; an autoregressive pointer
decoder then selects the start atom and each subsequent step, reproducing the
start / move / continue factorization of the paper.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    Changes,
    apply_changes,
    be_matrix_from_smiles,
    canonical_match_smiles,
    electron_path,
    extract_changes,
    featurize,
    mol_from_mapped_smiles,
    pad_stack,
    pad_stack_matrix,
    path_to_changes,
    product_from_be_matrix,
)
from data import MechStep
from models.base import BaseMechModel, StepResult, make_step_result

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
        adjacency = (bond_order > 0).float()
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
    """

    def __init__(self, dim: int = 256, ggnn_layers: int = 4, max_path: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.max_path = max_path
        self.encoder = GGNN(dim, ggnn_layers)
        self.decoder = nn.GRUCell(dim, dim)
        self.start_query = nn.Parameter(torch.randn(dim))
        self.stop_vector = nn.Parameter(torch.randn(dim))
        self.query_proj = nn.Linear(dim, dim)

    @property
    def model_name(self) -> str:
        return "electro"

    def collate(self, steps: list[MechStep]) -> dict:
        """Featurize steps into graph tensors with electron path targets.

        Parameters
        ----------
        steps : list of MechStep
            Batch of elementary steps.

        Returns
        -------
        dict
            Batch with graph arrays and target paths.
        """
        atom_index, atom_scalars, bond_order, lengths, paths = [], [], [], [], []
        for step in steps:
            ai, asc, bo = featurize(step.reactant)
            atom_index.append(ai)
            atom_scalars.append(asc)
            bond_order.append(bo)
            lengths.append(len(ai))
            if step.is_terminal:
                paths.append([STOP])
            else:
                changes = self._changes(step)
                path = electron_path(changes)
                paths.append((path + [STOP]) if path is not None else [STOP])
        max_path = max(len(p) for p in paths)
        path_arr = np.full((len(paths), max_path), STOP, dtype=np.int64)
        for k, p in enumerate(paths):
            path_arr[k, : len(p)] = p
        return {
            "atom_index": torch.as_tensor(pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long),
            "atom_scalars": torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            "bond_order": torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            "lengths": torch.as_tensor(lengths, dtype=torch.long),
            "path": torch.as_tensor(path_arr, dtype=torch.long),
            "path_len": torch.as_tensor([len(p) for p in paths], dtype=torch.long),
            "steps": steps,
        }

    @staticmethod
    def _changes(step: MechStep) -> Changes:
        """Extract the BE-matrix changes of a non-terminal step."""
        return extract_changes(be_matrix_from_smiles(step.reactant), be_matrix_from_smiles(step.product))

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
        state = h.mean(dim=1)
        query = self.start_query.expand(b, d)
        stop_index = n
        loss = h.new_zeros(())
        count = h.new_zeros(())
        for t in range(path.size(1)):
            logp = self._pointer_logits(query, h, node_mask)
            target = path[:, t].clamp(min=0)
            target = torch.where(path[:, t] == STOP, torch.full_like(target, stop_index), target)
            active = (t < path_len).float()
            loss = loss - (logp.gather(1, target.unsqueeze(1)).squeeze(1) * active).sum()
            count = count + active.sum()
            chosen = path[:, t].clamp(min=0)
            prev_emb = h.gather(1, chosen.view(b, 1, 1).expand(b, 1, d)).squeeze(1)
            state = self.decoder(prev_emb, state)
            query = state
        return loss / count.clamp_min(1.0)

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
        state = h_exp.mean(dim=1)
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
            state = self.decoder(prev_emb, state[flat])
            query = state
            if finished.all():
                break

        reactant_mols = [mol_from_mapped_smiles(s.reactant) for s in batch["steps"]]
        reactant_be = [be_matrix_from_smiles(s.reactant) for s in batch["steps"]]
        results: list[StepResult] = []
        for bi in range(b):
            candidates: list[tuple[str, float]] = []
            for k in range(beam):
                path = seqs[bi][k]
                changes = path_to_changes(path) if path else Changes()
                product = apply_changes(reactant_be[bi], changes)
                smi, valid = product_from_be_matrix(reactant_mols[bi], product)
                key = canonical_match_smiles(smi) if valid else ""
                candidates.append((key, float(scores[bi, k])))
            results.append(make_step_result(candidates, beam, aggregate="max"))
        return results
