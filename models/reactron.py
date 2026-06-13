"""Reactron: graph electron-flow model (Chen et al., 2025).

Bug fix vs original: gradient checkpointing is applied to the TransformerEncoder
(reactive-attention stack).  Without it, the full self-attention over large
molecule batches caused CUBLAS_STATUS_NOT_INITIALIZED during backward, which
is the secondary failure mode of a CUDA OOM that corrupts the cuBLAS handle.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.utils.checkpoint as ckpt
from torch import nn

from chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    Changes,
    apply_changes,
    be_matrix_from_smiles,
    canonical_match_smiles,
    featurize,
    graph_distance,
    mol_from_mapped_smiles,
    pad_stack,
    pad_stack_matrix,
    product_from_be_matrix,
)
from data import MechStep
from models.base import BaseMechModel, StepResult, make_step_result

_DELTA_RANGE = 2  #: Bond-order changes span [-2, +2] -> 5 classes.
_NUM_CLASSES = 2 * _DELTA_RANGE + 1
_MAX_DIST_BUCKET = 11  #: 0..8 plus far-same-molecule (9) and different-molecule (10).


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
        adjacency = (bond_order > 0).float()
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

    @property
    def model_name(self) -> str:
        return "reactron"

    def collate(self, steps: list[MechStep]) -> dict:
        """Featurize steps into graph tensors with BE-matrix change targets.

        Parameters
        ----------
        steps : list of MechStep
            Batch of elementary steps.

        Returns
        -------
        dict
            Batch with graph arrays and target change tensors.
        """
        atom_index, atom_scalars, bond_order, dist, lengths = [], [], [], [], []
        bond_delta, lone_delta, source, sink = [], [], [], []
        for step in steps:
            ai, asc, bo = featurize(step.reactant)
            atom_index.append(ai)
            atom_scalars.append(asc)
            bond_order.append(bo)
            dist.append(graph_distance(bo))
            lengths.append(len(ai))
            rbe = be_matrix_from_smiles(step.reactant)
            pbe = be_matrix_from_smiles(step.product) if not step.is_terminal else rbe
            delta = pbe - rbe
            bd = np.rint(delta + delta.T).astype(np.int64)
            ld = np.rint(np.diagonal(delta) / 2.0).astype(np.int64)
            bond_delta.append(np.clip(bd, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            lone_delta.append(np.clip(ld, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            source.append(((bd < 0).any(axis=1) | (ld < 0)).astype(np.float32))
            sink.append(((bd > 0).any(axis=1) | (ld > 0)).astype(np.float32))
        return {
            "atom_index": torch.as_tensor(pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long),
            "atom_scalars": torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            "bond_order": torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            "dist": torch.as_tensor(pad_stack_matrix(dist), dtype=torch.long),
            "lengths": torch.as_tensor(lengths, dtype=torch.long),
            "bond_delta": torch.as_tensor(pad_stack_matrix(bond_delta, _DELTA_RANGE), dtype=torch.long),
            "lone_delta": torch.as_tensor(pad_stack([d[:, None] for d in lone_delta], _DELTA_RANGE)[:, :, 0], dtype=torch.long),
            "source": torch.as_tensor(pad_stack([s[:, None] for s in source])[:, :, 0], dtype=torch.float),
            "sink": torch.as_tensor(pad_stack([s[:, None] for s in sink])[:, :, 0], dtype=torch.float),
            "steps": steps,
        }

    def _forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode the batch and return head outputs + node mask.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        tuple
            ``(bond_logits, lone_logits, source_logit, sink_logit, node_mask)``
        """
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        h = self.encoder(batch["atom_index"], batch["atom_scalars"], batch["bond_order"], node_mask)
        # Gradient checkpointing for the reactive-attention stack prevents
        # CUBLAS_STATUS_NOT_INITIALIZED which surfaces as a secondary crash
        # after the forward-pass OOM corrupts the CUDA cuBLAS context.
        h = ckpt.checkpoint(self.attention, h, None, ~node_mask, use_reentrant=False)
        b, _, d = h.shape
        hi = h.unsqueeze(2).expand(b, n, n, d)
        hj = h.unsqueeze(1).expand(b, n, n, d)
        pair = torch.cat([hi, hj, self.dist_emb(batch["dist"])], dim=-1)
        bond_logits = self.bond_head(pair)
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
        bond_logits, lone_logits, _, _, node_mask = self._forward(batch)
        steps = batch["steps"]
        bond_prob = torch.softmax(bond_logits, dim=-1).cpu().numpy()
        lone_prob = torch.softmax(lone_logits, dim=-1).cpu().numpy()
        reactant_mols = [mol_from_mapped_smiles(s.reactant) for s in steps]
        reactant_be = [be_matrix_from_smiles(s.reactant) for s in steps]
        rng = np.random.default_rng(0)
        results: list[StepResult] = []
        for bi in range(len(steps)):
            size = int(batch["lengths"][bi])
            candidates: list[tuple[str, float]] = []
            for _ in range(num_samples):
                changes = self._sample_changes(bond_prob[bi], lone_prob[bi], size, rng)
                product = apply_changes(reactant_be[bi], changes)
                smi, valid = product_from_be_matrix(reactant_mols[bi], product)
                key = canonical_match_smiles(smi) if valid else ""
                candidates.append((key, 1.0))
            results.append(make_step_result(candidates, num_samples, aggregate="sum"))
        return results

    @staticmethod
    def _sample_changes(bond_prob: np.ndarray, lone_prob: np.ndarray, size: int, rng) -> Changes:
        """Sample a discrete electron redistribution from the head distributions.

        Parameters
        ----------
        bond_prob : np.ndarray
            ``(N, N, num_classes)`` bond-change probabilities.
        lone_prob : np.ndarray
            ``(N, num_classes)`` lone-pair-change probabilities.
        size : int
            Number of atoms in this molecule.
        rng : np.random.Generator
            RNG instance.

        Returns
        -------
        Changes
            Sampled discrete electron redistribution.
        """
        bonds: list[tuple[int, int, int]] = []
        for i in range(size):
            for j in range(i + 1, size):
                d = int(rng.choice(len(bond_prob[i, j]), p=bond_prob[i, j])) - _DELTA_RANGE
                if d != 0:
                    bonds.append((i, j, d))
        lone: list[tuple[int, int]] = []
        for i in range(size):
            d = int(rng.choice(len(lone_prob[i]), p=lone_prob[i])) - _DELTA_RANGE
            if d != 0:
                lone.append((i, d))
        return Changes(bonds=bonds, lone=lone)
