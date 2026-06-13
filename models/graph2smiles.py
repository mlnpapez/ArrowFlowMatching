"""Graph2SMILES: a graph encoder with a SMILES decoder (Tu & Coley).

Bug fix vs original: the ``max_len`` parameter is now propagated through
``SmilesDecoder`` all the way to ``TokenEmbedding`` and ``PositionalEncoding``,
which previously had a hard-coded ceiling of 1024.  This fixed two failures:
  - G2S+H training: ``RuntimeError: size mismatch (1044 vs 1024)``
  - G2S eval: ``cudaErrorIllegalAddress`` when beam sequences grew beyond 1024.
"""

from __future__ import annotations

import torch
from torch import nn

from chem import (
    ELEM_LIST,
    NUM_ATOM_SCALARS,
    SmilesVocab,
    canonical_match_smiles,
    featurize_mol,
    graph_mol,
    pad_stack,
    pad_stack_matrix,
    represent,
)
from data import MechStep
from models.base import BaseMechModel, StepResult, make_step_result
from models.layers import SmilesDecoder, beam_search


def _pad_ids(sequences: list[list[int]], pad_id: int) -> torch.Tensor:
    """Right-pad id sequences into a ``(B, L_max)`` long tensor."""
    length = max(len(s) for s in sequences)
    return torch.tensor([s + [pad_id] * (length - len(s)) for s in sequences], dtype=torch.long)


class GraphEncoder(nn.Module):
    """Dense message-passing encoder producing per-atom memory vectors.

    Parameters
    ----------
    dim : int
        Hidden dimension.
    layers : int
        Number of message-passing layers.
    dropout : float
        Dropout probability.
    """

    def __init__(self, dim: int, layers: int, dropout: float):
        super().__init__()
        self.atom_emb = nn.Embedding(len(ELEM_LIST), dim, padding_idx=0)
        self.scalar = nn.Linear(NUM_ATOM_SCALARS, dim)
        self.message = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(layers)])
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, atom_index, atom_scalars, bond_order, node_mask):
        """Encode a batch of graphs into ``(B, N, dim)`` node features."""
        adjacency = bond_order + torch.eye(bond_order.size(1), device=bond_order.device)
        degree = adjacency.sum(-1, keepdim=True).clamp_min(1.0)
        adjacency = adjacency / degree
        h = self.atom_emb(atom_index) + self.scalar(atom_scalars)
        for message, norm in zip(self.message, self.norm):
            aggregated = torch.matmul(adjacency, h)
            h = norm(h + self.dropout(self.act(message(aggregated))))
        return h * node_mask.unsqueeze(-1)


class Graph2SMILES(BaseMechModel):
    """Graph-encoder / SMILES-decoder model for single-step product prediction.

    Parameters
    ----------
    vocab_size : int
        Maximum vocabulary size.
    dim, heads, enc_layers, dec_layers, d_ff, dropout : int / float
        Model hyperparameters.
    max_len : int
        Maximum generated SMILES length (also sets positional encoding limit).
    explicit_h : bool
        Use Kekulé + explicit-hydrogen representation (``graph2smiles_h``).
    """

    def __init__(
        self,
        vocab_size: int = 1024,
        dim: int = 256,
        heads: int = 8,
        enc_layers: int = 6,
        dec_layers: int = 4,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 4096,
        explicit_h: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.explicit_h = explicit_h
        self.vocab: SmilesVocab | None = None
        self.encoder = GraphEncoder(dim, enc_layers, dropout)
        # max_len is propagated to PositionalEncoding to avoid OOM crashes on
        # long sequences (explicit-H SMILES can exceed 1024 tokens).
        self.decoder = SmilesDecoder(vocab_size, dim, heads, dec_layers, d_ff, dropout, pad_id=0, max_len=max_len)

    @property
    def model_name(self) -> str:
        return "graph2smiles_h" if self.explicit_h else "graph2smiles"

    def build_vocab(self, steps: list[MechStep]) -> None:
        """Build the SMILES token vocabulary from training data.

        Parameters
        ----------
        steps : list of MechStep
            Training steps to scan.
        """
        texts = []
        for step in steps:
            texts.append(represent(step.reactant, self.explicit_h))
            texts.append(represent(step.product, self.explicit_h))
        self.vocab = SmilesVocab.from_smiles_iter(t for t in texts if t)

    def extra_state(self) -> dict:
        return {"vocab_itos": self.vocab.itos}

    def load_extra_state(self, state: dict) -> None:
        self.vocab = SmilesVocab(state["vocab_itos"][4:])

    def collate(self, steps: list[MechStep]) -> dict:
        """Featurize steps into graph + target SMILES tensors.

        Parameters
        ----------
        steps : list of MechStep
            Batch of elementary steps.

        Returns
        -------
        dict
            Batch with graph arrays and target token id sequences.
        """
        graphs = [featurize_mol(graph_mol(s.reactant, self.explicit_h)) for s in steps]
        atom_index = [g[0] for g in graphs]
        atom_scalars = [g[1] for g in graphs]
        bond_order = [g[2] for g in graphs]
        lengths = [len(a) for a in atom_index]
        tgt = [self.vocab.encode(represent(s.product, self.explicit_h)) for s in steps]
        return {
            "atom_index": torch.as_tensor(pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long),
            "atom_scalars": torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            "bond_order": torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            "lengths": torch.as_tensor(lengths, dtype=torch.long),
            "tgt": _pad_ids(tgt, self.vocab.pad_id),
            "steps": steps,
        }

    def _encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the graph batch into ``(memory, memory_pad_mask)``."""
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        memory = self.encoder(batch["atom_index"], batch["atom_scalars"], batch["bond_order"], node_mask)
        return memory, ~node_mask

    def training_loss(self, batch: dict) -> torch.Tensor:
        """NLL loss over teacher-forced target SMILES.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar NLL loss.
        """
        memory, pad_mask = self._encode(batch)
        tgt = batch["tgt"]
        logp = self.decoder(tgt[:, :-1], memory, pad_mask, tgt[:, :-1] == self.vocab.pad_id)
        return nn.functional.nll_loss(
            logp.reshape(-1, logp.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=self.vocab.pad_id
        )

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Beam-search SMILES decoding.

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
        memory, pad_mask = self._encode(batch)
        beam = num_samples
        memory_exp = memory.repeat_interleave(beam, dim=0)
        pad_exp = pad_mask.repeat_interleave(beam, dim=0)

        def step_fn(seqs: torch.Tensor) -> torch.Tensor:
            logits = self.decoder(seqs, memory_exp, pad_exp)
            logits[..., len(self.vocab):] = float("-inf")
            return logits

        beams = beam_search(
            step_fn, memory.size(0), beam, self.vocab.bos_id, self.vocab.eos_id,
            self.vocab.pad_id, self.max_len, memory.device,
        )
        results: list[StepResult] = []
        for per_input in beams:
            candidates = [(canonical_match_smiles(self.vocab.decode(tokens)), score) for tokens, score in per_input]
            results.append(make_step_result(candidates, beam, aggregate="max"))
        return results
