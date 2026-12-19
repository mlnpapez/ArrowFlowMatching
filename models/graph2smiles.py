"""Graph2SMILES: a graph encoder with a SMILES decoder (Tu & Coley).

Bug fix vs original: the ``max_len`` parameter is now propagated through
``SmilesDecoder`` all the way to ``TokenEmbedding`` and ``PositionalEncoding``,
which previously had a hard-coded ceiling of 1024.  This fixed two failures:
  - G2S+H training: ``RuntimeError: size mismatch (1044 vs 1024)``
  - G2S eval: ``cudaErrorIllegalAddress`` when beam sequences grew beyond 1024.

https://arxiv.org/pdf/2110.09681
https://github.com/coleygroup/Graph2SMILES

"""

from __future__ import annotations

import torch
from torch import nn

from arrow_flow_matching.chem import ELEM_LIST, NUM_ATOM_SCALARS, SmilesVocab, represent
from arrow_flow_matching.ranking import Score, StepResult, make_step_result
from models.base import BaseMechModel
from arrow_flow_matching.recon import canonicalize
from models.utils import SmilesDecoder, _pad, cached_beam_search

_EVAL_CHUNK = 64  #: inputs per cached beam-search call; bounds the KV-cache footprint
_VOCAB_SAMPLE = 50000  #: steps scanned to build the SMILES vocab (the token alphabet saturates long before this, so a sample replaces the multi-minute RDKit pass over all ~2M steps at startup)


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

    def build_vocab(self, steps: list[tuple[str, str, str]]) -> None:
        texts = []
        for reactant, product, _ in steps[:_VOCAB_SAMPLE]:
            texts.append(represent(reactant, self.explicit_h))
            texts.append(represent(product, self.explicit_h))
        self.vocab = SmilesVocab.from_smiles_iter(t for t in texts if t)

    def extra_state(self) -> dict:
        return {"vocab_itos": self.vocab.itos}

    def load_extra_state(self, state: dict) -> None:
        self.vocab = SmilesVocab(state["vocab_itos"][4:])

    def _encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the graph batch into ``(memory, memory_pad_mask)``."""
        lengths = batch["lengths"]
        n = batch["atom_index"].size(1)
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        memory = self.encoder(batch["atom_index"], batch["atom_scalars"], batch["bond_order"], node_mask)
        return memory, ~node_mask

    def training_loss(self, batch: dict) -> torch.Tensor:
        memory, pad_mask = self._encode(batch)
        # ``repr_products`` are the worker-computed map-free target strings.
        tgt = _pad(
            [self.vocab.encode(p) for p in batch["repr_products"]],
            self.vocab.pad_id,
        ).to(self.device)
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
        reactants = batch["reactants"]
        beam = num_samples
        sampling = self.hparams.decode == "sample"
        vocab = self.vocab
        results: list[StepResult] = []
        for start in range(0, memory.size(0), _EVAL_CHUNK):
            # The graph encoder's memory is over atoms, so derive the target length
            # bound from the reactant token length: products share the reactant's
            # atoms and never exceed ~1.4x its token count.
            src_len = max(len(vocab.encode(represent(r))) for r in reactants[start : start + _EVAL_CHUNK])
            gen_len = min(self.max_len, int(1.5 * src_len) + 16)
            beams = cached_beam_search(
                self.decoder, memory[start : start + _EVAL_CHUNK], pad_mask[start : start + _EVAL_CHUNK],
                len(vocab), beam, vocab.bos_id, vocab.eos_id, vocab.pad_id, gen_len,
                sampling=sampling,
            )
            decoded = [[vocab.decode(tokens) for tokens, _ in per_input] for per_input in beams]
            # Both decoders accumulate a real sequence log-probability, so the
            # score is kept whichever one produced the candidate; the ranking rule
            # decides whether it is used, whether the duplicates are counted
            # instead, or whether the token count it is reported with normalises it.
            scores = [
                [Score(score, len(tokens)) for tokens, score in per_input]
                for per_input in beams
            ]
            for canon, scs in zip(canonicalize(decoded), scores):
                results.append(
                    make_step_result(
                        list(zip(canon, scs)),
                        aggregate=self.aggregate,
                        length_penalty=self.hparams.rank_length_penalty,
                        budget=num_samples,
                    )
                )
        return results
