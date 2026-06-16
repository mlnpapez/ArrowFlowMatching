"""Shared neural building blocks: positional encoding, token embedding, SMILES decoder, beam search.

Bug fix vs original: PositionalEncoding ``max_len`` is raised to 4096 and
propagated through TokenEmbedding and SmilesDecoder.  The old hard-coded 1024
cap caused:
  - G2S+H training crash: ``RuntimeError: size of tensor a (1044) must match b (1024)``
  - G2S eval crash: ``cudaErrorIllegalAddress`` during beam search when generated
    sequence exceeded 1024 tokens.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding added to token embeddings.

    Parameters
    ----------
    dim : int
        Embedding dimension.
    max_len : int
        Maximum supported sequence length.  Defaults to 4096 so that even
        very long explicit-hydrogen SMILES strings never exceed the buffer.
    """

    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to ``x`` of shape ``(B, L, dim)``."""
        return x + self.pe[:, : x.size(1)]


def subsequent_mask(size: int, device: torch.device) -> torch.Tensor:
    """Return a ``(size, size)`` boolean causal mask (``True`` above diagonal).

    Parameters
    ----------
    size : int
        Sequence length.
    device : torch.device
        Target device.

    Returns
    -------
    torch.Tensor
        Upper-triangular boolean mask.
    """
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)


class TokenEmbedding(nn.Module):
    """Scaled token embedding followed by sinusoidal positional encoding.

    Parameters
    ----------
    vocab_size : int
        Embedding table rows.
    dim : int
        Embedding dimension.
    pad_id : int
        Padding token id.
    max_len : int
        Maximum sequence length for positional encoding.
    """

    def __init__(self, vocab_size: int, dim: int, pad_id: int, max_len: int = 4096):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.pos = PositionalEncoding(dim, max_len)
        self.scale = math.sqrt(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Embed token ids ``(B, L)`` into ``(B, L, dim)`` with positions added."""
        return self.pos(self.embedding(ids) * self.scale)


class SmilesDecoder(nn.Module):
    """Transformer decoder producing SMILES token log-probabilities.

    Shared by the Molecular Transformer and the Graph2SMILES decoder.

    Parameters
    ----------
    vocab_size : int
        Vocabulary size.
    dim : int
        Model dimension.
    heads : int
        Number of attention heads.
    layers : int
        Number of decoder layers.
    d_ff : int
        Feed-forward hidden size.
    dropout : float
        Dropout probability.
    pad_id : int
        Padding token id.
    max_len : int
        Maximum positional encoding length.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        heads: int,
        layers: int,
        d_ff: int,
        dropout: float,
        pad_id: int,
        max_len: int = 4096,
    ):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, dim, pad_id, max_len)
        layer = nn.TransformerDecoderLayer(dim, heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.out = nn.Linear(dim, vocab_size)

    def forward(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_pad_mask: torch.Tensor,
        tgt_pad_mask: torch.Tensor | None = None,
        last_only: bool = False,
    ) -> torch.Tensor:
        """Return log-probabilities for the target tokens.

        Parameters
        ----------
        tgt_ids : torch.Tensor
            ``(B, L)`` decoder input token ids.
        memory : torch.Tensor
            ``(B, S, dim)`` encoder output.
        memory_pad_mask : torch.Tensor
            ``(B, S)`` mask, ``True`` where memory is padding.
        tgt_pad_mask : torch.Tensor, optional
            ``(B, L)`` mask, ``True`` where target is padding.
        last_only : bool
            When ``True`` project only the final position, returning
            ``(B, 1, vocab)`` instead of ``(B, L, vocab)``.  Beam search
            only uses ``[:, -1]`` so this avoids a gigantic allocation.
        """
        x = self.embedding(tgt_ids)
        causal = subsequent_mask(tgt_ids.size(1), tgt_ids.device)
        hidden = self.decoder(
            x,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        return torch.log_softmax(self.out(hidden[:, -1:] if last_only else hidden), dim=-1)


@torch.no_grad()
def beam_search(
    step_fn: Callable[[torch.Tensor], torch.Tensor],
    batch_size: int,
    beam_size: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int,
    device: torch.device,
) -> list[list[tuple[list[int], float]]]:
    """Batched beam search over an autoregressive decoder.

    Parameters
    ----------
    step_fn : callable
        Maps ``(B * beam, t)`` token ids to ``(B * beam, vocab)`` log-probs.
    batch_size : int
        Number of independent inputs.
    beam_size : int
        Beam width.
    bos_id, eos_id, pad_id : int
        Special token ids.
    max_len : int
        Maximum generated length.
    device : torch.device
        Device for the search tensors.

    Returns
    -------
    list of list of (list[int], float)
        Per input, beams ordered by score.
    """
    beam = beam_size
    seqs = torch.full((batch_size * beam, 1), bos_id, dtype=torch.long, device=device)
    scores = torch.full((batch_size, beam), float("-inf"), device=device)
    scores[:, 0] = 0.0
    scores = scores.view(-1)
    finished = torch.zeros(batch_size * beam, dtype=torch.bool, device=device)

    for _ in range(max_len):
        logp = step_fn(seqs)[:, -1]
        vocab = logp.size(-1)
        logp = logp.masked_fill(finished.unsqueeze(-1), float("-inf"))
        logp[finished, pad_id] = 0.0
        cand = scores.unsqueeze(-1) + logp
        cand = cand.view(batch_size, beam * vocab)
        top_scores, top_idx = cand.topk(beam, dim=-1)
        beam_idx = top_idx // vocab
        token_idx = top_idx % vocab
        flat_beam = (torch.arange(batch_size, device=device).unsqueeze(1) * beam + beam_idx).view(-1)
        seqs = torch.cat([seqs[flat_beam], token_idx.view(-1, 1)], dim=1)
        scores = top_scores.view(-1)
        finished = finished[flat_beam] | (token_idx.view(-1) == eos_id)
        if finished.all():
            break

    results: list[list[tuple[list[int], float]]] = []
    seqs = seqs.view(batch_size, beam, -1)
    scores = scores.view(batch_size, beam)
    for b in range(batch_size):
        beams = []
        for k in range(beam):
            tokens = seqs[b, k, 1:].tolist()
            if eos_id in tokens:
                tokens = tokens[: tokens.index(eos_id)]
            beams.append((tokens, float(scores[b, k])))
        results.append(beams)
    return results
