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

import torch
import torch.nn.functional as F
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
    ) -> torch.Tensor:
        """Return ``(B, L, vocab)`` log-probabilities for the target tokens.

        Used for teacher-forced training; inference uses the KV-cached
        :meth:`init_cache` / :meth:`step_cached` path instead.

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
        return torch.log_softmax(self.out(hidden), dim=-1)

    def init_cache(self, memory: torch.Tensor, memory_pad_mask: torch.Tensor) -> list[dict]:
        """Build a per-layer KV cache for incremental decoding.

        Cross-attention keys/values depend only on ``memory`` and are computed
        once here; self-attention keys/values start empty and grow one position
        per :meth:`step_cached` call.

        Parameters
        ----------
        memory : torch.Tensor
            ``(B, S, dim)`` encoder output.
        memory_pad_mask : torch.Tensor
            ``(B, S)`` mask, ``True`` where memory is padding.

        Returns
        -------
        list of dict
            One cache entry per decoder layer.
        """
        heads = self.decoder.layers[0].self_attn.num_heads
        bias = torch.zeros(memory.size(0), 1, 1, memory.size(1), device=memory.device, dtype=memory.dtype)
        bias = bias.masked_fill(memory_pad_mask[:, None, None, :], float("-inf"))
        cache = []
        for layer in self.decoder.layers:
            ck, cv = _project_kv(layer.multihead_attn, memory, heads)
            cache.append({"cross_k": ck, "cross_v": cv, "cross_bias": bias, "self_k": None, "self_v": None})
        return cache

    def step_cached(self, tok: torch.Tensor, position: int, cache: list[dict]) -> torch.Tensor:
        """Decode one token using the KV cache, returning ``(B, vocab)`` log-probs.

        Parameters
        ----------
        tok : torch.Tensor
            ``(B,)`` token ids for the current position.
        position : int
            0-based position of ``tok`` in the sequence (for positional encoding).
        cache : list of dict
            Per-layer cache from :meth:`init_cache`, updated in place.
        """
        emb = self.embedding.embedding(tok) * self.embedding.scale
        h = (emb + self.embedding.pos.pe[:, position]).unsqueeze(1)
        heads = self.decoder.layers[0].self_attn.num_heads
        for layer, entry in zip(self.decoder.layers, cache):
            n1 = layer.norm1(h)
            q, k, v = _project_qkv(layer.self_attn, n1, heads)
            entry["self_k"] = k if entry["self_k"] is None else torch.cat([entry["self_k"], k], dim=2)
            entry["self_v"] = v if entry["self_v"] is None else torch.cat([entry["self_v"], v], dim=2)
            attn = F.scaled_dot_product_attention(q, entry["self_k"], entry["self_v"])
            h = h + layer.self_attn.out_proj(_merge_heads(attn))

            n2 = layer.norm2(h)
            qc = _project_q(layer.multihead_attn, n2, heads)
            cross = F.scaled_dot_product_attention(qc, entry["cross_k"], entry["cross_v"], attn_mask=entry["cross_bias"])
            h = h + layer.multihead_attn.out_proj(_merge_heads(cross))

            h = h + layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm3(h)))))
        return torch.log_softmax(self.out(h.squeeze(1)), dim=-1)


def _split_heads(t: torch.Tensor, heads: int) -> torch.Tensor:
    """Reshape ``(B, L, dim)`` to ``(B, heads, L, dim/heads)``."""
    b, n, d = t.shape
    return t.view(b, n, heads, d // heads).transpose(1, 2)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    """Reshape ``(B, heads, L, dh)`` back to ``(B, L, dim)``."""
    b, h, n, dh = t.shape
    return t.transpose(1, 2).reshape(b, n, h * dh)


def _project_qkv(attn: nn.MultiheadAttention, x: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Self-attention Q, K, V projections from a packed ``in_proj_weight``."""
    q, k, v = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
    return _split_heads(q, heads), _split_heads(k, heads), _split_heads(v, heads)


def _project_q(attn: nn.MultiheadAttention, x: torch.Tensor, heads: int) -> torch.Tensor:
    """Cross-attention query projection (first third of ``in_proj_weight``)."""
    dim = x.size(-1)
    q = F.linear(x, attn.in_proj_weight[:dim], attn.in_proj_bias[:dim])
    return _split_heads(q, heads)


def _project_kv(attn: nn.MultiheadAttention, x: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-attention key/value projections (last two thirds of ``in_proj_weight``)."""
    dim = x.size(-1)
    k = F.linear(x, attn.in_proj_weight[dim : 2 * dim], attn.in_proj_bias[dim : 2 * dim])
    v = F.linear(x, attn.in_proj_weight[2 * dim :], attn.in_proj_bias[2 * dim :])
    return _split_heads(k, heads), _split_heads(v, heads)


@torch.no_grad()
def cached_beam_search(
    decoder: "SmilesDecoder",
    memory: torch.Tensor,
    memory_pad_mask: torch.Tensor,
    vocab_len: int,
    beam_size: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int,
) -> list[list[tuple[list[int], float]]]:
    """Beam search with KV caching and active-set shrinking.

    Reuses cached self/cross attention keys and values, turning the per-step
    cost from O(L) (full-prefix recompute) into O(1).  Inputs whose every beam
    has emitted EOS are removed from the working batch each step, so a single
    straggler runs alone instead of forcing the whole batch to ``max_len`` —
    keeping the GPU busy only on sequences that are still generating.

    Parameters
    ----------
    decoder : SmilesDecoder
        Trained decoder providing ``init_cache``/``step_cached``.
    memory : torch.Tensor
        ``(B, S, dim)`` encoder output (un-expanded).
    memory_pad_mask : torch.Tensor
        ``(B, S)`` mask, ``True`` where memory is padding.
    vocab_len : int
        Active vocabulary size; logits beyond it are masked out.
    beam_size, bos_id, eos_id, pad_id, max_len : int
        Standard beam-search parameters.

    Returns
    -------
    list of list of (list[int], float)
        Per input, beams ordered by score.
    """
    beam = beam_size
    device = memory.device
    b = memory.size(0)
    mem = memory.repeat_interleave(beam, dim=0)
    pad = memory_pad_mask.repeat_interleave(beam, dim=0)
    cache = decoder.init_cache(mem, pad)

    seqs = torch.full((b * beam, 1), bos_id, dtype=torch.long, device=device)
    scores = torch.full((b, beam), float("-inf"), device=device)
    scores[:, 0] = 0.0
    scores = scores.view(-1)
    finished = torch.zeros(b * beam, dtype=torch.bool, device=device)
    cur = torch.full((b * beam,), bos_id, dtype=torch.long, device=device)
    alive = torch.arange(b, device=device)  # original input index per active group
    results: list[list[tuple[list[int], float]] | None] = [None] * b

    def _store(group_seqs: torch.Tensor, group_scores: torch.Tensor, original: int) -> None:
        beams = []
        for k in range(beam):
            toks = group_seqs[k, 1:].tolist()
            if eos_id in toks:
                toks = toks[: toks.index(eos_id)]
            beams.append((toks, float(group_scores[k])))
        results[original] = beams

    for position in range(max_len):
        a = alive.size(0)
        logp = decoder.step_cached(cur, position, cache)
        logp[:, vocab_len:] = float("-inf")
        logp = logp.masked_fill(finished.unsqueeze(-1), float("-inf"))
        logp[finished, pad_id] = 0.0
        cand = (scores.unsqueeze(-1) + logp).view(a, beam * logp.size(-1))
        top_scores, top_idx = cand.topk(beam, dim=-1)
        token_idx = top_idx % logp.size(-1)
        beam_idx = top_idx // logp.size(-1)
        flat = (torch.arange(a, device=device).unsqueeze(1) * beam + beam_idx).view(-1)

        # Reorder token history and KV cache by surviving-beam parent on the GPU.
        seqs = torch.cat([seqs[flat], token_idx.view(-1, 1)], dim=1)
        for entry in cache:
            entry["self_k"] = entry["self_k"][flat]
            entry["self_v"] = entry["self_v"][flat]
        scores = top_scores.view(-1)
        finished = finished[flat] | (token_idx.view(-1) == eos_id)
        cur = token_idx.view(-1)

        # Retire fully-finished inputs, then shrink the working batch to the rest.
        done_group = finished.view(a, beam).all(dim=-1)
        if done_group.any():
            done_idx = done_group.nonzero(as_tuple=True)[0]
            seqs_g, scores_g = seqs.view(a, beam, -1), scores.view(a, beam)
            for gi in done_idx.tolist():
                _store(seqs_g[gi], scores_g[gi], int(alive[gi]))
            keep = (~done_group).repeat_interleave(beam)
            alive = alive[~done_group]
            if alive.numel() == 0:
                break
            seqs, scores, finished, cur = seqs[keep], scores[keep], finished[keep], cur[keep]
            for entry in cache:
                for key in ("self_k", "self_v", "cross_k", "cross_v", "cross_bias"):
                    entry[key] = entry[key][keep]

    # Any inputs still active at max_len keep their best partial hypotheses.
    if alive.numel() > 0:
        seqs_g, scores_g = seqs.view(alive.size(0), beam, -1), scores.view(alive.size(0), beam)
        for gi in range(alive.size(0)):
            _store(seqs_g[gi], scores_g[gi], int(alive[gi]))
    return results
