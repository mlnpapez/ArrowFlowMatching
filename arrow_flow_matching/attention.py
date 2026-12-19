"""The transformer body the three flow models share.

Frozen interface.  The relative-attention layer and the joint entry codes below
fix the architecture every released checkpoint was trained with.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

#: Cap on ``B * group * N * N`` when a roll-out is vectorised over candidates,
#: which bounds the attention memory of one call.
_SAMPLE_BUDGET = 6_000_000

#: Bond-order alphabet of an off-diagonal entry: 0 (no bond) .. 3 (triple).
NUM_BOND_VALUES = 4
#: Lone-pair electron alphabet of a diagonal entry: 0 .. 14 electrons (the widest
#: range the dataset uses; the off-diagonal alphabet above is likewise exact).
NUM_LONE_VALUES = 15
#: Joint (reactant, current) code of an off-diagonal entry, which is what the
#: pairwise input of the network carries.  It gives the encoder both where the
#: chain stands and where it started, so it can see which entries it has
#: already changed.
NUM_BOND_CODES = NUM_BOND_VALUES * NUM_BOND_VALUES
#: The same joint code for a diagonal entry.
NUM_LONE_CODES = NUM_LONE_VALUES * NUM_LONE_VALUES


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding of (possibly fractional) diffusion timesteps.

    Parameters
    ----------
    timesteps : torch.Tensor
        1-D tensor of timesteps, one per batch element.
    dim : int
        Output embedding dimension.
    max_period : int
        Controls the minimum frequency.

    Returns
    -------
    torch.Tensor
        ``(len(timesteps), dim)`` embedding.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class RelAttentionLayer(nn.Module):
    """Self-attention layer with additive relative-position embeddings.

    Parameters
    ----------
    dim : int
        Model dimension.
    heads : int
        Number of attention heads.
    d_ff : int
        Feed-forward hidden size.
    dropout : float
        Dropout probability.
    """

    def __init__(self, dim: int, heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.dim_per_head = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.u = nn.Parameter(torch.randn(dim))
        self.w = nn.Parameter(torch.randn(dim))
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(dim, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor, rbf_pad: torch.Tensor, time_hd: torch.Tensor
    ) -> torch.Tensor:
        """Apply pre-norm relative self-attention and feed-forward to ``x``.

        The additive relative bias ``bd = (q+w)·cat([rbf, time])`` is computed as
        two terms.  The radial term depends on the atom pair, so it is contracted
        against ``rbf_pad`` — only the heads spanned by the radial block.  The
        timestep term is identical for every key, so it reduces to a per-(head,
        query) offset broadcast across keys, computed in O(B·N·dim) over the
        O(B·N²·dim) grid it is never materialised into.  Their sum is exactly the
        bias the concatenated relative tensor would have produced.

        Parameters
        ----------
        x : torch.Tensor
            ``(B, N, dim)`` node features.
        pad_mask : torch.Tensor
            ``(B, 1, N)`` boolean mask, ``True`` where keys are padding.
        rbf_pad : torch.Tensor
            ``(B, N, N, rbf_heads*dh)`` radial relative tensor, zero-padded to a
            whole number of heads.
        time_hd : torch.Tensor
            ``(B, heads, dh)`` per-head timestep vector (zero on the radial dims).
        """
        b, n, d = x.shape
        h, dh = self.heads, self.dim_per_head
        normed = self.norm1(x)

        def shape(t: torch.Tensor) -> torch.Tensor:
            return t.view(b, n, h, dh).transpose(1, 2)

        q, k, v = shape(self.q(normed)), shape(self.k(normed)), shape(self.v(normed))
        q = q / math.sqrt(dh)
        u = self.u.view(1, h, 1, dh)
        w = self.w.view(1, h, 1, dh)
        qw = q + w
        # Timestep term: constant across keys -> per-(head, query) offset.
        bd_time = (qw * time_hd.unsqueeze(2)).sum(-1)
        # Radial term: contracted only over the heads the radial block spans.
        rbf_heads = rbf_pad.shape[-1] // dh
        rbf_h = rbf_pad.view(b, n, n, rbf_heads, dh).permute(0, 3, 1, 4, 2)
        bd_rbf = torch.matmul(qw[:, :rbf_heads].unsqueeze(-2), rbf_h).squeeze(-2)
        bd = F.pad(bd_rbf, (0, 0, 0, 0, 0, h - rbf_heads)) + bd_time.unsqueeze(-1)
        # The content term (q+u)·kᵀ is left to scaled_dot_product_attention with
        # scale=1 (q is already scaled), which fuses softmax and the value matmul
        # into one memory-efficient kernel that keeps the scores off memory.
        bias = bd.masked_fill(pad_mask.unsqueeze(1), float("-inf"))
        context = F.scaled_dot_product_attention(q + u, k, v, attn_mask=bias, scale=1.0)
        context = context.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.dropout(self.out(context))
        return x + self.ff(self.norm2(x))
