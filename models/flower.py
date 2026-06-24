"""FlowER: flow matching for electron redistribution (Joung et al., Nature 2025).

https://arxiv.org/pdf/2502.12979
https://github.com/FongMunHong/FlowER

"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from chem import (
    ELEM_LIST,
    canonical_match_smiles,
    product_mapped_smiles_from_be,
)
from models.base import BaseMechModel, StepResult, make_step_result
from models.recon import canonicalize, reconstruct

_SAMPLE_BUDGET = 6_000_000  #: Cap on B*group*N*N when vectorising ODE noise samples (bounds attention memory).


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


def _zero_center(matrix: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Subtract the masked mean so valid entries of ``matrix`` sum to zero."""
    counts = mask.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    mean = (matrix * mask).sum(dim=(1, 2), keepdim=True) / counts
    return (matrix - mean) * mask


class RBFExpansion(nn.Module):
    """Expand each BE-matrix entry over a bank of radial basis functions.

    Parameters
    ----------
    low, high : float
        Range of RBF centres.
    gap : float
        Spacing between centres; also the Gaussian width.
    """

    def __init__(self, low: float, high: float, gap: float):
        super().__init__()
        centers = torch.linspace(low, high, int(math.ceil((high - low) / gap)))
        self.register_buffer("centers", centers)
        self.gap = gap
        self.dim = len(centers)

    def forward(self, matrix: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the ``(B, N, N, dim)`` RBF expansion of ``matrix``."""
        rbf = torch.exp(-((matrix.unsqueeze(-1) - self.centers) ** 2) / self.gap)
        return rbf.masked_fill(mask.unsqueeze(-1), 0.0)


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
        query) offset broadcast across keys, computed in O(B·N·dim) instead of
        being materialised into the O(B·N²·dim) grid.  Their sum is exactly the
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
        # into one memory-efficient kernel instead of materialising the scores.
        bias = bd.masked_fill(pad_mask.unsqueeze(1), float("-inf"))
        context = F.scaled_dot_product_attention(q + u, k, v, attn_mask=bias, scale=1.0)
        context = context.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.dropout(self.out(context))
        return x + self.ff(self.norm2(x))


class FlowEREncoder(nn.Module):
    """Graph transformer mapping a transient BE state to a ΔBE prediction.

    Parameters
    ----------
    dim, layers, heads, d_ff, dropout : int / float
        Transformer hyperparameters.
    rbf_low, rbf_high, rbf_gap : float
        Radial-basis expansion parameters.
    """

    def __init__(self, dim, layers, heads, d_ff, dropout, rbf_low, rbf_high, rbf_gap):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_per_head = dim // heads
        self.atom_embedding = nn.Embedding(len(ELEM_LIST), dim, padding_idx=0)
        self.rbf = RBFExpansion(rbf_low, rbf_high, rbf_gap)
        self.time_dim = dim - self.rbf.dim
        self.time_embed = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim), nn.SiLU(), nn.Linear(self.time_dim, self.time_dim)
        )
        self.rbf_proj = nn.Sequential(nn.Linear(self.rbf.dim, self.rbf.dim), nn.GELU())
        self.layers = nn.ModuleList(
            [RelAttentionLayer(dim, heads, d_ff, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.q_off, self.k_off = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.q_diag, self.k_diag, self.v_diag = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.diag_out = nn.Linear(dim, 1)
        self.rel_out = nn.Linear(dim, 1)

    def embed_atoms(self, atom_ids: torch.Tensor) -> torch.Tensor:
        """Return scaled atom embeddings ``(B, N, dim)`` — constant across ODE steps."""
        return self.atom_embedding(atom_ids) * math.sqrt(self.dim)

    def forward(self, atom_ids, lengths, matrix, timestep, atom_emb=None):
        """Predict the zero-summed, symmetric ΔBE for a transient state.

        Parameters
        ----------
        atom_ids : torch.Tensor
            ``(B, N)`` element ids.
        lengths : torch.Tensor
            ``(B,)`` true atom counts.
        matrix : torch.Tensor
            ``(B, N, N)`` transient BE matrix.
        timestep : torch.Tensor
            ``(B,)`` flow-matching time in ``[0, 1]``.
        atom_emb : torch.Tensor, optional
            Pre-computed ``(B, N, dim)`` atom embeddings; computed from
            ``atom_ids`` when ``None``.

        Returns
        -------
        torch.Tensor
            ``(B, N, N)`` predicted ΔBE (symmetric, zero-summed).
        """
        b, n = atom_ids.shape
        dh = self.dim_per_head
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        pad_mask = ~node_mask.unsqueeze(1)
        matrix_mask = ~(node_mask.unsqueeze(1) & node_mask.unsqueeze(2))

        # The relative bias is ``cat([rbf, time])``: the radial term ``rbf`` varies
        # per atom pair, but the timestep term is identical for every pair.  Rather
        # than broadcast ``time`` into the O(B·N²·dim) grid and re-read it in every
        # layer, keep ``rbf`` as the only pairwise tensor (zero-padded to a whole
        # number of heads) and hand the layers a per-head ``time`` vector laid into
        # the dims after the radial block — algebraically identical, but each layer
        # reads only the ~4×-narrower ``rbf_pad`` instead of the full relative grid.
        time = self.time_embed(timestep_embedding(timestep, self.time_dim))
        rbf = self.rbf_proj(self.rbf(matrix, matrix_mask))
        rbf_dim = rbf.shape[-1]
        rbf_heads = -(-rbf_dim // dh)
        rbf_pad = F.pad(rbf, (0, rbf_heads * dh - rbf_dim))
        time_hd = F.pad(time, (rbf_dim, 0)).view(b, self.heads, dh)

        x = self.embed_atoms(atom_ids) if atom_emb is None else atom_emb
        for layer in self.layers:
            x = layer(x, pad_mask, rbf_pad, time_hd)
        x = self.norm(x)

        diag_scores = torch.matmul(self.q_diag(x), self.k_diag(x).transpose(1, 2)) / math.sqrt(self.dim)
        diag_scores = diag_scores.masked_fill(matrix_mask, -1e9)
        diag_context = torch.matmul(torch.softmax(diag_scores, dim=-1), self.v_diag(x))
        diag = self.diag_out(diag_context).squeeze(-1)

        off = torch.matmul(self.q_off(x), self.k_off(x).transpose(1, 2)) / math.sqrt(self.dim)
        # rel_out(cat([rbf, time])) split the same way: the radial part is pairwise,
        # the timestep part a per-batch scalar broadcast across all pairs.
        w_ro = self.rel_out.weight
        rbf_term = F.linear(rbf, w_ro[:, :rbf_dim]).squeeze(-1)
        time_term = (F.linear(time, w_ro[:, rbf_dim:]) + self.rel_out.bias).view(b, 1, 1)
        off = off + rbf_term + time_term
        out = torch.diagonal_scatter(off, diag, dim1=-2, dim2=-1)
        out = out.masked_fill(matrix_mask, 0.0)
        out = _zero_center(out, (~matrix_mask).float())
        return out + out.transpose(1, 2)


class FlowER(BaseMechModel):
    """Conditional flow-matching model over BE matrices.

    Parameters
    ----------
    emb_dim : int
        Transformer model dimension.
    enc_num_layers : int
        Number of encoder layers.
    enc_heads : int
        Number of attention heads.
    enc_filter_size : int
        Feed-forward hidden size.
    dropout : float
        Dropout probability.
    sigma : float
        Noise standard deviation.
    rbf_low, rbf_high, rbf_gap : float
        RBF expansion parameters.
    ode_steps : int
        Euler integration steps during inference.
    """

    def __init__(
        self,
        emb_dim: int = 256,
        enc_num_layers: int = 6,
        enc_heads: int = 16,
        enc_filter_size: int = 1024,
        dropout: float = 0.0,
        sigma: float = 0.15,
        rbf_low: float = 0.0,
        rbf_high: float = 8.0,
        rbf_gap: float = 0.1,
        ode_steps: int = 10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sigma = sigma
        self.ode_steps = ode_steps
        self.encoder = FlowEREncoder(
            emb_dim, enc_num_layers, enc_heads, enc_filter_size, dropout, rbf_low, rbf_high, rbf_gap
        )
        # Inductor without CUDA graphs: BucketBatchSampler feeds many distinct
        # molecule sizes, and "reduce-overhead" (CUDA graphs) corrupts its graph
        # tree state across dynamic shapes. Plain inductor keeps kernel fusion
        # speedups while marking shapes dynamic to avoid recompilation per size.
        self.encoder = torch.compile(self.encoder, dynamic=True)

    @property
    def model_name(self) -> str:
        return "flower"

    def _noise(self, mask: torch.Tensor) -> torch.Tensor:
        """Draw zero-centred, symmetric Gaussian noise on the valid sub-matrix."""
        noise = torch.randn_like(mask) * mask
        noise = _zero_center(noise, mask)
        return noise.add(noise.transpose(1, 2)).mul_(0.5)

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Flow-matching MSE loss on the conditional vector field.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar MSE loss.
        """
        x0, x1, lengths = batch["src"], batch["tgt"], batch["lengths"]
        b, n, _ = x0.shape
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)).float()
        x0 = x0.masked_fill(mask == 0, 0.0)
        x1 = x1.masked_fill(mask == 0, 0.0)
        t = torch.rand(b, device=x0.device)
        xt = t.view(b, 1, 1) * x1 + (1 - t).view(b, 1, 1) * x0 + self._noise(mask) * self.sigma
        vt = self.encoder(batch["atom_ids"], lengths, xt, t)
        target = x1 - x0
        return (((vt - target) * mask) ** 2).sum() / mask.sum()

    @torch.no_grad()
    def _sample_products(self, batch: dict, num_samples: int) -> list[list[tuple[str, float]]]:
        """Integrate the flow and reconstruct one mapped product per sample.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Number of independent noise samples.

        Returns
        -------
        list of list of (str, float)
            Per step, ``num_samples`` ``(mapped_smiles_or_empty, 1.0)`` candidates.
        """
        lengths = batch["lengths"]
        b, n, _ = batch["src"].shape
        ns = num_samples
        sizes = [int(lengths[s].item()) for s in range(b)]
        dt = 1.0 / self.ode_steps

        # Vectorise the independent noise samples into the batch dimension so the
        # ODE runs over many samples at once instead of looping num_samples times.
        # The group size adapts to the padded atom count so small molecules pack
        # all samples into one pass (best GPU utilisation) while large-N batches —
        # whose N*N attention already fills memory — fall back toward one sample
        # at a time, bounding the encoder's (B*group, heads, N, N) footprint.
        group = max(1, min(ns, _SAMPLE_BUDGET // (b * n * n)))
        matrices: list[list[np.ndarray]] = [[] for _ in range(b)]
        done = 0
        while done < ns:
            cur = min(group, ns - done)
            atom_ids = batch["atom_ids"].repeat_interleave(cur, dim=0)
            lengths_r = lengths.repeat_interleave(cur, dim=0)
            node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths_r[:, None]
            mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)).float()
            atom_emb = self.encoder.embed_atoms(atom_ids)
            x = batch["src"].repeat_interleave(cur, dim=0).masked_fill(mask == 0, 0.0)
            x = x + self._noise(mask) * self.sigma
            for i in range(self.ode_steps):
                t = torch.full((b * cur,), i * dt, device=x.device)
                x = x + self.encoder(atom_ids, lengths_r, x, t, atom_emb=atom_emb) * dt
            xg = x.cpu().numpy()
            for s in range(b):
                size = sizes[s]
                for r in range(cur):
                    matrices[s].append(xg[s * cur + r, :size, :size])
            done += cur

        reactant_mols = batch["reactant_mols"]
        scores = [[1.0] * ns for _ in range(b)]
        return reconstruct(reactant_mols, matrices, scores, product_mapped_smiles_from_be)

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Generate ranked product predictions by ODE-integrated flow sampling.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Number of independent noise samples.

        Returns
        -------
        list of StepResult
            One result per step.
        """
        candidates = self._sample_products(batch, num_samples)
        canon = canonicalize([[s for s, _ in c] for c in candidates])
        scores = [[sc for _, sc in c] for c in candidates]
        return [
            make_step_result(list(zip(cn, sc)), num_samples, aggregate="sum")
            for cn, sc in zip(canon, scores)
        ]

    @torch.no_grad()
    def predict_mapped(self, batch: dict, num_samples: int) -> list[list[tuple[str, float]]]:
        """Like predict but returns atom-mapped products for recursive pathway generation.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Number of independent noise samples.

        Returns
        -------
        list of list of (str, float)
            Per step, ranked ``(mapped_smiles, score)`` candidates.
        """
        results: list[list[tuple[str, float]]] = []
        for candidate in self._sample_products(batch, num_samples):
            counts: dict[str, list] = {}
            for mapped, score in candidate:
                key = canonical_match_smiles(mapped) if mapped else ""
                if not key:
                    continue
                counts[key] = [counts[key][0] + score, mapped] if key in counts else [score, mapped]
            ranked = sorted(counts.values(), key=lambda v: v[0], reverse=True)
            results.append([(mapped, score) for score, mapped in ranked])
        return results
