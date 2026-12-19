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

from arrow_flow_matching.attention import _SAMPLE_BUDGET, RelAttentionLayer, timestep_embedding
from arrow_flow_matching.chem import ELEM_LIST, product_mapped_smiles_from_be
from arrow_flow_matching.recon import reconstruct
from arrow_flow_matching.ranking import Score
from models.base import BaseMechModel
from models.recon import MappedCandidates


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
        # the dims after the radial block — algebraically identical, and each layer
        # reads only the ~4×-narrower ``rbf_pad``.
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


class FlowER(MappedCandidates, BaseMechModel):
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
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Integrate the flow and reconstruct one mapped product per sample.

        Every draw leaves the ODE indistinguishable from every other, so each is
        reported at log-probability 0 over a single decision: there is nothing to
        rank by but how often a product came back, which is FlowER's own rule and
        the reason this model has no score column.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Number of independent noise samples.

        Returns
        -------
        list of list of (str, Score)
            Per step, ``num_samples`` ``(mapped_smiles_or_empty, score)`` candidates.
        """
        matrices, _ = self.sample_chains(batch, num_samples)
        scores = [[Score(0.0, 1)] * num_samples for _ in matrices]
        return reconstruct(batch["reactant_mols"], matrices, scores, product_mapped_smiles_from_be)

    @torch.no_grad()
    def sample_chains(self, batch: dict, num_samples: int) -> tuple[list, list]:
        """Integrate the ODE of :meth:`mapped_candidates` and keep every path.

        Returns
        -------
        matrices : list of list of np.ndarray
            Per step, the continuous endpoint matrix of every sample.
        paths : list of list of torch.Tensor
            Per step and sample, the ``(ode_steps + 1, N, N)`` states on the
            device, from the noised reactant to the endpoint.
        """
        lengths = batch["lengths"]
        b, n, _ = batch["src"].shape
        ns = num_samples
        sizes = [int(lengths[s].item()) for s in range(b)]
        dt = 1.0 / self.ode_steps

        # Vectorise the independent noise samples into the batch dimension so the
        # ODE runs over many samples at once in one pass.
        # The group size adapts to the padded atom count so small molecules pack
        # all samples into one pass (best GPU utilisation) while large-N batches —
        # whose N*N attention already fills memory — fall back toward one sample
        # at a time, bounding the encoder's (B*group, heads, N, N) footprint.
        group = max(1, min(ns, _SAMPLE_BUDGET // (b * n * n)))
        matrices: list[list[np.ndarray]] = [[] for _ in range(b)]
        paths: list[list[torch.Tensor]] = [[] for _ in range(b)]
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
            states = [x.half()]
            for i in range(self.ode_steps):
                t = torch.full((b * cur,), i * dt, device=x.device)
                x = x + self.encoder(atom_ids, lengths_r, x, t, atom_emb=atom_emb) * dt
                states.append(x.half())
            stacked = torch.stack(states, 1)
            xg = x.cpu().numpy()
            for s in range(b):
                size = sizes[s]
                for r in range(cur):
                    matrices[s].append(xg[s * cur + r, :size, :size])
                    paths[s].append(stacked[s * cur + r])
            done += cur
        return matrices, paths

