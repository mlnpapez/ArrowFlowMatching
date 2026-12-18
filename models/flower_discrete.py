"""Discrete FlowER: a Markov bridge over integer bond-electron matrices.

MODELS.md section 11.  FlowER (``models/flower.py``) transports the reactant
matrix to the product matrix through a *continuous* vector space: its
intermediate states carry fractional and negative entries, its endpoint is
off-lattice and has to be rounded by an untrained projection, and its squared-
error objective is mean-seeking, so a step with two competing mechanisms is
regressed to their average.

This model replaces the straight line with its discrete counterpart, a Markov
bridge (Campbell et al., arXiv:2402.04997; Gat et al., arXiv:2407.15595), taking
the reactant itself as the source in the manner of RetroBridge
(arXiv:2308.16212) and RetroSynFlow (arXiv:2506.04439) rather than a mask or a
uniform prior.  Every entry of the bond-electron matrix is a categorical
variable -- bond orders off the diagonal, lone-pair electron counts on it -- and

    p_t(x_e | B_r, B_p) = (1 - t) * delta(x_e, B_r[e]) + t * delta(x_e, B_p[e]),

so ``x(t)`` is drawn by flipping each entry from its reactant to its product
value independently with probability ``t``.  Every intermediate state is then an
integer bond-electron matrix, that is a partially executed mechanism.  The
network predicts the *endpoint* distribution ``p_theta(. | x(t), t)`` per entry
and is trained by cross-entropy, a proper scoring rule that keeps competing
mechanisms as separate modes and supplies a log-probability ranking score that
the continuous model can only approximate by counting repeated samples.

Sampling is the Euler scheme for the generating rate

    u_t(y_e, x_e) = (1 / (1 - t)) * (p_theta(y_e | x(t), t) - delta(y_e, x_e)),

that is, at each step every entry is resampled from the endpoint distribution
with probability ``h / (1 - t)`` and left alone otherwise.  Because an entry may
be revised later in the light of the entries decided before it, the chain can
correct itself -- what the one-shot factorisation of ``reactron`` cannot do --
and its final state is already admissible, so no rounding is involved.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from chem import ELEM_LIST, product_mapped_smiles_from_be
from models.base import BaseMechModel, Score
from models.flower import _SAMPLE_BUDGET, RelAttentionLayer, timestep_embedding
from models.recon import MappedCandidates, reconstruct

#: Bond-order alphabet of an off-diagonal entry: 0 (no bond) .. 3 (triple).
NUM_BOND_VALUES = 4
#: Lone-pair electron alphabet of a diagonal entry: 0 .. 14 electrons (the widest
#: range the dataset uses; the off-diagonal alphabet above is likewise exact).
NUM_LONE_VALUES = 15
#: Joint (reactant, current) code of an off-diagonal entry -- what the pairwise
#: input of the network is: not just where the bridge stands, but where it
#: started, so the encoder can see which entries it has already flipped.
NUM_BOND_CODES = NUM_BOND_VALUES * NUM_BOND_VALUES
#: The same joint code for a diagonal entry.
NUM_LONE_CODES = NUM_LONE_VALUES * NUM_LONE_VALUES
#: Logit given at initialisation to "the endpoint equals the current value".
#:
#: Under a bridge whose source is the reactant, the endpoint of all but a handful
#: of entries *is* the current value: a step changes four to six entries out of
#: the thousands in a matrix.  Learning that identity map from scratch is what an
#: Adam-trained model is worst at -- its update is bounded by the learning rate,
#: so a logit gap wide enough to be confident takes tens of thousands of steps to
#: accumulate, and until it does the model predicts the majority class (no bond)
#: everywhere.  Seeding the per-index priors with a one-hot on the current value
#: hands the model that identity for free (the classifier-bias-from-class-priors
#: trick, applied per entry value rather than globally), leaving training to
#: learn only where the endpoint *departs* from the current state -- which is the
#: mechanism.  It is an initialisation, not a constraint: the priors are ordinary
#: parameters and are free to move.
COPY_LOGIT = 8.0


class DiscreteFlowEREncoder(nn.Module):
    """Graph transformer mapping an integer BE state to endpoint logits.

    The transformer stack is FlowER's (:class:`models.flower.RelAttentionLayer`),
    so the two models differ only where the discretisation demands it.

    **Input.**  FlowER spreads a continuous entry over ~120 Gaussian radial basis
    centres and mixes them with a dense ``(120, 120)`` map at every atom pair.  A
    discrete entry needs neither: its whole content is the joint code
    ``(B_r[e], x(t)[e])`` — where the bridge started and where it stands, so the
    encoder can see which entries it has already flipped.  Off the diagonal that
    code takes ``NUM_BOND_CODES = 16`` values, so the pairwise tensor is a
    16-wide one-hot projected to ``dim // 2`` channels: a quarter of FlowER's
    pairwise traffic.

    The diagonal is not carried in that tensor at all.  A diagonal entry is a
    lone-pair count, which is a property of *one atom*, so its code joins the
    atom embedding — ``N`` values instead of ``N**2``, and the pairwise alphabet
    stays at 16 instead of the 225 a shared table would need.

    **Output.**  A categorical distribution per entry: a low-rank bilinear form
    per bond class off the diagonal, a linear head per lone-pair class on it,
    each offset by a learned prior over the entry's code (the "copy the current
    value" pathway, see :data:`COPY_LOGIT`) and by a per-timestep term.

    Parameters
    ----------
    dim : int
        Model dimension; must be divisible by ``heads``.
    layers : int
        Number of transformer layers.
    heads : int
        Number of attention heads.
    d_ff : int
        Feed-forward hidden size.
    dropout : float
        Dropout probability.

    Notes
    -----
    Two widths are derived from ``dim`` rather than exposed as knobs, so the size
    sweep scales the model with ``dim`` alone: the pairwise tensor takes
    ``dim // 2`` channels (the remaining ``dim // 2`` carry the timestep term of
    the relative bias, exactly as in FlowER) and each bond class gets a
    ``dim // 8``-dimensional bilinear form.

    Both pairwise maps are ``Linear`` layers over an explicit one-hot rather than
    the ``Embedding`` lookup they are mathematically equal to.  An embedding's
    backward scatters one gradient per atom *pair* into a table of a few dozen
    rows, so millions of atomic adds serialise onto the same few addresses —
    measured at 78% of the step time, and enough on its own to make this model
    ten times slower than FlowER.  Against a one-hot the same map is a GEMM whose
    backward is another GEMM.  Only the per-atom codes, which are ``O(N)`` and so
    cannot contend, are looked up as embeddings.
    """

    def __init__(self, dim: int, layers: int, heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_per_head = dim // heads
        self.pair_dim = dim // 2
        self.time_dim = dim - self.pair_dim
        self.bond_rank = dim // 8
        self.atom_embedding = nn.Embedding(len(ELEM_LIST), dim, padding_idx=0)
        self.lone_embedding = nn.Embedding(NUM_LONE_CODES, dim)
        self.pair_proj = nn.Sequential(nn.Linear(NUM_BOND_CODES, self.pair_dim), nn.GELU())
        self.time_embed = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim), nn.SiLU(), nn.Linear(self.time_dim, self.time_dim)
        )
        self.layers = nn.ModuleList(
            [RelAttentionLayer(dim, heads, d_ff, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.bond_q = nn.Linear(dim, NUM_BOND_VALUES * self.bond_rank)
        self.bond_k = nn.Linear(dim, NUM_BOND_VALUES * self.bond_rank)
        self.bond_prior = nn.Linear(NUM_BOND_CODES, NUM_BOND_VALUES, bias=False)
        self.bond_time = nn.Linear(self.time_dim, NUM_BOND_VALUES)
        self.lone_out = nn.Linear(dim, NUM_LONE_VALUES)
        self.lone_prior = nn.Embedding(NUM_LONE_CODES, NUM_LONE_VALUES)
        self.lone_time = nn.Linear(self.time_dim, NUM_LONE_VALUES)
        self._seed_copy_priors()

    def _seed_copy_priors(self) -> None:
        """Point both priors at the entry's current value (see :data:`COPY_LOGIT`).

        A code is ``B_r[e] * alphabet + x(t)[e]``, so the current value is the
        code modulo the alphabet size.
        """
        bond_code = torch.arange(NUM_BOND_CODES) % NUM_BOND_VALUES
        lone_code = torch.arange(NUM_LONE_CODES) % NUM_LONE_VALUES
        self.bond_prior.weight.data = COPY_LOGIT * F.one_hot(bond_code, NUM_BOND_VALUES).float().T
        self.lone_prior.weight.data = COPY_LOGIT * F.one_hot(lone_code, NUM_LONE_VALUES).float()

    def embed_atoms(self, atom_ids: torch.Tensor) -> torch.Tensor:
        """Return scaled atom embeddings ``(B, N, dim)`` — constant along a chain."""
        return self.atom_embedding(atom_ids) * math.sqrt(self.dim)

    def forward(self, atom_ids, lengths, state, source, timestep, atom_emb=None):
        """Predict per-entry endpoint logits for an integer transient state.

        Parameters
        ----------
        atom_ids : torch.Tensor
            ``(B, N)`` element ids.
        lengths : torch.Tensor
            ``(B,)`` true atom counts.
        state : torch.Tensor
            ``(B, N, N)`` integer BE matrix ``x(t)``.
        source : torch.Tensor
            ``(B, N, N)`` integer reactant BE matrix ``B_r``.
        timestep : torch.Tensor
            ``(B,)`` bridge time in ``[0, 1]``.
        atom_emb : torch.Tensor, optional
            Pre-computed ``(B, N, dim)`` atom embeddings.

        Returns
        -------
        bond_logits : torch.Tensor
            ``(B, NUM_BOND_VALUES, N, N)`` symmetric off-diagonal endpoint logits.
        lone_logits : torch.Tensor
            ``(B, NUM_LONE_VALUES, N)`` diagonal endpoint logits.
        """
        b, n = atom_ids.shape
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        pad_mask = ~node_mask.unsqueeze(1)

        # The joint (reactant, current) code of every entry.  The diagonal of the
        # pairwise grid is zeroed because a diagonal entry's alphabet is the
        # lone-pair one, which would overflow the 16 bond codes; it is carried per
        # atom instead.
        lone_code = torch.diagonal(source, dim1=-2, dim2=-1) * NUM_LONE_VALUES + torch.diagonal(
            state, dim1=-2, dim2=-1
        )
        bond_code = torch.diagonal_scatter(
            source * NUM_BOND_VALUES + state, torch.zeros_like(lone_code), dim1=-2, dim2=-1
        )
        bond_onehot = F.one_hot(bond_code, NUM_BOND_CODES).float()
        pair = self.pair_proj(bond_onehot)

        time = self.time_embed(timestep_embedding(timestep, self.time_dim))
        time_hd = F.pad(time, (self.pair_dim, 0)).view(b, self.heads, self.dim_per_head)

        atoms = self.embed_atoms(atom_ids) if atom_emb is None else atom_emb
        x = atoms + self.lone_embedding(lone_code) * math.sqrt(self.dim)
        for layer in self.layers:
            x = layer(x, pad_mask, pair, time_hd)
        x = self.norm(x)

        shape = (b, n, NUM_BOND_VALUES, self.bond_rank)
        q = self.bond_q(x).view(shape).permute(0, 2, 1, 3)
        k = self.bond_k(x).view(shape).permute(0, 2, 1, 3)
        bilinear = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.bond_rank)
        bond_logits = (
            bilinear
            + bilinear.transpose(-1, -2)
            + self.bond_prior(bond_onehot).permute(0, 3, 1, 2)
            + self.bond_time(time).view(b, NUM_BOND_VALUES, 1, 1)
        )
        lone_logits = (
            self.lone_out(x) + self.lone_prior(lone_code) + self.lone_time(time).unsqueeze(1)
        )
        return bond_logits, lone_logits.transpose(1, 2)


def _symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    """Mirror the upper triangle of ``(..., N, N)`` onto the lower one."""
    upper = torch.triu(matrix)
    return upper + torch.triu(matrix, diagonal=1).transpose(-1, -2)


def _perturb(logits: torch.Tensor) -> torch.Tensor:
    """Add Gumbel noise, so that ``argmax`` becomes a categorical draw.

    The noise is drawn in single precision: under bf16 autocast the ~3 significant
    digits of a bf16 uniform would quantise the draw far more coarsely than the
    logits it perturbs.
    """
    noise = torch.rand(logits.shape, device=logits.device)
    return logits.float() - noise.log().neg().log()


class DiscreteFlowER(MappedCandidates, BaseMechModel):
    """Discrete-flow-matching model over integer BE matrices (see module docstring).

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
    flow_steps : int
        Euler steps of the Markov chain during sampling.
    """

    def __init__(
        self,
        emb_dim: int = 256,
        enc_num_layers: int = 6,
        enc_heads: int = 16,
        enc_filter_size: int = 1024,
        dropout: float = 0.0,
        flow_steps: int = 10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.flow_steps = flow_steps
        self.encoder = DiscreteFlowEREncoder(
            emb_dim, enc_num_layers, enc_heads, enc_filter_size, dropout
        )
        # Same compilation policy as FlowER: plain inductor with dynamic shapes,
        # since BucketBatchSampler feeds many distinct molecule sizes.
        self.encoder = torch.compile(self.encoder, dynamic=True)

    @property
    def model_name(self) -> str:
        return "flower_discrete"

    @staticmethod
    def _integer_matrices(batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(source, node_mask, pair_mask, off_mask)`` from a collated batch.

        The FlowER collate pads BE matrices with a sentinel float, so padding is
        zeroed before the cast that turns the matrix into entry codes.
        """
        src, lengths = batch["src"], batch["lengths"]
        n = src.shape[1]
        node_mask = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
        off_mask = pair_mask & ~torch.eye(n, dtype=torch.bool, device=src.device)
        return src.masked_fill(~pair_mask, 0.0).long(), node_mask, pair_mask, off_mask

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Cross-entropy of the product entries under the predicted endpoint.

        A time ``t`` is drawn uniformly, each entry of the state is flipped from
        its reactant to its product value with probability ``t`` (symmetrically,
        so the state stays a bond-electron matrix), and the network scores the
        true product entries from that state.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Cross-entropy summed over a step's entries, averaged over the batch.
        """
        source, node_mask, pair_mask, off_mask = self._integer_matrices(batch)
        target = batch["tgt"].masked_fill(~pair_mask, 0.0).long()
        b, n, _ = source.shape
        lengths = batch["lengths"]

        t = torch.rand(b, device=source.device)
        flip = _symmetrize(torch.rand(b, n, n, device=source.device) < t.view(b, 1, 1))
        state = torch.where(flip, target, source)

        bond_logits, lone_logits = self.encoder(batch["atom_ids"], lengths, state, source, t)
        bond_target = target.masked_fill(~off_mask, 0)
        lone_target = torch.diagonal(target, dim1=-2, dim2=-1)
        bond_ce = F.cross_entropy(bond_logits, bond_target, reduction="none")
        lone_ce = F.cross_entropy(lone_logits, lone_target, reduction="none")
        # The bond logits and targets are symmetric, so the masked sum counts each
        # unordered pair twice; halving it recovers the upper-triangle sum.  The
        # per-entry sum is averaged over steps rather than over entries, so a
        # mechanism inside a large molecule carries the same weight as the same
        # mechanism inside a small one (an entrywise mean would divide it by the
        # O(N^2) entries the bridge leaves untouched).
        total = 0.5 * (bond_ce * off_mask).sum() + (lone_ce * node_mask).sum()
        return total / b

    @staticmethod
    def _endpoint(bond_logits: torch.Tensor, lone_logits: torch.Tensor) -> torch.Tensor:
        """Assemble the arg-max endpoint matrix from per-entry logits.

        Passing Gumbel-perturbed logits (see :func:`_perturb`) turns the arg-max
        into a draw from the endpoint distribution.

        Parameters
        ----------
        bond_logits, lone_logits : torch.Tensor
            ``(B, C, N, N)`` and ``(B, C, N)`` per-entry endpoint logits.

        Returns
        -------
        torch.Tensor
            ``(B, N, N)`` symmetric integer BE matrix.
        """
        bond = _symmetrize(bond_logits.argmax(1))
        return torch.diagonal_scatter(bond, lone_logits.argmax(1), dim1=-2, dim2=-1)

    @torch.no_grad()
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Run independent chains and reconstruct one mapped product per chain.

        Each chain starts at the reactant matrix and takes ``flow_steps`` Euler
        steps: at step ``i`` the entries are resampled from the endpoint
        distribution with probability ``h / (1 - i h)``, which reaches one at the
        final step, where the mode is taken instead so that the read-out is the
        most probable endpoint of the state the chain reached.  Chains therefore
        differ exactly where the model is uncertain — the reaction centre — and
        agree elsewhere.  A candidate is scored by its endpoint log-probability.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Number of independent chains.

        Returns
        -------
        list of list of (str, Score)
            Per step, ``num_samples`` ``(mapped_smiles_or_empty, score)`` pairs.
            The endpoint log-probability sums one factor per matrix entry, and
            every candidate of a step sums the same ones, so the length a
            length-penalised ranking would read is constant here.
        """
        matrices, scores, _ = self.sample_chains(batch, num_samples)
        return reconstruct(batch["reactant_mols"], matrices, scores, product_mapped_smiles_from_be)

    @torch.no_grad()
    def sample_chains(self, batch: dict, num_samples: int) -> tuple[list, list, list]:
        """Run the independent chains of :meth:`mapped_candidates` and keep their paths.

        Returns
        -------
        matrices : list of list of np.ndarray
            Per step, the endpoint matrix of every chain.
        scores : list of list of Score
            The matching endpoint log-probabilities.
        paths : list of list of torch.Tensor
            Per step and chain, the ``(flow_steps + 1, N, N)`` int8 states on the
            device: the state each Euler update was scored at, then the endpoint.

        An optional ``(B, N)`` ``frozen`` mask of the batch keeps every entry of a
        marked atom at its reactant value through every update, so that a chemist
        can rule out part of a molecule.
        """
        source, node_mask, pair_mask, off_mask = self._integer_matrices(batch)
        lengths = batch["lengths"]
        b, n, _ = source.shape
        frozen = batch.get("frozen", torch.zeros(b, n, dtype=torch.bool)).to(source.device)
        fixed = frozen[:, :, None] | frozen[:, None, :]
        sizes = [int(lengths[s].item()) for s in range(b)]
        h = 1.0 / self.flow_steps

        # Independent chains are vectorised into the batch dimension, in groups
        # sized so the encoder's (B*group, N, N, .) pairwise tensors stay bounded.
        group = max(1, min(num_samples, _SAMPLE_BUDGET // (b * n * n)))
        matrices: list[list] = [[] for _ in range(b)]
        scores: list[list[Score]] = [[] for _ in range(b)]
        paths: list[list[torch.Tensor]] = [[] for _ in range(b)]
        done = 0
        while done < num_samples:
            cur = min(group, num_samples - done)
            atom_ids = batch["atom_ids"].repeat_interleave(cur, dim=0)
            lengths_r = lengths.repeat_interleave(cur, dim=0)
            src_r = source.repeat_interleave(cur, dim=0)
            off_r = off_mask.repeat_interleave(cur, dim=0)
            node_r = node_mask.repeat_interleave(cur, dim=0)
            fixed_r = fixed.repeat_interleave(cur, dim=0)
            atom_emb = self.encoder.embed_atoms(atom_ids)
            x = src_r
            states = [x.to(torch.int8)]
            for i in range(self.flow_steps - 1):
                t = torch.full((b * cur,), i * h, device=x.device)
                bond_logits, lone_logits = self.encoder(
                    atom_ids, lengths_r, x, src_r, t, atom_emb=atom_emb
                )
                endpoint = self._endpoint(_perturb(bond_logits), _perturb(lone_logits))
                flip = _symmetrize(
                    torch.rand(b * cur, n, n, device=x.device) < h / (1.0 - i * h)
                )
                x = torch.where(flip & ~fixed_r, endpoint, x)
                states.append(x.to(torch.int8))
            t = torch.full((b * cur,), 1.0 - h, device=x.device)
            bond_logits, lone_logits = self.encoder(
                atom_ids, lengths_r, x, src_r, t, atom_emb=atom_emb
            )
            x = torch.where(fixed_r, src_r, self._endpoint(bond_logits, lone_logits))
            states.append(x.to(torch.int8))
            stacked = torch.stack(states, 1)
            score = 0.5 * (
                bond_logits.log_softmax(1).amax(1) * off_r
            ).sum((1, 2)) + (lone_logits.log_softmax(1).amax(1) * node_r).sum(1)

            xg = x.cpu().numpy()
            sg = score.float().cpu().numpy()
            for s in range(b):
                size = sizes[s]
                for r in range(cur):
                    matrices[s].append(xg[s * cur + r, :size, :size])
                    scores[s].append(Score(float(sg[s * cur + r]), size * (size + 1) // 2))
                    paths[s].append(stacked[s * cur + r])
            done += cur
        return matrices, scores, paths
