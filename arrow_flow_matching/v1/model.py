"""The v1 network, its roll-out, and the interface a released checkpoint is used through.

The body is ``flower_discrete``'s graph transformer over the joint ``(reactant,
current)`` code of every matrix entry.  Only the head differs: in place of a
categorical distribution per entry it emits one logit per move of the alphabet,
plus a single stop logit read off the pooled molecule.  What results is a
categorical sequence model whose likelihood is exact along a trajectory and which
decodes by beam search as well as by sampling.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

from arrow_flow_matching.attention import (
    NUM_BOND_CODES,
    NUM_BOND_VALUES,
    NUM_LONE_CODES,
    NUM_LONE_VALUES,
    RelAttentionLayer,
    _SAMPLE_BUDGET,
    timestep_embedding,
)
from arrow_flow_matching.chem import ELEM_LIST, canonical_match_smiles, product_mapped_smiles_from_be
from arrow_flow_matching.ranking import Score
from arrow_flow_matching.recon import canonicalize, rank_mapped, reconstruct
from arrow_flow_matching.v1.collate import CollateAFM
from arrow_flow_matching.v1.masks import (
    _real,
    masked_log_probs,
    move_mask,
    scatter_moves,
    stop_mask,
)
from arrow_flow_matching.v1.moves import ALPHABETS, MOVE_NAMES, NUM_MOVES, local_table

#: The protocol the released checkpoints are strongest under, and the default of
#: every prediction method: search for the candidates, and rank a product by the
#: summed probability of every trajectory that reached it.
DECODE = "beam"
RANKING = "marginal"
#: Exponent of the GNMT length penalty ``((5 + L) / 6) ** alpha`` the marginal
#: rule applies to a trajectory before summing.
LENGTH_PENALTY = 0.6


class ArrowFlowMatchingEncoder(nn.Module):
    """Graph transformer scoring every move of the alphabet at the current state.

    The body is ``flower_discrete``'s, unchanged: the joint ``(reactant, current)``
    code of each entry -- where the chain started and where it stands, so the
    encoder can see what it has already done -- carried per atom pair off the
    diagonal and per atom on it, then FlowER's relative self-attention.  Only the
    head differs.  In place of a categorical distribution per matrix entry it
    emits one logit per move: a low-rank bilinear form per move type over the
    ordered atom pair, offset by a learned prior over that pair's entry code, plus
    a single stop logit read off the pooled molecule.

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
    Two widths are derived from ``dim``, so a size sweep scales the model with
    ``dim`` alone: the pairwise tensor takes
    ``dim // 2`` channels (the other half carries the step term of the relative
    bias, as in FlowER) and each move type gets a ``dim // 8``-dimensional
    bilinear form -- twice the entrywise model's, because this head has to single
    out one atom *pair* out of $N^2$, and a rank-$d/8$ form is a poor approximation
    of an
    $N\times N$ logit matrix at $N$ in the hundreds.
    """

    def __init__(self, dim: int, layers: int, heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_per_head = dim // heads
        self.pair_dim = dim // 2
        self.time_dim = dim - self.pair_dim
        self.rank = dim // 4
        self.atom_embedding = nn.Embedding(len(ELEM_LIST), dim, padding_idx=0)
        self.lone_embedding = nn.Embedding(NUM_LONE_CODES, dim)
        self.pair_proj = nn.Sequential(nn.Linear(NUM_BOND_CODES, self.pair_dim), nn.GELU())
        self.time_embed = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.layers = nn.ModuleList(
            [RelAttentionLayer(dim, heads, d_ff, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.move_q = nn.Linear(dim, NUM_MOVES * self.rank)
        self.move_k = nn.Linear(dim, NUM_MOVES * self.rank)
        self.move_prior = nn.Linear(NUM_BOND_CODES, NUM_MOVES, bias=False)
        self.move_time = nn.Linear(self.time_dim, NUM_MOVES)
        self.stop_head = nn.Linear(2 * dim + self.time_dim, 1)

    def embed_atoms(self, atom_ids: torch.Tensor) -> torch.Tensor:
        """Return scaled atom embeddings ``(B, N, dim)`` -- constant along a chain."""
        return self.atom_embedding(atom_ids) * math.sqrt(self.dim)

    def forward(self, atom_ids, lengths, state, source, step, atom_emb=None):
        """Score every move and the stop class at the current state.

        Parameters
        ----------
        atom_ids : torch.Tensor
            ``(B, N)`` element ids.
        lengths : torch.Tensor
            ``(B,)`` true atom counts.
        state : torch.Tensor
            ``(B, N, N)`` integer bond--electron matrix of the current state.
        source : torch.Tensor
            ``(B, N, N)`` integer reactant bond--electron matrix.
        step : torch.Tensor
            ``(B,)`` number of moves already applied.
        atom_emb : torch.Tensor, optional
            Pre-computed ``(B, N, dim)`` atom embeddings.

        Returns
        -------
        move_logits : torch.Tensor
            ``(B, NUM_MOVES, N, N)`` per-move logits.
        stop_logit : torch.Tensor
            ``(B,)`` logit of the terminating class.
        """
        b, n = atom_ids.shape
        node_mask = _real(lengths, n)
        pad_mask = ~node_mask.unsqueeze(1)

        lone_code = torch.diagonal(source, dim1=-2, dim2=-1) * NUM_LONE_VALUES + torch.diagonal(
            state, dim1=-2, dim2=-1
        )
        bond_code = torch.diagonal_scatter(
            source * NUM_BOND_VALUES + state, torch.zeros_like(lone_code), dim1=-2, dim2=-1
        )
        bond_onehot = F.one_hot(bond_code, NUM_BOND_CODES).float()
        pair = self.pair_proj(bond_onehot)

        time = self.time_embed(timestep_embedding(step, self.time_dim))
        time_hd = F.pad(time, (self.pair_dim, 0)).view(b, self.heads, self.dim_per_head)

        atoms = self.embed_atoms(atom_ids) if atom_emb is None else atom_emb
        x = atoms + self.lone_embedding(lone_code) * math.sqrt(self.dim)
        for layer in self.layers:
            x = layer(x, pad_mask, pair, time_hd)
        x = self.norm(x)

        shape = (b, n, NUM_MOVES, self.rank)
        q = self.move_q(x).view(shape).permute(0, 2, 1, 3)
        k = self.move_k(x).view(shape).permute(0, 2, 1, 3)
        move_logits = (
            torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.rank)
            + self.move_prior(bond_onehot).permute(0, 3, 1, 2)
            + self.move_time(time).view(b, NUM_MOVES, 1, 1)
        )
        # Stopping is decided from the whole molecule, so the atom features are
        # pooled two ways: the mean says what the molecule is like on average, and
        # the max says whether *some* atom still looks reactive -- which is the
        # actual question, and which a mean over a hundred and fifty atoms buries.
        real = node_mask.unsqueeze(-1)
        mean = (x * real).sum(1) / lengths.unsqueeze(-1)
        peak = x.masked_fill(~real, -torch.inf).amax(1)
        return move_logits, self.stop_head(torch.cat([mean, peak, time], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Roll-out
# ---------------------------------------------------------------------------

def _sample_step(log_probs, score, done, width):
    """Draw one continuation per chain; a finished chain keeps its state and score.

    Returns
    -------
    choice, score, parent : torch.Tensor
        The chosen class, the updated running score, and the row each surviving
        slot continues -- the identity here, since independent chains never
        compete for slots.
    """
    noise = torch.rand_like(log_probs)
    choice = (log_probs - noise.log().neg().log()).argmax(dim=1)
    taken = log_probs.gather(1, choice[:, None]).squeeze(1)
    parent = torch.arange(log_probs.shape[0], device=log_probs.device)
    return choice, torch.where(done, score, score + taken), parent


def _beam_step(log_probs, score, done, width):
    """Keep, per step, the ``width`` highest-scoring continuations of its hypotheses.

    A finished hypothesis is carried forward by giving it exactly one
    continuation -- itself, at its own score -- so it competes for a slot on equal
    terms with the extensions of the live ones.

    Returns
    -------
    choice, score, parent : torch.Tensor
        The chosen class, the surviving scores, and the row each surviving slot
        was expanded from.
    """
    rows, classes = log_probs.shape
    b, stop_index = rows // width, classes - 1
    best = (score[:, None] + log_probs).topk(width, dim=1)
    values = torch.where(done[:, None], torch.full_like(best.values, -math.inf), best.values)
    indices = best.indices.clone()
    values[:, 0] = torch.where(done, score, values[:, 0])
    indices[:, 0] = torch.where(done, torch.full_like(indices[:, 0], stop_index), indices[:, 0])
    pooled = values.view(b, width * width).topk(width, dim=1)
    choice = indices.view(b, width * width).gather(1, pooled.indices)
    offset = torch.arange(b, device=log_probs.device)[:, None] * width
    parent = pooled.indices // width + offset
    return choice.reshape(-1), pooled.values.reshape(-1), parent.reshape(-1)


#: How candidates are generated, keyed by the ``decode`` setting.
DECODERS = {"sample": _sample_step, "beam": _beam_step}


class ArrowFlowMatchingNet(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="arrow-flow-matching",
    repo_url="https://github.com/mlnpapez/ArrowFlowMatching",
    paper_url="https://openreview.net/forum?id=4JKZDLeJC2",
    license="mit",
    tags=["chemistry", "reaction-mechanism", "curly-arrows", "retrosynthesis"],
):
    """Arrow Flow Matching v1: the network, the roll-out and the prediction interface.

    The model writes one elementary step of a mechanism as a short chain of
    electron-pair moves, the curly arrows a chemist draws.  Every move changes
    three entries of the bond--electron matrix and its increments cancel in
    electrons, so conservation is an algebraic identity of the alphabet; stopping
    is masked off unless every atom already sits in an enumerated table of valid
    local states, so every candidate parses as a molecule.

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
    max_moves : int
        Roll-out budget in moves.  Measured over the test split, 99.4% of steps
        need at most ten moves and none needs more than sixteen.
    alphabet : str
        Key of :data:`arrow_flow_matching.v1.moves.ALPHABETS`, the elementary
        events of a chain.
    arch_version : str
        The package subpackage these weights belong to, written into
        ``config.json`` so a loader can dispatch on it.

    Examples
    --------
    >>> model = ArrowFlowMatchingNet.from_pretrained("mlnpapez/afm-v1-base").eval()
    >>> model.predict_smiles(["[CH3:1][Br:2].[OH-:3]"], num_samples=10)[0][0]
    """

    def __init__(
        self,
        emb_dim: int = 512,
        enc_num_layers: int = 6,
        enc_heads: int = 16,
        enc_filter_size: int = 2048,
        dropout: float = 0.0,
        max_moves: int = 40,
        alphabet: str = "arrows",
        arch_version: str = "v1",
    ):
        super().__init__()
        self.max_moves = max_moves
        self.arch_version = arch_version
        self.alphabet_name = alphabet
        self.alphabet = ALPHABETS[alphabet]
        self.collate = CollateAFM(eval_mode=True, alphabet=alphabet)
        self.encoder = ArrowFlowMatchingEncoder(
            emb_dim, enc_num_layers, enc_heads, enc_filter_size, dropout
        )
        # Persistent, so the stop rule travels with the weights and never depends
        # on the RDKit a later reader happens to have installed.
        self.register_buffer("table", torch.as_tensor(local_table()))

    @property
    def device(self) -> torch.device:
        """The device the weights sit on."""
        return self.encoder.atom_embedding.weight.device

    def compile_encoder(self) -> None:
        """Compile the encoder in place, which leaves the parameter names untouched.

        Inductor with dynamic shapes, as FlowER uses, since the bucketed batch
        sampler feeds many distinct molecule sizes.  Called by the training and
        evaluation entry points; a few molecules are faster without it.
        """
        self.encoder.compile(dynamic=True)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    @staticmethod
    def source_matrices(batch: dict) -> torch.Tensor:
        """The reactant matrices as occupation numbers, with padding zeroed.

        The featurisation pads matrices with a sentinel float, which has to go
        before the matrix can be read as a configuration of the lattice gas.
        """
        src, lengths = batch["src"], batch["lengths"]
        n = src.shape[1]
        node_mask = _real(lengths, n)
        return src.masked_fill(~(node_mask[:, None] & node_mask[:, :, None]), 0.0).long()

    def move_log_probs(self, atom_ids, lengths, movable, state, source, step, atom_emb=None):
        """Masked log-probabilities over the moves admissible at ``state``, plus stop.

        ``movable`` is ``(B, N)``, True on the atoms a move may touch: the real
        atoms, less any a chemist rules out.
        """
        move_logits, stop_logit = self.encoder(
            atom_ids, lengths, state, source, step, atom_emb=atom_emb
        )
        return masked_log_probs(
            move_logits,
            stop_logit,
            move_mask(state, movable, self.alphabet),
            stop_mask(state, atom_ids, self.table),
        )

    def next_log_prob(self, batch: dict, taken: torch.Tensor) -> torch.Tensor:
        """Log-probability of the reference decision after the first ``taken`` moves of each path.

        The first ``taken`` moves of the reference path are applied to the
        reactant, and the network scores what the path does next: its next move,
        or the stop class when the path is complete.

        Parameters
        ----------
        batch : dict
            Collated on-device batch with the reference moves.
        taken : torch.Tensor
            ``(B,)`` number of moves already applied, at most the path length.

        Returns
        -------
        torch.Tensor
            ``(B,)`` log-probabilities.
        """
        source = self.source_matrices(batch)
        moves, counts = batch["moves"], batch["move_count"]
        b, n, _ = source.shape
        state = source.clone()
        positions = torch.arange(moves.shape[1], device=source.device)
        scatter_moves(state, moves[..., 0], moves[..., 1], moves[..., 2],
                      positions[None, :] < taken[:, None], self.alphabet)

        log_probs = self.move_log_probs(batch["atom_ids"], batch["lengths"], _real(batch["lengths"], n),
                                        state, source, taken.float())
        rows = torch.arange(b, device=source.device)
        chosen = moves[rows, taken.clamp(max=moves.shape[1] - 1)]
        move_index = (chosen[:, 0] * n + chosen[:, 1]) * n + chosen[:, 2]
        stop_index = torch.full_like(move_index, NUM_MOVES * n * n)
        return log_probs[rows, torch.where(taken < counts, move_index, stop_index)]

    @torch.no_grad()
    def reference_log_probs(self, batch: dict) -> torch.Tensor:
        """Log-probability of every decision along each step's reference trajectory.

        Parameters
        ----------
        batch : dict
            Collated on-device batch with the reference moves.

        Returns
        -------
        torch.Tensor
            ``(B, M + 1)`` log-probabilities of the moves and then the stop, for
            the longest path ``M`` of the batch, zero past a step's stop.
        """
        counts = batch["move_count"]
        return torch.stack([
            torch.where(k <= counts, self.next_log_prob(batch, counts.clamp(max=k)).float(), 0.0)
            for k in range(int(counts.max()) + 1)
        ], dim=1)

    # ------------------------------------------------------------------
    # Roll-out
    # ------------------------------------------------------------------

    @torch.no_grad()
    def rollout(self, atom_ids, lengths, source, width, first, forced, frozen, decode):
        """Roll out ``width`` move sequences per row and return their endpoints and paths.

        A row whose ``forced`` flag is set starts every one of its trajectories with
        the move ``first``, so that a chemist can fix one arrow and the model
        completes the mechanism from it.  No move touches an atom that ``frozen``
        marks, so that a chemist can rule out part of a molecule.

        Every hypothesis carries its own running matrix.  At each position the
        state is re-encoded and the hypothesis either stops -- which the mask
        allows only from a state the reconstruction accepts -- or applies one
        move.  A hypothesis that never stops within the budget falls back to the
        last state it *was* allowed to stop in, which starts as the reactant, so a
        representable candidate exists from the very first position and both
        guarantees hold whatever the budget.

        Returns
        -------
        state, score, step, path : torch.Tensor
            ``(B * width, N, N)`` endpoint matrices, their trajectory
            log-probabilities, how many moves each trajectory took, and the
            ``(B * width, max_moves, 3)`` moves themselves.  The move count is
            what a length-penalised ranking reads: a short trajectory sums fewer
            negative terms than a long one and outranks it for no reason beyond
            being short.
        """
        advance = DECODERS[decode]
        rows = atom_ids.shape[0] * width
        atom_ids = atom_ids.repeat_interleave(width, dim=0)
        lengths = lengths.repeat_interleave(width, dim=0)
        source = source.repeat_interleave(width, dim=0)
        first = first.repeat_interleave(width, dim=0)
        forced = forced.repeat_interleave(width, dim=0)
        movable = _real(lengths, source.shape[-1]) & ~frozen.repeat_interleave(width, dim=0)
        atom_emb = self.encoder.embed_atoms(atom_ids)

        state = source.clone()
        scatter_moves(state, first[:, 0], first[:, 1], first[:, 2], forced, self.alphabet)
        settled = source.clone()
        # Beam search grows one root into `width` continuations, so its duplicate
        # roots start unreachable and fill up as the first position is expanded;
        # independent chains all start live.
        score = torch.full((rows,), -math.inf if advance is _beam_step else 0.0, device=source.device)
        score[::width] = 0.0
        done = torch.zeros(rows, dtype=torch.bool, device=source.device)
        real = torch.isfinite(score)
        step = forced.float()
        n = source.shape[-1]
        # The moves themselves, so that a candidate can be read back as the arrows
        # that produced it.  A forced opening move is already part of the path.
        path = torch.zeros(rows, max(self.max_moves, 1), 3, dtype=torch.long, device=source.device)
        path[:, 0] = torch.where(forced[:, None], first, path[:, 0])
        slots = torch.arange(rows, device=source.device)

        for _ in range(self.max_moves):
            # Only the hypotheses still running are scored.  A finished one takes
            # no move under either decoder, so its head is left at a certain stop.
            active = ~done
            log_probs = torch.full((rows, NUM_MOVES * n * n + 1), -math.inf, device=source.device)
            log_probs[:, -1] = 0.0
            log_probs[active] = self.move_log_probs(atom_ids[active], lengths[active], movable[active],
                                                    state[active], source[active], step[active],
                                                    atom_emb=atom_emb[active])
            settled = torch.where((active & (log_probs[:, -1] > -math.inf))[:, None, None], state, settled)
            choice, score, parent = advance(log_probs, score, done, width)
            state, settled, done, step, path = (t[parent] for t in (state, settled, done, step, path))
            # A slot whose running score is not finite holds no trajectory at all:
            # a beam wider than the number of admissible continuations pads itself
            # out with `-inf` slots, and the class index that comes back with one
            # of those is an arbitrary masked class, not a move that may be taken.
            real = torch.isfinite(score)
            kind, rest = choice // (n * n), choice % (n * n)
            live = real & ~(done | (choice == NUM_MOVES * n * n))
            scatter_moves(state, kind, rest // n, rest % n, live, self.alphabet)
            position = step.long().clamp(max=path.shape[1] - 1)
            taken = torch.stack([kind, rest // n, rest % n], dim=-1)
            path[slots, position] = torch.where(live[:, None], taken, path[slots, position])
            step = step + live.float()
            done = ~live
            if bool(done.all()):
                break
        # Only a slot that stopped from a state it was allowed to stop in emits
        # that state; every other slot emits the last state at which it was.
        return torch.where((done & real)[:, None, None], state, settled), score, step, path

    @torch.no_grad()
    def generate(self, batch: dict, num_samples: int, decode: str = DECODE):
        """Roll out, then rebuild one mapped product per trajectory.

        A candidate's score is the exact log-probability of its trajectory, which
        is what lets this model rank by score as well as by frequency, and search
        with a beam as well as sample.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.  An optional ``forced`` flag per step makes
            every trajectory of that step start with the first of its ``moves``,
            and an optional ``(B, N)`` ``frozen`` mask rules out every move that
            touches a marked atom.
        num_samples : int
            Beams to search, or trajectories to draw.
        decode : str
            A key of :data:`DECODERS`.

        Returns
        -------
        candidates : list of list of (str, Score)
            Per step, ``num_samples`` ``(mapped_smiles_or_empty, score)`` pairs.
        paths : list of list of list of (int, int, int)
            The moves behind each candidate, as indices into the batch's atoms.
        """
        source = self.source_matrices(batch)
        lengths = batch["lengths"]
        b, n, _ = source.shape
        first = batch["moves"][:, 0].to(source.device)
        forced = batch.get("forced", torch.zeros(b, dtype=torch.bool)).to(source.device)
        frozen = batch.get("frozen", torch.zeros(b, n, dtype=torch.bool)).to(source.device)
        # The roll-out holds `chunk * num_samples` states and their O(N^2) attention
        # at once, so molecules are processed in groups small enough to bound it.
        chunk = max(1, _SAMPLE_BUDGET // (num_samples * n * n))
        matrices: list[list[np.ndarray]] = []
        scores: list[list[Score]] = []
        paths: list[list[list[tuple]]] = []
        for start in range(0, b, chunk):
            stop = min(start + chunk, b)
            state, score, moves, path = self.rollout(
                batch["atom_ids"][start:stop], lengths[start:stop], source[start:stop], num_samples,
                first[start:stop], forced[start:stop], frozen[start:stop], decode,
            )
            grid = state.cpu().numpy()
            values = score.float().cpu().numpy()
            taken = moves.long().cpu().numpy()
            walks = path.cpu().numpy()
            for row in range(stop - start):
                size = int(lengths[start + row].item())
                block = slice(row * num_samples, (row + 1) * num_samples)
                matrices.append([m[:size, :size] for m in grid[block]])
                # A trajectory of no moves still made one decision -- to stop at
                # once -- so the penalised length never reaches zero.
                scores.append(
                    [Score(float(v), int(t) + 1) for v, t in zip(values[block], taken[block])]
                )
                paths.append(
                    [[tuple(int(v) for v in move) for move in walk[:int(t)]]
                     for walk, t in zip(walks[block], taken[block])]
                )
        candidates = _emit(
            batch["reactant_mols"],
            source.cpu().numpy(),
            lengths,
            reconstruct(batch["reactant_mols"], matrices, scores, product_mapped_smiles_from_be),
        )
        return candidates, paths

    # ------------------------------------------------------------------
    # The prediction interface
    # ------------------------------------------------------------------

    def featurise(self, steps: list[tuple[str, str]]) -> dict:
        """Collate ``(reactant, product)`` mapped SMILES into an on-device batch."""
        batch = self.collate([(reactant, product, "0") for reactant, product in steps])
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

    @torch.no_grad()
    def predict_smiles(
        self,
        reactants: list[str],
        num_samples: int = 10,
        decode: str = DECODE,
        ranking: str = RANKING,
        length_penalty: float = LENGTH_PENALTY,
    ) -> list[list[tuple[str, float]]]:
        """Predict the products of one elementary step, ranked.

        Parameters
        ----------
        reactants : list of str
            Atom-mapped reactant SMILES, one per step.
        num_samples : int
            Beams to search, or trajectories to draw.
        decode : str
            ``"beam"`` to search for the highest-scoring candidates, ``"sample"``
            to draw them from the model's own distribution.
        ranking : str
            How the trajectories reaching one product combine into its ranking
            statistic: ``"marginal"``, ``"score"`` or ``"frequency"``.
        length_penalty : float
            Exponent of the GNMT length penalty the ``"marginal"`` rule applies.

        Returns
        -------
        list of list of (str, float)
            Per reactant, the distinct atom-mapped products and their scores,
            best first.  Every one of them parses and keeps the reactant's
            valence electrons, heavy atoms and protons.

        Examples
        --------
        >>> model.predict_smiles(["[CH3:1][CH2:2][Br:3].[OH-:4]"], num_samples=10)
        """
        batch = self.featurise([(reactant, reactant) for reactant in reactants])
        candidates, _ = self.generate(batch, num_samples, decode)
        return rank_mapped(candidates, ranking, length_penalty)

    @torch.no_grad()
    def predict_arrows(
        self,
        reactants: list[str],
        num_samples: int = 10,
        decode: str = DECODE,
        ranking: str = RANKING,
        length_penalty: float = LENGTH_PENALTY,
    ) -> list[list[dict]]:
        """Predict the products of one step, each with the curly arrows that made it.

        This is the model's own mechanism, read back in the notation a chemist
        draws: every arrow is a move of the alphabet, named by its type and by the
        atom map numbers of the two atoms it runs between.

        Parameters
        ----------
        reactants : list of str
            Atom-mapped reactant SMILES, one per step.
        num_samples, decode, ranking, length_penalty
            As in :meth:`predict_smiles`.

        Returns
        -------
        list of list of dict
            Per reactant, one entry per distinct product, best first, with keys
            ``"product"`` (the mapped SMILES), ``"score"``, and ``"arrows"``, the
            moves of its highest-scoring trajectory as
            ``(move_type, from_map_num, to_map_num)``.

        Examples
        --------
        >>> model.predict_arrows(["[CH3:1][CH2:2][Br:3].[OH-:4]"])[0][0]["arrows"]
        [('lone_to_bond', 4, 1), ('bond_to_lone', 1, 3)]
        """
        batch = self.featurise([(reactant, reactant) for reactant in reactants])
        candidates, paths = self.generate(batch, num_samples, decode)
        ranked = rank_mapped(candidates, ranking, length_penalty)
        out = []
        for group, walks, order in zip(candidates, paths, ranked):
            # The ranking merges the trajectories that reach one product, so the
            # arrows reported with it are those of its highest-scoring one.
            best: dict[str, tuple] = {}
            for (mapped, score), walk in zip(group, walks):
                key = canonical_match_smiles(mapped)
                if score.logp > best.get(key, ((), -math.inf))[1]:
                    best[key] = (walk, score.logp)
            out.append([
                {"product": mapped, "score": float(value),
                 # The featurisation indexes an atom by its map number less one
                 # (:func:`arrow_flow_matching.chem.atom_types_and_be`), so an
                 # arrow is read back in the map the caller wrote.
                 "arrows": [(MOVE_NAMES[kind], i + 1, j + 1)
                            for kind, i, j in best[canonical_match_smiles(mapped)][0]]}
                for mapped, value in order
            ])
        return out

    @torch.no_grad()
    def predict_pathway(
        self,
        reactant: str,
        max_steps: int = 10,
        num_samples: int = 10,
        decode: str = DECODE,
        ranking: str = RANKING,
    ) -> list[str]:
        """Run the mechanism forward, feeding each predicted product back in.

        The chain ends where the model predicts no change, which is how the data
        marks a pathway's terminus, or after ``max_steps`` steps.

        Parameters
        ----------
        reactant : str
            Atom-mapped SMILES of the initial state.
        max_steps : int
            Largest number of elementary steps to take.
        num_samples, decode, ranking
            As in :meth:`predict_smiles`; each step follows its top-ranked product.

        Returns
        -------
        list of str
            The mapped SMILES of each state after the initial one, in order.

        Examples
        --------
        >>> model.predict_pathway("[CH3:1][CH2:2][Br:3].[OH-:4]")
        """
        state, pathway = reactant, []
        for _ in range(max_steps):
            product = self.predict_smiles([state], num_samples, decode, ranking)[0][0][0]
            if canonical_match_smiles(product) == canonical_match_smiles(state):
                break
            pathway.append(product)
            state = product
        return pathway

    @torch.no_grad()
    def log_likelihood(self, steps: list[tuple[str, str]]) -> list[float]:
        """Score given steps: the log-probability of the trajectory that writes each.

        The bridge writes a step as one ordered chain of moves, and this is the
        exact log-probability the model gives that chain, stop included.  It is a
        lower bound on the probability of the product, which every ordering of the
        same moves also reaches.

        Parameters
        ----------
        steps : list of (str, str)
            Atom-mapped ``(reactant, product)`` pairs.

        Returns
        -------
        list of float
            One log-probability per step, ``-inf`` for a step whose electron
            redistribution this alphabet does not express.

        Examples
        --------
        >>> model.log_likelihood([("[CH3:1][Br:2].[OH-:3]", "[CH3:1][OH:3].[Br-:2]")])
        """
        batch = self.featurise(steps)
        total = self.reference_log_probs(batch).sum(1)
        return torch.where(batch["usable"], total, -math.inf).tolist()


def _emit(mols, reactant, lengths, candidates):
    """Replace any candidate the evaluation cannot read back with the reactant.

    Sector membership is decided atom by atom, and that is not quite the same
    predicate as "the evaluation can use this".  Aromaticity is perceived over a
    *ring*: a state whose atoms are each admissible can still be one whose rings
    RDKit marks aromatic and then cannot kekulise, and such a molecule has no
    consistent form at all -- ``Chem.Kekulize`` raises on it just as re-parsing
    does, so it cannot be written around either.  No per-atom table can see that
    coming, so the table alone cannot make the emission total.

    The test has to be the one the metric applies.  Rebuilding the matrix is not
    it: the reconstruction *succeeds* on these states and hands back a full
    aromatic SMILES, and only the canonicalisation that follows fails.  So the
    candidates are canonicalised here, and a slot that comes back empty falls back
    to the reactant -- a state the chain occupied, which reached the model as a
    parsed molecule and always rebuilds.  This is the same device the roll-out
    budget uses and not a repair: nothing is rounded, projected or patched.

    Parameters
    ----------
    mols : list
        Per-step reactant templates.
    reactant : np.ndarray
        ``(B, N, N)`` reactant matrices.
    lengths : torch.Tensor
        ``(B,)`` true atom counts.
    candidates : list of list of (str, float)
        Per step, the reconstructed ``(mapped_smiles, score)`` pairs.

    Returns
    -------
    list of list of (str, float)
        The same list with every unusable slot filled by the reactant.
    """
    usable = canonicalize([[smiles for smiles, _ in group] for group in candidates])
    broken = [i for i, group in enumerate(usable) if not all(group)]
    sizes = [int(lengths[i].item()) for i in broken]
    rebuilt = reconstruct(
        [mols[i] for i in broken],
        [[reactant[i, :size, :size]] for i, size in zip(broken, sizes)],
        [[Score(0.0, 1)] for _ in broken],
        product_mapped_smiles_from_be,
    )
    for i, group in zip(broken, rebuilt):
        fallback = group[0][0]
        candidates[i] = [
            (smiles if canon else fallback, score)
            for canon, (smiles, score) in zip(usable[i], candidates[i])
        ]
    return candidates
