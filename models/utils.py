"""Model-specific collate callables, shared neural blocks, and DataLoader helpers.

This module gathers the pieces shared across models so the package stays flat:

* the ``Collate*`` featurisation callables and DataLoader throughput helpers
  (originally this file);
* the transformer building blocks — positional encoding, token embedding, the
  KV-cached SMILES decoder and beam search — used by the Molecular Transformer
  and Graph2SMILES (formerly ``models/layers.py``);
* the MechSMILES language-model base class and its atom-level vocabulary, shared
  by MechT5 and MechLLaMa (formerly ``models/mech_common.py``).

Each ``Collate*`` class is a Hydra-instantiatable callable configured via the
per-model ``.yaml`` files.  All collate classes are **stateless** — they carry no
vocabulary and no epoch-level mutable state.

Every collate is split into two phases:

* :meth:`_Collate.featurize` runs the expensive, deterministic per-step RDKit
  work (BE matrices, graph featurisation, electron paths, move strings) and
  returns a small, picklable record.  Because a step's featurisation never
  changes, :class:`data.FeaturizedDataset` computes it **once** and caches it to
  disk, so the 30-epoch training loop pays the RDKit cost a single time instead
  of re-parsing every molecule every epoch.  The records store BE matrices in
  the ``O(N)`` sparse form (:func:`chem.be_to_sparse`) rather than the dense
  ``O(N²)`` matrices, keeping the cache small enough to fit on disk and in host
  RAM.
* :meth:`_Collate.collate` runs the cheap per-batch work (densify, pad, stack
  into tensors).  This is all the DataLoader workers do once the cache is warm —
  no RDKit, so the workers no longer leak the arena memory that previously forced
  per-epoch respawns.

``__call__`` composes the two for the (uncached) test loader, additionally
emitting the eval-only RDKit fields consumed by ``predict``/``test_step``.
"""

from __future__ import annotations

import abc
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from chem import (
    MATRIX_PAD,
    apply_changes,
    atom_types_and_be,
    be_matrix_from_smiles,
    be_to_sparse,
    canonical_match_smiles,
    electro_orient_path,
    electron_arrows,
    encode_moves,
    extract_changes,
    featurize_be,
    featurize_mol,
    graph_distance,
    graph_mol,
    mol_from_mapped_smiles,
    pad_stack,
    pad_stack_matrix,
    parse_moves,
    product_mapped_smiles_from_be,
    represent,
    spectator_mask,
    sparse_to_be,
    tokenize_smiles,
)
from models.base import BaseMechModel, Score
from models.recon import MappedCandidates, reconstruct

_STOP = -1
_DELTA_RANGE = 2  # bond-order changes span [-2, +2]


# ---------------------------------------------------------------------------
# DataLoader throughput helpers
# ---------------------------------------------------------------------------

def _loader_kwargs(num_workers: int) -> dict:
    """Return DataLoader kwargs that keep the GPU fed from the warm cache.

    With the featurisation cache in place the workers run only cheap NumPy
    densify/pad/stack — no RDKit — so they no longer accumulate the RDKit/NumPy
    arena memory that previously forced ``persistent_workers=False`` (respawning
    every epoch to return leaked arenas to the OS).  Workers are now kept alive
    across epochs (no respawn stall) and prefetch four batches each to hide the
    host→GPU copy.  ``pin_memory`` enables async copies.  When ``num_workers ==
    0`` the worker-only flags are invalid and are omitted.

    Parameters
    ----------
    num_workers : int
        Number of DataLoader worker processes.

    Returns
    -------
    dict
        Keyword arguments to pass to ``torch.utils.data.DataLoader``.
    """
    if int(num_workers) > 0:
        return {
            "num_workers": int(num_workers),
            "persistent_workers": True,
            "prefetch_factor": 4,
            "pin_memory": torch.cuda.is_available(),
        }
    return {
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
    }


# ---------------------------------------------------------------------------
# Shared padding helper (also imported by vocab model methods)
# ---------------------------------------------------------------------------

def _pad(sequences: list[list[int]], pad_id: int) -> torch.Tensor:
    """Right-pad integer-id sequences into a ``(B, L_max)`` long tensor."""
    length = max(len(s) for s in sequences)
    return torch.tensor(
        [s + [pad_id] * (length - len(s)) for s in sequences], dtype=torch.long
    )


def _bond_order(be: np.ndarray) -> np.ndarray:
    """Bond-order adjacency = the BE off-diagonal (Kekulized ⇒ integer orders)."""
    bo = be.astype(np.float32)
    np.fill_diagonal(bo, 0.0)
    return bo


# ---------------------------------------------------------------------------
# Collate callables — all stateless, Hydra-instantiatable via _target_
# ---------------------------------------------------------------------------

class _Collate:
    """Base for all model collates: featurize/collate split + eval-only fields.

    Parameters
    ----------
    eval_mode : bool
        When True, ``__call__`` also emits the fields consumed only by
        ``predict`` / ``test_step`` — canonical product SMILES plus, for the
        matrix/graph models, the RDKit reactant templates and BE matrices.  These
        are pure waste during training/validation (which run only
        ``training_loss``) and the ``Chem.Mol`` templates must be pickled across
        the worker→main IPC boundary, so the train/val loaders build an
        ``eval_mode=False`` instance and feed it precomputed records via
        :meth:`collate`.  The test loader uses ``__call__`` directly.  Default
        ``True`` keeps a bare ``Collate*()`` fully featured.
    """

    #: Whether the collate represents hydrogens explicitly.  Declared here so the
    #: cache tag can read it off any collate without probing for the attribute;
    #: only Graph2SMILES overrides it.
    explicit_h = False

    def __init__(self, eval_mode: bool = True):
        self.eval_mode = eval_mode

    def featurize(self, step: tuple[str, str, str]) -> dict:
        """Compute one step's cacheable record (per-step RDKit work).

        Subclasses override and call :meth:`_record` for the string passthrough.
        """
        raise NotImplementedError

    def collate(self, records: list[dict]) -> dict:
        """Stack precomputed records into an on-device-ready batch (cheap)."""
        raise NotImplementedError

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        """Featurize, collate, and (in eval mode) add the prediction-only fields."""
        records = [self.featurize(step) for step in steps]
        batch = self.collate(records)
        if self.eval_mode:
            batch.update(self._eval_extras(records))
        return batch

    def collate_with_extras(self, records: list[dict]) -> dict:
        """Collate cached records and attach the prediction-only eval fields.

        Used by the validation loader so the base model can run ``predict`` on a
        few batches to report validation Top-1 / validity, while the training
        loader still uses the lean :meth:`collate` (no RDKit-template pickling).
        """
        batch = self.collate(records)
        batch.update(self._eval_extras(records))
        return batch

    @staticmethod
    def _record(step: tuple[str, str, str]) -> dict:
        """Start a record with the string passthrough common to every model."""
        reactant, product, seq_idx = step
        return {"reactant": reactant, "product": product, "seq_idx": seq_idx}

    @staticmethod
    def _strings(records: list[dict]) -> dict:
        """Common string passthrough read back out of the records."""
        return {
            "reactants": [r["reactant"] for r in records],
            "products": [r["product"] for r in records],
            "seq_idxs": [r["seq_idx"] for r in records],
        }

    def _eval_extras(self, records: list[dict]) -> dict:
        """Prediction-only fields; subclasses extend with reactant templates."""
        return {"canonical_products": [canonical_match_smiles(r["product"]) for r in records]}


class _MolEvalMixin:
    """Adds the RDKit reactant template + BE matrix the matrix/graph predicts need."""

    def _eval_extras(self, records: list[dict]) -> dict:
        extras = super()._eval_extras(records)
        extras["reactant_mols"] = [mol_from_mapped_smiles(r["reactant"]) for r in records]
        extras["reactant_be"] = [sparse_to_be(r["n"], *r["rbe"]) for r in records]
        return extras


class CollateFlower(_MolEvalMixin, _Collate):
    """Featurize a FlowER batch into bond-electron-matrix tensors."""

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        atom_index, be = atom_types_and_be(mol_from_mapped_smiles(reactant))
        pbe = be if reactant == product else be_matrix_from_smiles(product)
        record = self._record(step)
        record.update(
            atom_index=atom_index.astype(np.int16),
            n=len(be),
            rbe=be_to_sparse(be),
            tgt=be_to_sparse(pbe),
        )
        return record

    def collate(self, records: list[dict]) -> dict:
        src = [sparse_to_be(r["n"], *r["rbe"]) for r in records]
        tgt = [sparse_to_be(r["n"], *r["tgt"]) for r in records]
        out = self._strings(records)
        out.update(
            atom_ids=torch.as_tensor(
                pad_stack([r["atom_index"][:, None] for r in records])[:, :, 0], dtype=torch.long
            ),
            src=torch.as_tensor(pad_stack_matrix(src, MATRIX_PAD), dtype=torch.float),
            tgt=torch.as_tensor(pad_stack_matrix(tgt, MATRIX_PAD), dtype=torch.float),
            lengths=torch.as_tensor([r["n"] for r in records], dtype=torch.long),
        )
        return out


class CollateElectro(_MolEvalMixin, _Collate):
    """Featurize an Electro batch with graph tensors and electron-path targets."""

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        atom_index, atom_scalars, rbe = featurize_be(mol_from_mapped_smiles(reactant))
        if reactant == product:
            path = [_STOP]
        else:
            # Faithful ELECTRO action path (chem.electro_orient_path): a single
            # alternating chain that always *starts with a remove*, with a leading
            # self-bond (path[0] == path[1]) prepended for lone-pair-initiated
            # flows so the fixed remove/add parity reconstructs the product exactly.
            oriented = electro_orient_path(rbe, be_matrix_from_smiles(product))
            path = (oriented + [_STOP]) if oriented is not None else [_STOP]
        # Reagent (spectator) molecules of the step: the fragments carrying no path
        # atom.  Their pooled embedding is ELECTRO's g^reagent(M_e) context (Eq 1).
        chain_atoms = [a for a in path if a != _STOP]
        reagent = spectator_mask(_bond_order(rbe), chain_atoms)
        record = self._record(step)
        record.update(
            atom_index=atom_index.astype(np.int16),
            atom_scalars=atom_scalars,
            n=len(atom_index),
            rbe=be_to_sparse(rbe),
            path=path,
            reagent=reagent,
        )
        return record

    @staticmethod
    def trainable(record: dict) -> bool:
        """Keep identity steps and steps with a linear-electron-flow chain.

        ELECTRO is trained on the LEF subset of its dataset (Bradshaw et al.
        filter non-LEF reactions out); a non-LEF step's ``path`` collapses to a
        bare STOP, which would wrongly teach the continuation head to terminate
        reactive inputs immediately.
        """
        return record["reactant"] == record["product"] or len(record["path"]) > 1

    def collate(self, records: list[dict]) -> dict:
        bond_order = [_bond_order(sparse_to_be(r["n"], *r["rbe"])) for r in records]
        paths = [r["path"] for r in records]
        max_path = max(len(p) for p in paths)
        path_arr = np.full((len(paths), max_path), _STOP, dtype=np.int64)
        for k, p in enumerate(paths):
            path_arr[k, : len(p)] = p
        out = self._strings(records)
        out.update(
            atom_index=torch.as_tensor(
                pad_stack([r["atom_index"][:, None] for r in records])[:, :, 0], dtype=torch.long
            ),
            atom_scalars=torch.as_tensor(pad_stack([r["atom_scalars"] for r in records]), dtype=torch.float),
            bond_order=torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            lengths=torch.as_tensor([r["n"] for r in records], dtype=torch.long),
            path=torch.as_tensor(path_arr, dtype=torch.long),
            path_len=torch.as_tensor([len(p) for p in paths], dtype=torch.long),
            reagent_mask=torch.as_tensor(
                pad_stack([r["reagent"][:, None] for r in records])[:, :, 0], dtype=torch.float
            ),
        )
        return out


class CollateReactron(_MolEvalMixin, _Collate):
    """Featurize a Reactron batch with graph tensors and BE-change targets."""

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        atom_index, atom_scalars, rbe = featurize_be(mol_from_mapped_smiles(reactant))
        pbe = rbe if reactant == product else be_matrix_from_smiles(product)
        record = self._record(step)
        record.update(
            atom_index=atom_index.astype(np.int16),
            atom_scalars=atom_scalars,
            n=len(atom_index),
            rbe=be_to_sparse(rbe),
            pbe=be_to_sparse(pbe),
        )
        return record

    def collate(self, records: list[dict]) -> dict:
        atom_index, atom_scalars, bond_order, dist, lengths = [], [], [], [], []
        bond_delta, lone_delta, source, sink = [], [], [], []
        for r in records:
            rbe = sparse_to_be(r["n"], *r["rbe"])
            pbe = sparse_to_be(r["n"], *r["pbe"])
            bo = _bond_order(rbe)
            atom_index.append(r["atom_index"])
            atom_scalars.append(r["atom_scalars"])
            bond_order.append(bo)
            dist.append(graph_distance(bo))
            lengths.append(r["n"])
            delta = pbe - rbe
            bd = np.rint(delta + delta.T).astype(np.int64)
            # Diagonal stores lone-pair *electrons* (matching apply_changes), so the
            # target is the electron change — not divided by 2.
            ld = np.rint(np.diagonal(delta)).astype(np.int64)
            bond_delta.append(np.clip(bd, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            lone_delta.append(np.clip(ld, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            source.append(((bd < 0).any(axis=1) | (ld < 0)).astype(np.float32))
            sink.append(((bd > 0).any(axis=1) | (ld > 0)).astype(np.float32))
        out = self._strings(records)
        out.update(
            atom_index=torch.as_tensor(
                pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long
            ),
            atom_scalars=torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            bond_order=torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            dist=torch.as_tensor(pad_stack_matrix(dist), dtype=torch.long),
            lengths=torch.as_tensor(lengths, dtype=torch.long),
            bond_delta=torch.as_tensor(
                pad_stack_matrix(bond_delta, _DELTA_RANGE), dtype=torch.long
            ),
            lone_delta=torch.as_tensor(
                pad_stack([d[:, None] for d in lone_delta], _DELTA_RANGE)[:, :, 0],
                dtype=torch.long,
            ),
            source=torch.as_tensor(
                pad_stack([s[:, None] for s in source])[:, :, 0], dtype=torch.float
            ),
            sink=torch.as_tensor(
                pad_stack([s[:, None] for s in sink])[:, :, 0], dtype=torch.float
            ),
        )
        return out


class CollateReactronFaithful(_MolEvalMixin, _Collate):
    """Featurize a faithful-Reactron batch: graph tensors + typed-arrow sequence.

    Unlike :class:`CollateReactron` (dense BE-delta targets for the baseline), this
    emits the step's ordered typed electron-pair arrows
    (:func:`chem.electron_arrows`, ``(src_i, src_j, dst_i, dst_j)`` with atom
    vertices ``(a, a)`` and bond vertices ``(u, v)``) so the model can be trained
    on the paper's single-arrow, ``k**2 + 1`` prediction over pooled atom *and*
    bond vertices with a per-arrow sequential roll-out.  A terminating step has an
    empty arrow list (predict null); an unrepresentable or overlong step also
    collapses to an empty list and is dropped from training by :meth:`trainable`.
    """

    #: Steps needing more arrows than this are treated as unrepresentable
    #: (99.98% of representable steps decompose into at most 12 arrows).
    max_train_arrows = 12

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        atom_index, atom_scalars, rbe = featurize_be(mol_from_mapped_smiles(reactant))
        arrows = [] if reactant == product else (electron_arrows(rbe, be_matrix_from_smiles(product)) or [])
        if len(arrows) > self.max_train_arrows:
            arrows = []
        record = self._record(step)
        record.update(
            atom_index=atom_index.astype(np.int16),
            atom_scalars=atom_scalars,
            n=len(atom_index),
            rbe=be_to_sparse(rbe),
            arrows=np.array(arrows, dtype=np.int64).reshape(-1, 4),
        )
        return record

    @staticmethod
    def trainable(record: dict) -> bool:
        """Keep identity steps and steps with a verified arrow decomposition."""
        return record["reactant"] == record["product"] or record["arrows"].shape[0] > 0

    def collate(self, records: list[dict]) -> dict:
        bond_order, dist = [], []
        for r in records:
            bo = _bond_order(sparse_to_be(r["n"], *r["rbe"]))
            bond_order.append(bo)
            dist.append(graph_distance(bo))
        arrows = [r["arrows"] for r in records]
        max_arrows = max((a.shape[0] for a in arrows), default=0)
        arrow_arr = np.full((len(records), max_arrows, 4), _STOP, dtype=np.int64)
        for k, a in enumerate(arrows):
            arrow_arr[k, : a.shape[0]] = a
        out = self._strings(records)
        out.update(
            atom_index=torch.as_tensor(
                pad_stack([r["atom_index"][:, None] for r in records])[:, :, 0], dtype=torch.long
            ),
            atom_scalars=torch.as_tensor(pad_stack([r["atom_scalars"] for r in records]), dtype=torch.float),
            bond_order=torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            dist=torch.as_tensor(pad_stack_matrix(dist), dtype=torch.long),
            lengths=torch.as_tensor([r["n"] for r in records], dtype=torch.long),
            arrows=torch.as_tensor(arrow_arr, dtype=torch.long),
            arrow_count=torch.as_tensor([a.shape[0] for a in arrows], dtype=torch.long),
        )
        return out


class CollateGraph2SMILES(_Collate):
    """Featurize a Graph2SMILES batch: graph encoder tensors + target strings.

    Parameters
    ----------
    explicit_h : bool
        Use Kekulé + explicit-hydrogen representation.
    eval_mode : bool
        See :class:`_Collate`.
    """

    def __init__(self, explicit_h: bool = False, eval_mode: bool = True):
        super().__init__(eval_mode=eval_mode)
        self.explicit_h = explicit_h

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        atom_index, atom_scalars, bond_order = featurize_mol(graph_mol(reactant, self.explicit_h))
        record = self._record(step)
        record.update(
            atom_index=atom_index.astype(np.int16),
            atom_scalars=atom_scalars,
            n=len(atom_index),
            bond_order=be_to_sparse(bond_order),
            repr_product=represent(product, self.explicit_h),
        )
        return record

    def collate(self, records: list[dict]) -> dict:
        bond_order = [sparse_to_be(r["n"], *r["bond_order"]) for r in records]
        out = self._strings(records)
        out.update(
            atom_index=torch.as_tensor(
                pad_stack([r["atom_index"][:, None] for r in records])[:, :, 0], dtype=torch.long
            ),
            atom_scalars=torch.as_tensor(pad_stack([r["atom_scalars"] for r in records]), dtype=torch.float),
            bond_order=torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            lengths=torch.as_tensor([r["n"] for r in records], dtype=torch.long),
            repr_products=[r["repr_product"] for r in records],
        )
        return out


class CollateMolecularTransformer(_Collate):
    """Collate for MolecularTransformer: precomputes the map-free SMILES strings."""

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        record = self._record(step)
        record.update(repr_reactant=represent(reactant), repr_product=represent(product))
        return record

    def collate(self, records: list[dict]) -> dict:
        out = self._strings(records)
        out["repr_reactants"] = [r["repr_reactant"] for r in records]
        out["repr_products"] = [r["repr_product"] for r in records]
        return out


class CollateMechLM(_Collate):
    """Collate for MechSMILES LM models (T5 / LLaMa).

    Computes electron-move strings from RDKit (expensive, cached per step).
    Atom-level tokenisation is deferred to the model's ``training_loss`` method,
    keeping this collate stateless (no vocabulary required).
    """

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        # Parse the reactant BE once; a terminating step (r == p) reuses it as the
        # product BE instead of re-parsing the same SMILES.
        rbe = be_matrix_from_smiles(reactant)
        pbe = rbe if reactant == product else be_matrix_from_smiles(product)
        record = self._record(step)
        record["move_string"] = encode_moves(extract_changes(rbe, pbe))
        return record

    def collate(self, records: list[dict]) -> dict:
        out = self._strings(records)
        out["move_strings"] = [r["move_string"] for r in records]
        # Tokenise the reactant SMILES here (in the DataLoader workers) rather than
        # in the model's training_loss on the main process: the regex tokenizer ran
        # synchronously before every forward, stalling the GPU.  Running it in the
        # collate overlaps it with GPU compute via the workers' prefetch.  The split
        # is vocabulary-free, so the model only does cheap stoi lookups.
        out["reactant_tokens"] = [tokenize_smiles(r["reactant"]) for r in records]
        return out


# ===========================================================================
# Shared neural building blocks (formerly models/layers.py)
#
# Positional encoding, token embedding, KV-cached SMILES decoder and beam
# search, shared by the Molecular Transformer and Graph2SMILES decoders.
# ===========================================================================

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
    sampling: bool = False,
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
    sampling : bool
        Draw each sequence independently from the model's next-token distribution
        instead of searching for the best ones.  The two decoders share everything
        but the per-position selection: search pools the ``beam * vocab``
        continuations and keeps the ``beam`` best, so the rows compete for slots
        and carry a common history, whereas sampling advances every row by one
        multinomial draw of its own, so the rows are independent chains.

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
    # Beam search starts from a single live hypothesis per input, the others dead
    # until the first expansion splits them; independent chains all start live.
    dead = 0.0 if sampling else float("-inf")
    scores = torch.full((b, beam), dead, device=device)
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
        if sampling:
            # Each row advances by one draw from its own distribution, so no row
            # inherits another's history and the parent permutation is the identity.
            token_idx = torch.multinomial(logp.exp(), 1).view(a, beam)
            scores = scores + logp.gather(1, token_idx.view(-1, 1)).view(-1)
            beam_idx = torch.arange(beam, device=device).expand(a, beam)
        else:
            cand = (scores.unsqueeze(-1) + logp).view(a, beam * logp.size(-1))
            top_scores, top_idx = cand.topk(beam, dim=-1)
            token_idx = top_idx % logp.size(-1)
            beam_idx = top_idx // logp.size(-1)
            scores = top_scores.view(-1)
        flat = (torch.arange(a, device=device).unsqueeze(1) * beam + beam_idx).view(-1)

        # Reorder token history and KV cache by surviving-beam parent on the GPU.
        seqs = torch.cat([seqs[flat], token_idx.view(-1, 1)], dim=1)
        for entry in cache:
            entry["self_k"] = entry["self_k"][flat]
            entry["self_v"] = entry["self_v"][flat]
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


# ===========================================================================
# MechSMILES language-model machinery (formerly models/mech_common.py)
#
# Both MechLM architectures (T5 encoder-decoder and LLaMa decoder) share
# input/target construction, tokenization and decoding; each model file only
# declares the HuggingFace backbone.
# ===========================================================================

_VOCAB_SAMPLE = 20000  #: Number of steps scanned to build the token vocab.
_MECH_EVAL_CHUNK = 32  #: Reactants per generate() call; limits beam×batch KV-cache memory.


class MechVocab:
    """Atom-level vocabulary for mapped SMILES reactants and move strings.

    Reactants are split with the Schwaller SMILES tokenizer
    (:func:`chem.tokenize_smiles`), so a whole mapped atom such as ``[C:39]`` is a
    single token instead of seven characters; this shortens reactant sequences
    ~3.3× (measured), which cuts the per-step encode cost and — for the eager-
    attention T5 whose memory grows with ``L²`` — collapses the attention
    footprint enough to drop gradient checkpointing.  Move strings are whitespace-
    tokenised (``B 12 40 -1`` → four tokens) and reproduced verbatim by
    :meth:`decode_moves`, so :func:`chem.parse_moves` inverts them unchanged.

    Parameters
    ----------
    tokens : list of str
        Sorted unique content tokens.
    """

    PAD, BOS, EOS, SEP = "<pad>", "<bos>", "<eos>", "<sep>"

    def __init__(self, tokens: list[str]):
        self.itos = [self.PAD, self.BOS, self.EOS, self.SEP, *tokens]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.sep_id = 0, 1, 2, 3

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def from_steps(cls, reactants, move_strings) -> "MechVocab":
        """Build a vocabulary from reactant SMILES and move strings."""
        tokens: set[str] = set()
        for reactant in reactants:
            tokens.update(tokenize_smiles(reactant))
        for moves in move_strings:
            tokens.update(moves.split())
        return cls(sorted(tokens))

    def encode_tokens(self, tokens: list[str]) -> list[int]:
        """Map pre-split atom-level tokens to ids (no special tokens)."""
        return [self.stoi[t] for t in tokens if t in self.stoi]

    def encode_smiles(self, smiles: str) -> list[int]:
        """Encode a reactant SMILES to atom-level token ids (no special tokens)."""
        return self.encode_tokens(tokenize_smiles(smiles))

    def encode_moves(self, moves: str) -> list[int]:
        """Encode a move string to token ids (no special tokens)."""
        return [self.stoi[t] for t in moves.split() if t in self.stoi]

    def decode_moves(self, ids: list[int]) -> str:
        """Decode ids back to a space-joined move string, dropping special tokens.

        Parameters
        ----------
        ids : list of int
            Token ids.

        Returns
        -------
        str
            Decoded move string (whitespace-separated tokens).
        """
        specials = {self.pad_id, self.bos_id, self.eos_id, self.sep_id}
        return " ".join(self.itos[i] for i in ids if i not in specials)


class MechLM(MappedCandidates, BaseMechModel):
    """Base class for the MechSMILES sequence models.

    Subclasses implement :meth:`_init_hf` to create the HuggingFace backbone
    once the vocabulary size is known.

    Parameters
    ----------
    is_decoder_only : bool
        ``True`` for the LLaMa decoder, ``False`` for the T5 encoder-decoder.
    max_new_tokens : int
        Maximum number of move-string tokens to generate.
    """

    is_decoder_only: bool = False
    #: Hard cap on atom-level token sequence length. With the atom-level
    #: tokenizer the longest reactant is ~1600 tokens, so this cap effectively
    #: never truncates while still bounding the O(L) (Llama/SDPA) or O(L²)
    #: (T5/eager) attention cost of any outlier batch.
    max_seq_len: int = 2048

    def __init__(self, max_new_tokens: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.max_new_tokens = max_new_tokens
        self.vocab: MechVocab | None = None
        self.model = None

    @abc.abstractmethod
    def _init_hf(self, vocab_size: int) -> None:
        """Create ``self.model`` (a HuggingFace model) for the given vocab size."""

    def build_vocab(self, steps: list[tuple[str, str, str]]) -> None:
        sample = steps[:_VOCAB_SAMPLE]
        reactants, move_strings = [], []
        for reactant, product, _ in sample:
            reactants.append(reactant)
            rbe = be_matrix_from_smiles(reactant)
            pbe = rbe if reactant == product else be_matrix_from_smiles(product)
            move_strings.append(encode_moves(extract_changes(rbe, pbe)))
        self.vocab = MechVocab.from_steps(reactants, move_strings)
        self._init_hf(len(self.vocab))

    def extra_state(self) -> dict:
        return {"vocab_itos": self.vocab.itos}

    def load_extra_state(self, state: dict) -> None:
        """Reconstruct the HuggingFace backbone with the saved vocabulary size.

        Parameters
        ----------
        state : dict
            State dict from :meth:`extra_state`.
        """
        self.vocab = MechVocab(state["vocab_itos"][4:])
        self._init_hf(len(self.vocab))

    def training_loss(self, batch: dict) -> torch.Tensor:
        sources = [self.vocab.encode_tokens(t) for t in batch["reactant_tokens"]]
        targets = [self.vocab.encode_moves(ms) for ms in batch["move_strings"]]
        limit = self.max_seq_len
        if self.is_decoder_only:
            # Truncate the reactant *source*, never the target: a reactant longer
            # than ``max_seq_len`` would otherwise push the whole target out of the
            # right-truncated window, leaving an all-``-100`` label row whose
            # cross-entropy is NaN. The bucket sampler groups the longest reactants
            # into the same batch, so such rows fill entire batches and the NaN
            # propagates to every weight.
            tgts = [tgt[: limit - 3] for tgt in targets]
            srcs = [src[: limit - len(tgt) - 3] for src, tgt in zip(sources, tgts)]
            seqs = [
                [self.vocab.bos_id, *src, self.vocab.sep_id, *tgt, self.vocab.eos_id]
                for src, tgt in zip(srcs, tgts)
            ]
            prompt_lens = [len(src) + 2 for src in srcs]
            input_ids = _pad(seqs, self.vocab.pad_id).to(self.device)
            labels = input_ids.clone()
            for k, plen in enumerate(prompt_lens):
                labels[k, :plen] = -100
            labels[input_ids == self.vocab.pad_id] = -100
        else:
            input_ids = _pad(
                [[*src[: limit - 1], self.vocab.eos_id] for src in sources], self.vocab.pad_id
            ).to(self.device)
            labels = _pad(
                [[*tgt[: limit - 1], self.vocab.eos_id] for tgt in targets], self.vocab.pad_id
            ).to(self.device)
            labels[labels == self.vocab.pad_id] = -100
        attention_mask = (input_ids != self.vocab.pad_id).long()
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        ).loss

    @torch.no_grad()
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Generate MechSMILES move strings, then apply the electron changes.

        Under ``decode="beam"`` the move strings are the ``num_samples`` best
        sequences found by beam search; under ``decode="sample"`` they are
        independent multinomial draws from the model's own next-token
        distribution.  Either way a sequence carries its real log-probability and
        the number of tokens that log-probability sums over, so the ranking rule
        is free to use the score, to count duplicates instead, or to normalise the
        score by its length.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Beam width / number of sampled sequences.

        Returns
        -------
        list of list of (str, Score)
            Per step, the ``(mapped_smiles_or_empty, score)`` candidates.
        """
        sampling = self.hparams.decode == "sample"
        reactants = batch["reactants"]
        results: list[list[tuple[str, Score]]] = []
        for start in range(0, len(reactants), _MECH_EVAL_CHUNK):
            chunk = reactants[start : start + _MECH_EVAL_CHUNK]
            input_ids, attention_mask, prompt_width = self._generation_inputs(chunk)
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                # Sampling draws each sequence independently (num_beams=1); beam
                # search has them compete for the num_samples best.
                do_sample=sampling,
                num_beams=1 if sampling else num_samples,
                num_return_sequences=num_samples,
                max_new_tokens=self.max_new_tokens,
                # Stop each beam group once ``num_beams`` finished hypotheses
                # exist instead of always running to ``max_new_tokens``: move
                # strings terminate early (EOS), so the default heuristic
                # (``early_stopping=False``) wastes most of the decode budget
                # padding already-complete beams.
                early_stopping=True,
                # KV-cache is the default but gradient_checkpointing_enable left
                # the warning path in play; make the fast decode path explicit.
                use_cache=True,
                pad_token_id=self.vocab.pad_id,
                eos_token_id=self.vocab.eos_id,
                # Both decoders return the per-token transition scores, from which
                # a real sequence log-probability follows.  Without them a sampled
                # sequence carries no score at all -- HuggingFace returns sampled
                # sequences unordered, so even a rank proxy would be meaningless.
                output_scores=True,
                return_dict_in_generate=True,
            )
            # Only beam search reorders hypotheses across steps, so only it has
            # beam indices to trace a sequence's score back through.
            transitions = self.model.compute_transition_scores(
                generated.sequences,
                generated.scores,
                None if sampling else generated.beam_indices,
                normalize_logits=sampling,
            )
            # Padding positions score -inf; they contribute nothing to the sum, and
            # counting the positions that are not padding is the sequence's real
            # length -- the number of terms the log-probability below sums.
            token_count = torch.isfinite(transitions).sum(-1).clamp(min=1)
            sequence_logp = torch.nan_to_num(transitions, neginf=0.0).sum(-1)
            sequence_logp = sequence_logp.view(len(chunk), num_samples)
            token_count = token_count.view(len(chunk), num_samples)
            generated = generated.sequences.view(len(chunk), num_samples, -1)
            chunk_mols, chunk_matrices, chunk_scores = [], [], []
            for bi, reactant in enumerate(chunk):
                reactant_mol = mol_from_mapped_smiles(reactant)
                reactant_be = be_matrix_from_smiles(reactant)
                size = reactant_be.shape[0]
                matrices, scores = [], []
                for k in range(num_samples):
                    ids = generated[bi, k].tolist()[prompt_width:]
                    changes = parse_moves(self.vocab.decode_moves(ids))
                    # Generated move strings can name atom indices outside the
                    # reactant; keep only valid (non-negative, in-range) atoms so
                    # apply_changes never indexes the BE matrix out of bounds.
                    changes.bonds = [(i, j, d) for i, j, d in changes.bonds if 0 <= i < size and 0 <= j < size]
                    changes.lone = [(i, d) for i, d in changes.lone if 0 <= i < size]
                    matrices.append(apply_changes(reactant_be, changes))
                    scores.append(
                        Score(float(sequence_logp[bi, k]), int(token_count[bi, k]))
                    )
                chunk_mols.append(reactant_mol)
                chunk_matrices.append(matrices)
                chunk_scores.append(scores)
            results.extend(
                reconstruct(
                    chunk_mols, chunk_matrices, chunk_scores, product_mapped_smiles_from_be
                )
            )
        return results

    def _generation_inputs(
        self, reactants: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        sources = [self.vocab.encode_smiles(r) for r in reactants]
        device = next(self.model.parameters()).device
        limit = self.max_seq_len
        if self.is_decoder_only:
            # Mirror training truncation: bos + src + sep + (<=max_new_tokens
            # generated) must stay within the trained window. Feeding the full
            # ~4000-char reactant runs the prompt past the trained positions
            # (RoPE degrades, the "exceeded max length" warning fires) and pays a
            # quadratic prefill on tokens the model never saw during training.
            sources = [src[: limit - self.max_new_tokens - 2] for src in sources]
            prompts = [[self.vocab.bos_id, *src, self.vocab.sep_id] for src in sources]
            width = max(len(p) for p in prompts)
            input_ids = torch.tensor(
                [[self.vocab.pad_id] * (width - len(p)) + p for p in prompts],
                dtype=torch.long,
                device=device,
            )
            attention_mask = (input_ids != self.vocab.pad_id).long()
            return input_ids, attention_mask, width
        # Mirror training truncation of the encoder source (src[: limit - 1] +
        # eos): the full reactant would otherwise drive an oversized O(L²) eager
        # encoder pass on tokens the model never saw at train time.
        sources = [src[: limit - 1] for src in sources]
        width_src = max(len(src) for src in sources)
        input_ids = torch.tensor(
            [
                [*src, self.vocab.eos_id] + [self.vocab.pad_id] * (width_src - len(src))
                for src in sources
            ],
            dtype=torch.long,
            device=device,
        )
        attention_mask = (input_ids != self.vocab.pad_id).long()
        return input_ids, attention_mask, 0
