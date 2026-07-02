"""Model-specific collate callables and DataLoader throughput utilities.

Each ``Collate*`` class is a Hydra-instantiatable callable configured via
``configs/collate/<model>.yaml``.  All collate classes are **stateless** — they
carry no vocabulary and no epoch-level mutable state.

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

import numpy as np
import torch

from chem import (
    MATRIX_PAD,
    atom_types_and_be,
    be_matrix_from_smiles,
    be_to_sparse,
    canonical_match_smiles,
    electron_arrows,
    electron_path,
    encode_moves,
    extract_changes,
    featurize_be,
    featurize_mol,
    graph_distance,
    graph_mol,
    mol_from_mapped_smiles,
    pad_stack,
    pad_stack_matrix,
    represent,
    spectator_mask,
    sparse_to_be,
    tokenize_smiles,
)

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
        # Per-atom lone-pair-change target (the localization a bare path cannot
        # encode); the model predicts it so the chain decode is lossless.
        lone = np.zeros(len(atom_index), dtype=np.int64)
        if reactant == product:
            path = [_STOP]
        else:
            changes = extract_changes(rbe, be_matrix_from_smiles(product))
            chain = electron_path(changes)
            if chain is not None:
                # Orient the chain so its first edge is a bond *removal* whenever
                # possible (ELECTRO's convention: t=1 is a remove step).  A chain
                # alternates remove/add, so if it starts on a formation but ends on a
                # removal, reversing makes it removal-first; the per-atom lone targets
                # are position-independent, so reversal is otherwise a no-op.
                if len(chain) >= 2 and rbe[chain[0], chain[1]] == 0 and rbe[chain[-1], chain[-2]] > 0:
                    chain = chain[::-1]
                path = chain + [_STOP]
                for i, d in changes.lone:
                    lone[i] = d
            else:
                path = [_STOP]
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
            lone=np.clip(lone, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE,
            reagent=reagent,
        )
        return record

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
            lone_delta=torch.as_tensor(
                pad_stack([r["lone"][:, None] for r in records], _DELTA_RANGE)[:, :, 0], dtype=torch.long
            ),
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
    """Featurize a faithful-Reactron batch: graph tensors + electron-arrow sequence.

    Unlike :class:`CollateReactron` (dense BE-delta targets for the baseline), this
    emits the step's ordered ``(source, sink)`` electron-pair arrows
    (:func:`chem.electron_arrows`) so the model can be trained on the paper's
    single-arrow, ``k**2 + 1`` prediction with a per-arrow sequential roll-out.  A
    terminating or non-linear-flow step has an empty arrow list (predict null).
    """

    def featurize(self, step: tuple[str, str, str]) -> dict:
        reactant, product, _ = step
        atom_index, atom_scalars, rbe = featurize_be(mol_from_mapped_smiles(reactant))
        arrows = [] if reactant == product else (electron_arrows(rbe, be_matrix_from_smiles(product)) or [])
        record = self._record(step)
        record.update(
            atom_index=atom_index.astype(np.int16),
            atom_scalars=atom_scalars,
            n=len(atom_index),
            rbe=be_to_sparse(rbe),
            arrows=np.array(arrows, dtype=np.int64).reshape(-1, 2),
        )
        return record

    def collate(self, records: list[dict]) -> dict:
        bond_order, dist = [], []
        for r in records:
            bo = _bond_order(sparse_to_be(r["n"], *r["rbe"]))
            bond_order.append(bo)
            dist.append(graph_distance(bo))
        arrows = [r["arrows"] for r in records]
        max_arrows = max((a.shape[0] for a in arrows), default=0)
        arrow_arr = np.full((len(records), max_arrows, 2), _STOP, dtype=np.int64)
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
