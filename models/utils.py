"""Model-specific collate callables and DataLoader throughput utilities.

Each ``Collate*`` class is a Hydra-instantiatable callable configured via
``configs/collate/<model>.yaml``.  All collate classes are **stateless** — they
carry no vocabulary and no epoch-level mutable state.  The expensive RDKit work
(BE matrices, graph featurisation, electron paths) runs in DataLoader worker
processes; cheap vocabulary encoding runs inside the model methods on the main
process.
"""

from __future__ import annotations

import numpy as np
import torch

from chem import (
    MATRIX_PAD,
    atom_types_and_be,
    be_matrix_from_smiles,
    canonical_match_smiles,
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
)

_STOP = -1
_DELTA_RANGE = 2  # bond-order changes span [-2, +2]


# ---------------------------------------------------------------------------
# DataLoader throughput helpers
# ---------------------------------------------------------------------------

def _loader_kwargs(num_workers: int) -> dict:
    """Return DataLoader kwargs that feed the GPU without exhausting host RAM.

    The RDKit-heavy collates emit large dense ``(B, N, N)`` matrices and, over
    a run, the worker processes accumulate unreclaimed RDKit/NumPy arena memory.
    Two settings keep the host footprint bounded:

    * ``persistent_workers=False`` respawns the workers at every epoch boundary,
      returning their leaked arenas to the OS.  Keeping them alive across epochs
      (the previous setting) let that memory grow without bound until the SLURM
      ``--mem`` cap OOM-killed the job mid-run.  The respawn cost is negligible
      against multi-minute epochs.
    * ``prefetch_factor=2`` queues two batches per worker instead of four,
      halving the number of in-flight padded matrices (the largest of which —
      the longest-molecule batches — dominate peak RAM).

    ``pin_memory`` still enables async host→GPU copies.  When ``num_workers ==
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
            "persistent_workers": False,
            "prefetch_factor": 2,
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


# ---------------------------------------------------------------------------
# Collate callables — all stateless, Hydra-instantiatable via _target_
# ---------------------------------------------------------------------------

class _Collate:
    """Base for all model collates: passthrough strings + eval-only RDKit fields.

    Parameters
    ----------
    eval_mode : bool
        When True, also emit the fields consumed only by ``predict`` /
        ``test_step`` — canonical product SMILES plus the RDKit reactant
        templates and BE matrices.  Producing these is pure waste during
        training and validation (which run only ``training_loss``): each costs a
        full extra RDKit parse and canonicalisation per product, and the
        ``Chem.Mol`` templates must additionally be pickled across the
        worker→main IPC boundary every batch.  The DataModule therefore builds a
        second, ``eval_mode=False`` instance for the train/val loaders.  Default
        ``True`` keeps a bare ``Collate*()`` fully featured.
    """

    def __init__(self, eval_mode: bool = True):
        self.eval_mode = eval_mode

    def _strings(self, steps: list[tuple[str, str, str]]) -> dict:
        """Common string passthrough; adds canonical products only in eval mode."""
        out = {
            "reactants": [r for r, _, _ in steps],
            "products": [p for _, p, _ in steps],
            "seq_idxs": [s for _, _, s in steps],
        }
        if self.eval_mode:
            out["canonical_products"] = [canonical_match_smiles(p) for p in out["products"]]
        return out


def _bond_order(be: np.ndarray) -> np.ndarray:
    """Bond-order adjacency = the BE off-diagonal (Kekulized ⇒ integer orders)."""
    bo = be.astype(np.float32)
    np.fill_diagonal(bo, 0.0)
    return bo


class CollateFlower(_Collate):
    """Featurize a FlowER batch into bond-electron-matrix tensors."""

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        atom_ids, src, tgt, lengths, reactant_mols = [], [], [], [], []
        for reactant, product, _ in steps:
            mol = mol_from_mapped_smiles(reactant)
            atom_index, matrix = atom_types_and_be(mol)
            atom_ids.append(atom_index)
            src.append(matrix)
            tgt.append(be_matrix_from_smiles(product) if reactant != product else matrix)
            lengths.append(len(matrix))
            if self.eval_mode:
                reactant_mols.append(mol)
        out = self._strings(steps)
        out.update(
            atom_ids=torch.as_tensor(
                pad_stack([a[:, None] for a in atom_ids])[:, :, 0], dtype=torch.long
            ),
            src=torch.as_tensor(pad_stack_matrix(src, MATRIX_PAD), dtype=torch.float),
            tgt=torch.as_tensor(pad_stack_matrix(tgt, MATRIX_PAD), dtype=torch.float),
            lengths=torch.as_tensor(lengths, dtype=torch.long),
        )
        if self.eval_mode:
            out["reactant_mols"] = reactant_mols
        return out


class CollateElectro(_Collate):
    """Featurize an Electro batch with graph tensors and electron-path targets."""

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        atom_index, atom_scalars, bond_order, lengths, paths = [], [], [], [], []
        reactant_mols, reactant_be = [], []
        for reactant, product, _ in steps:
            mol = mol_from_mapped_smiles(reactant)
            ai, asc, rbe = featurize_be(mol)
            pbe = be_matrix_from_smiles(product) if reactant != product else rbe
            atom_index.append(ai)
            atom_scalars.append(asc)
            bond_order.append(_bond_order(rbe))
            lengths.append(len(ai))
            if reactant == product:
                paths.append([_STOP])
            else:
                path = electron_path(extract_changes(rbe, pbe))
                paths.append((path + [_STOP]) if path is not None else [_STOP])
            if self.eval_mode:
                reactant_mols.append(mol)
                reactant_be.append(rbe)
        max_path = max(len(p) for p in paths)
        path_arr = np.full((len(paths), max_path), _STOP, dtype=np.int64)
        for k, p in enumerate(paths):
            path_arr[k, : len(p)] = p
        out = self._strings(steps)
        out.update(
            atom_index=torch.as_tensor(
                pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long
            ),
            atom_scalars=torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            bond_order=torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            lengths=torch.as_tensor(lengths, dtype=torch.long),
            path=torch.as_tensor(path_arr, dtype=torch.long),
            path_len=torch.as_tensor([len(p) for p in paths], dtype=torch.long),
        )
        if self.eval_mode:
            out["reactant_mols"] = reactant_mols
            out["reactant_be"] = reactant_be
        return out


class CollateReactron(_Collate):
    """Featurize a Reactron batch with graph tensors and BE-change targets."""

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        atom_index, atom_scalars, bond_order, dist, lengths = [], [], [], [], []
        bond_delta, lone_delta, source, sink = [], [], [], []
        reactant_mols, reactant_be = [], []
        for reactant, product, _ in steps:
            mol = mol_from_mapped_smiles(reactant)
            ai, asc, rbe = featurize_be(mol)
            pbe = be_matrix_from_smiles(product) if reactant != product else rbe
            bo = _bond_order(rbe)
            atom_index.append(ai)
            atom_scalars.append(asc)
            bond_order.append(bo)
            dist.append(graph_distance(bo))
            lengths.append(len(ai))
            delta = pbe - rbe
            bd = np.rint(delta + delta.T).astype(np.int64)
            # Diagonal stores lone-pair *electrons* (matching apply_changes), so the
            # target is the electron change — not divided by 2.
            ld = np.rint(np.diagonal(delta)).astype(np.int64)
            bond_delta.append(np.clip(bd, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            lone_delta.append(np.clip(ld, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            source.append(((bd < 0).any(axis=1) | (ld < 0)).astype(np.float32))
            sink.append(((bd > 0).any(axis=1) | (ld > 0)).astype(np.float32))
            if self.eval_mode:
                reactant_mols.append(mol)
                reactant_be.append(rbe)
        out = self._strings(steps)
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
        if self.eval_mode:
            out["reactant_mols"] = reactant_mols
            out["reactant_be"] = reactant_be
        return out


class CollateGraph2SMILES(_Collate):
    """Featurize a Graph2SMILES batch: graph encoder tensors + raw product strings.

    Vocabulary encoding of the target is deferred to the model's
    ``training_loss`` method, keeping this collate stateless.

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

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        graphs = [featurize_mol(graph_mol(r, self.explicit_h)) for r, _, _ in steps]
        atom_index = [g[0] for g in graphs]
        atom_scalars = [g[1] for g in graphs]
        bond_order = [g[2] for g in graphs]
        lengths = [len(a) for a in atom_index]
        out = self._strings(steps)
        out.update(
            atom_index=torch.as_tensor(
                pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long
            ),
            atom_scalars=torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            bond_order=torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            lengths=torch.as_tensor(lengths, dtype=torch.long),
        )
        # Canonical map-free product strings are the decoder targets. Computing
        # this RDKit representation here (in the worker) keeps it off the main
        # process's training critical path; only token encoding stays on main.
        if not self.eval_mode:
            out["repr_products"] = [represent(p, self.explicit_h) for _, p, _ in steps]
        return out


class CollateMolecularTransformer(_Collate):
    """Collate for MolecularTransformer: precomputes the map-free SMILES strings.

    The RDKit ``represent`` canonicalisation of source/target SMILES runs here in
    the worker; only the (cheap) token encoding is deferred to the model methods
    on the main process, keeping this collate stateless (no vocabulary required).
    """

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        out = self._strings(steps)
        out["repr_reactants"] = [represent(r) for r, _, _ in steps]
        if not self.eval_mode:
            out["repr_products"] = [represent(p) for _, p, _ in steps]
        return out


class CollateMechLM(_Collate):
    """Collate for MechSMILES LM models (T5 / LLaMa).

    Computes electron-move strings from RDKit (expensive, runs in workers).
    Character-level tokenisation is deferred to the model's ``training_loss``
    method, keeping this collate stateless (no vocabulary required).
    """

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        out = self._strings(steps)
        move_strings = []
        for r, p, _ in steps:
            # Parse the reactant BE once; a terminating step (r == p) reuses it
            # as the product BE instead of re-parsing the same SMILES.
            rbe = be_matrix_from_smiles(r)
            pbe = rbe if r == p else be_matrix_from_smiles(p)
            move_strings.append(encode_moves(extract_changes(rbe, pbe)))
        out["move_strings"] = move_strings
        return out
