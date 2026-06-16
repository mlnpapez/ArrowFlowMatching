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
    atom_types_from_mol,
    be_matrix_from_mol,
    be_matrix_from_smiles,
    canonical_match_smiles,
    electron_path,
    encode_moves,
    extract_changes,
    featurize_mapped,
    featurize_mol,
    graph_distance,
    graph_mol,
    mol_from_mapped_smiles,
    pad_stack,
    pad_stack_matrix,
)

_STOP = -1
_DELTA_RANGE = 2  # bond-order changes span [-2, +2]


# ---------------------------------------------------------------------------
# DataLoader throughput helpers
# ---------------------------------------------------------------------------

def _loader_kwargs(num_workers: int) -> dict:
    """Return DataLoader kwargs that maximise feeding throughput.

    With ``num_workers > 0`` we keep workers alive across epochs
    (``persistent_workers=True``) — this avoids paying CPython + numpy
    re-import cost at every epoch boundary.  ``prefetch_factor=4`` lets each
    worker queue four batches ahead so the GPU never waits on the CPU side.
    ``pin_memory`` enables async host→GPU copies.  When ``num_workers == 0``
    these flags are not valid and are omitted.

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


# ---------------------------------------------------------------------------
# Collate callables — all stateless, Hydra-instantiatable via _target_
# ---------------------------------------------------------------------------

class CollateFlower:
    """Featurize a FlowER batch into bond-electron-matrix tensors."""

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        atom_ids, src, tgt, lengths = [], [], [], []
        reactants, products, seq_idxs = [], [], []
        reactant_mols, canonical_products = [], []
        for reactant, product, seq_idx in steps:
            mol = mol_from_mapped_smiles(reactant)
            matrix = be_matrix_from_mol(mol)
            atom_ids.append(atom_types_from_mol(mol))
            src.append(matrix)
            tgt.append(be_matrix_from_smiles(product) if reactant != product else matrix)
            lengths.append(len(matrix))
            reactants.append(reactant)
            products.append(product)
            seq_idxs.append(seq_idx)
            reactant_mols.append(mol)
            canonical_products.append(canonical_match_smiles(product))
        return {
            "atom_ids": torch.as_tensor(
                pad_stack([a[:, None] for a in atom_ids])[:, :, 0], dtype=torch.long
            ),
            "src": torch.as_tensor(pad_stack_matrix(src, MATRIX_PAD), dtype=torch.float),
            "tgt": torch.as_tensor(pad_stack_matrix(tgt, MATRIX_PAD), dtype=torch.float),
            "lengths": torch.as_tensor(lengths, dtype=torch.long),
            "reactants": reactants,
            "products": products,
            "seq_idxs": seq_idxs,
            "reactant_mols": reactant_mols,
            "canonical_products": canonical_products,
        }


class CollateElectro:
    """Featurize an Electro batch with graph tensors and electron-path targets."""

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        atom_index, atom_scalars, bond_order, lengths, paths = [], [], [], [], []
        reactants, products, seq_idxs = [], [], []
        reactant_mols, reactant_be, canonical_products = [], [], []
        for reactant, product, seq_idx in steps:
            mol = mol_from_mapped_smiles(reactant)
            ai, asc, bo = featurize_mapped(mol)
            rbe = be_matrix_from_mol(mol)
            pbe = be_matrix_from_smiles(product) if reactant != product else rbe
            atom_index.append(ai)
            atom_scalars.append(asc)
            bond_order.append(bo)
            lengths.append(len(ai))
            if reactant == product:
                paths.append([_STOP])
            else:
                changes = extract_changes(rbe, pbe)
                path = electron_path(changes)
                paths.append((path + [_STOP]) if path is not None else [_STOP])
            reactants.append(reactant)
            products.append(product)
            seq_idxs.append(seq_idx)
            reactant_mols.append(mol)
            reactant_be.append(rbe)
            canonical_products.append(canonical_match_smiles(product))
        max_path = max(len(p) for p in paths)
        path_arr = np.full((len(paths), max_path), _STOP, dtype=np.int64)
        for k, p in enumerate(paths):
            path_arr[k, : len(p)] = p
        return {
            "atom_index": torch.as_tensor(
                pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long
            ),
            "atom_scalars": torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            "bond_order": torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            "lengths": torch.as_tensor(lengths, dtype=torch.long),
            "path": torch.as_tensor(path_arr, dtype=torch.long),
            "path_len": torch.as_tensor([len(p) for p in paths], dtype=torch.long),
            "reactants": reactants,
            "products": products,
            "seq_idxs": seq_idxs,
            "reactant_mols": reactant_mols,
            "reactant_be": reactant_be,
            "canonical_products": canonical_products,
        }


class CollateReactron:
    """Featurize a Reactron batch with graph tensors and BE-change targets."""

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        atom_index, atom_scalars, bond_order, dist, lengths = [], [], [], [], []
        bond_delta, lone_delta, source, sink = [], [], [], []
        reactants, products, seq_idxs = [], [], []
        reactant_mols, reactant_be, canonical_products = [], [], []
        for reactant, product, seq_idx in steps:
            mol = mol_from_mapped_smiles(reactant)
            ai, asc, bo = featurize_mapped(mol)
            rbe = be_matrix_from_mol(mol)
            pbe = be_matrix_from_smiles(product) if reactant != product else rbe
            atom_index.append(ai)
            atom_scalars.append(asc)
            bond_order.append(bo)
            dist.append(graph_distance(bo))
            lengths.append(len(ai))
            delta = pbe - rbe
            bd = np.rint(delta + delta.T).astype(np.int64)
            ld = np.rint(np.diagonal(delta) / 2.0).astype(np.int64)
            bond_delta.append(np.clip(bd, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            lone_delta.append(np.clip(ld, -_DELTA_RANGE, _DELTA_RANGE) + _DELTA_RANGE)
            source.append(((bd < 0).any(axis=1) | (ld < 0)).astype(np.float32))
            sink.append(((bd > 0).any(axis=1) | (ld > 0)).astype(np.float32))
            reactants.append(reactant)
            products.append(product)
            seq_idxs.append(seq_idx)
            reactant_mols.append(mol)
            reactant_be.append(rbe)
            canonical_products.append(canonical_match_smiles(product))
        return {
            "atom_index": torch.as_tensor(
                pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long
            ),
            "atom_scalars": torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            "bond_order": torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            "dist": torch.as_tensor(pad_stack_matrix(dist), dtype=torch.long),
            "lengths": torch.as_tensor(lengths, dtype=torch.long),
            "bond_delta": torch.as_tensor(
                pad_stack_matrix(bond_delta, _DELTA_RANGE), dtype=torch.long
            ),
            "lone_delta": torch.as_tensor(
                pad_stack([d[:, None] for d in lone_delta], _DELTA_RANGE)[:, :, 0],
                dtype=torch.long,
            ),
            "source": torch.as_tensor(
                pad_stack([s[:, None] for s in source])[:, :, 0], dtype=torch.float
            ),
            "sink": torch.as_tensor(
                pad_stack([s[:, None] for s in sink])[:, :, 0], dtype=torch.float
            ),
            "reactants": reactants,
            "products": products,
            "seq_idxs": seq_idxs,
            "reactant_mols": reactant_mols,
            "reactant_be": reactant_be,
            "canonical_products": canonical_products,
        }


class CollateGraph2SMILES:
    """Featurize a Graph2SMILES batch: graph encoder tensors + raw product strings.

    Vocabulary encoding of the target is deferred to the model's
    ``training_loss`` method, keeping this collate stateless.

    Parameters
    ----------
    explicit_h : bool
        Use Kekulé + explicit-hydrogen representation.
    """

    def __init__(self, explicit_h: bool = False):
        self.explicit_h = explicit_h

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        graphs = [featurize_mol(graph_mol(r, self.explicit_h)) for r, _, _ in steps]
        atom_index = [g[0] for g in graphs]
        atom_scalars = [g[1] for g in graphs]
        bond_order = [g[2] for g in graphs]
        lengths = [len(a) for a in atom_index]
        reactants = [r for r, _, _ in steps]
        products = [p for _, p, _ in steps]
        seq_idxs = [s for _, _, s in steps]
        canonical_products = [canonical_match_smiles(p) for p in products]
        return {
            "atom_index": torch.as_tensor(
                pad_stack([a[:, None] for a in atom_index])[:, :, 0], dtype=torch.long
            ),
            "atom_scalars": torch.as_tensor(pad_stack(atom_scalars), dtype=torch.float),
            "bond_order": torch.as_tensor(pad_stack_matrix(bond_order), dtype=torch.float),
            "lengths": torch.as_tensor(lengths, dtype=torch.long),
            "reactants": reactants,
            "products": products,
            "seq_idxs": seq_idxs,
            "canonical_products": canonical_products,
        }


class CollateMolecularTransformer:
    """Pass-through collate for MolecularTransformer: returns raw SMILES strings.

    All tokenisation is deferred to the model's ``training_loss`` / ``predict``
    methods, keeping this collate stateless (no vocabulary required).
    """

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        reactants = [r for r, _, _ in steps]
        products = [p for _, p, _ in steps]
        seq_idxs = [s for _, _, s in steps]
        return {
            "reactants": reactants,
            "products": products,
            "seq_idxs": seq_idxs,
            "canonical_products": [canonical_match_smiles(p) for p in products],
        }


class CollateMechLM:
    """Collate for MechSMILES LM models (T5 / LLaMa).

    Computes electron-move strings from RDKit (expensive, runs in workers).
    Character-level tokenisation is deferred to the model's ``training_loss``
    method, keeping this collate stateless (no vocabulary required).
    """

    def __call__(self, steps: list[tuple[str, str, str]]) -> dict:
        reactants = [r for r, _, _ in steps]
        products = [p for _, p, _ in steps]
        seq_idxs = [s for _, _, s in steps]
        move_strings = [
            encode_moves(
                extract_changes(
                    be_matrix_from_smiles(r),
                    be_matrix_from_smiles(r if r == p else p),
                )
            )
            for r, p in zip(reactants, products)
        ]
        return {
            "reactants": reactants,
            "products": products,
            "move_strings": move_strings,
            "seq_idxs": seq_idxs,
            "canonical_products": [canonical_match_smiles(p) for p in products],
        }
