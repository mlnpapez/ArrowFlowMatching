"""Featurisation of an atom-mapped step into bond--electron tensors.

The collate splits into a per-step ``featurize`` (the RDKit work, cached on
disk by the training pipeline) and a ``collate`` that stacks records into a
batch.  :class:`CollateFlower` is the bond--electron featurisation the three
flow models share.
"""

from __future__ import annotations

import numpy as np
import torch

from arrow_flow_matching.chem import (
    MATRIX_PAD,
    atom_types_and_be,
    be_matrix_from_smiles,
    be_to_sparse,
    canonical_match_smiles,
    mol_from_mapped_smiles,
    pad_stack,
    pad_stack_matrix,
    sparse_to_be,
)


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
