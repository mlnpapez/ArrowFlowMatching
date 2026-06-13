"""Training utilities: seed, Lightning callbacks, evaluation metrics.
"""

from __future__ import annotations

import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from rdkit import Chem


def ignore_warnings() -> None:
    """Suppress known noisy deprecation warnings."""
    warnings.filterwarnings("ignore", message=r".*The `srun` command is available.*")
    warnings.filterwarnings("ignore", message=r".*enable_nested_tensor.*")
    warnings.filterwarnings("ignore", message=r".*pkg_resources.*")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_callbacks(monitor: str, patience: int, ckpt_dir: Path) -> list:
    """Create standard Lightning callbacks for training.

    Parameters
    ----------
    monitor : str
        Metric name to monitor for early stopping and checkpointing.
    patience : int
        Early stopping patience (epochs without improvement).
    ckpt_dir : Path
        Directory where checkpoints are saved.

    Returns
    -------
    list
        ``[RichProgressBar, ModelCheckpoint, EarlyStopping]``
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return [
        TQDMProgressBar(refresh_rate=100),
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best",
            monitor=monitor,
            mode="min",
            save_last=True,
        ),
        EarlyStopping(monitor=monitor, patience=patience, mode="min"),
    ]


def move_batch(batch: dict, device: torch.device) -> dict:
    """Move every tensor in ``batch`` to ``device``; leave non-tensors untouched.

    Parameters
    ----------
    batch : dict
        Collated batch from the model.
    device : torch.device
        Target device.

    Returns
    -------
    dict
        The same dict with all tensors moved to ``device``.
    """
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

_PERIODIC_TABLE = Chem.GetPeriodicTable()


@dataclass
class StepEval:
    """A model's prediction for one elementary step, paired with ground truth.

    Attributes
    ----------
    seq_idx : str
        Pathway identifier.
    reactant : str
        Atom-mapped reactant SMILES.
    gt_product : str
        Canonical ground-truth product SMILES.
    ranked : list of str
        Ranked unique valid predicted products.
    n_total : int
        Number of candidates attempted.
    n_valid : int
        Number of valid attempts.
    """

    seq_idx: str
    reactant: str
    gt_product: str
    ranked: list[str]
    n_total: int
    n_valid: int


def _composition(smiles: str) -> tuple[Counter, Counter, int] | None:
    """Return ``(heavy_counter, all_atom_counter, electron_count)`` for a SMILES.

    Parameters
    ----------
    smiles : str
        Any SMILES string.

    Returns
    -------
    tuple or None
        Heavy-atom multiset, all-atom multiset and total valence electrons, or
        ``None`` if ``smiles`` is unparseable.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    with_h = Chem.AddHs(mol)
    heavy = Counter(atom.GetSymbol() for atom in with_h.GetAtoms() if atom.GetAtomicNum() > 1)
    all_atoms = Counter(atom.GetSymbol() for atom in with_h.GetAtoms())
    valence = sum(_PERIODIC_TABLE.GetNOuterElecs(atom.GetAtomicNum()) for atom in with_h.GetAtoms())
    charge = sum(atom.GetFormalCharge() for atom in with_h.GetAtoms())
    return heavy, all_atoms, valence - charge


def _conservation_flags(reactant_smiles: str, product_smiles: str) -> tuple[bool, bool, bool]:
    """Return ``(heavy, proton, electron)`` conservation between two molecules.

    Parameters
    ----------
    reactant_smiles : str
        Atom-mapped reactant SMILES.
    product_smiles : str
        Canonical predicted product SMILES.

    Returns
    -------
    tuple of bool
        Heavy-atom, all-atom, and electron conservation flags.
    """
    reactant = _composition(reactant_smiles)
    product = _composition(product_smiles)
    if reactant is None or product is None:
        return False, False, False
    return reactant[0] == product[0], reactant[1] == product[1], reactant[2] == product[2]


def _rank_of(ranked: list[str], target: str) -> int:
    """Return the 0-based rank of ``target`` in ``ranked`` (or a large sentinel)."""
    return ranked.index(target) if target in ranked else 10 ** 6


def compute_metrics(evals: list[StepEval], max_k: int = 10) -> dict:
    """Aggregate per-step predictions into the FlowER benchmark metrics.

    Parameters
    ----------
    evals : list of StepEval
        Per-step prediction records over a whole evaluation split.
    max_k : int
        Largest ``k`` for the top-k curves.

    Returns
    -------
    dict
        Keys: ``step_accuracy`` and ``pathway_accuracy`` (lists, len=max_k),
        plus scalar ``validity``, ``heavy_atom``, ``proton``, ``electron``.
    """
    ranks = [_rank_of(ev.ranked, ev.gt_product) for ev in evals]
    step_acc = [sum(r < k for r in ranks) / len(ranks) for k in range(1, max_k + 1)]

    pathways: dict[str, list[StepEval]] = {}
    for ev in evals:
        pathways.setdefault(ev.seq_idx, []).append(ev)
    pathway_acc = []
    for k in range(1, max_k + 1):
        correct = 0
        for steps in pathways.values():
            worst = max(_rank_of(ev.ranked, ev.gt_product) for ev in steps)
            correct += worst < k
        pathway_acc.append(correct / len(pathways))

    validity = sum(ev.n_valid / max(ev.n_total, 1) for ev in evals) / len(evals)
    heavy = proton = electron = 0.0
    for ev in evals:
        flags = [_conservation_flags(ev.reactant, smi) for smi in ev.ranked]
        if flags:
            heavy += sum(f[0] for f in flags) / len(flags)
            proton += sum(f[1] for f in flags) / len(flags)
            electron += sum(f[2] for f in flags) / len(flags)
    n = len(evals)
    return {
        "step_accuracy": step_acc,
        "pathway_accuracy": pathway_acc,
        "validity": validity,
        "heavy_atom": heavy / n,
        "proton": proton / n,
        "electron": electron / n,
    }
