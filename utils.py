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
        TQDMProgressBar(refresh_rate=10000),
        # enable_version_counter=False makes the callback overwrite best.ckpt /
        # last.ckpt every run.  With the default counter a re-run whose directory
        # already held a best.ckpt wrote best-v1.ckpt instead, leaving the *stale*
        # best.ckpt in place — and eval.py always loads the fixed name best.ckpt,
        # so it silently evaluated an earlier run's model (catastrophic once the
        # MechLM vocab changed char->atom level between runs).
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best",
            monitor=monitor,
            mode="min",
            save_last=True,
            enable_version_counter=False,
        ),
        EarlyStopping(monitor=monitor, patience=patience, mode="min"),
    ]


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

    # A pathway is correct at k iff its worst (largest-rank) step is within k.
    # Reuse the per-step ranks computed above instead of re-scanning ``ranked``
    # ``max_k`` times per pathway.
    pathway_worst: dict[str, int] = {}
    for ev, rank in zip(evals, ranks):
        pathway_worst[ev.seq_idx] = max(pathway_worst.get(ev.seq_idx, -1), rank)
    worst_ranks = list(pathway_worst.values())
    pathway_acc = [sum(w < k for w in worst_ranks) / len(worst_ranks) for k in range(1, max_k + 1)]

    validity = sum(ev.n_valid / max(ev.n_total, 1) for ev in evals) / len(evals)

    # Conservation: parse each molecule's composition at most once across the
    # whole split (reactants and products recur heavily within a pathway), and
    # reuse the reactant composition across all of a step's ranked predictions
    # instead of re-parsing it per prediction.
    comp_cache: dict[str, tuple | None] = {}

    def _comp(smiles: str) -> tuple | None:
        if smiles not in comp_cache:
            comp_cache[smiles] = _composition(smiles)
        return comp_cache[smiles]

    heavy = proton = electron = 0.0
    for ev in evals:
        if not ev.ranked:
            continue
        reactant = _comp(ev.reactant)
        h = p = e = 0
        for smiles in ev.ranked:
            product = _comp(smiles)
            if reactant is None or product is None:
                continue
            h += reactant[0] == product[0]
            p += reactant[1] == product[1]
            e += reactant[2] == product[2]
        m = len(ev.ranked)
        heavy += h / m
        proton += p / m
        electron += e / m
    n = len(evals)
    return {
        "step_accuracy": step_acc,
        "pathway_accuracy": pathway_acc,
        "validity": validity,
        "heavy_atom": heavy / n,
        "proton": proton / n,
        "electron": electron / n,
    }
