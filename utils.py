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
    attempts : list of str
        Every generated candidate in generation order, ``""`` when unparseable.
    """

    seq_idx: str
    reactant: str
    gt_product: str
    ranked: list[str]
    attempts: list[str]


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


#: The four scored properties of a single prediction, in reporting order.  They
#: share one denominator wherever they are aggregated, so a bar group is always
#: internally consistent: conservation can never exceed validity.
METRICS = ("validity", "electron", "heavy_atom", "proton")
#: How a step's per-prediction flags are pooled into a split-level number.
#: ``micro`` weights every prediction equally (FlowER's baseline scoring script);
#: ``macro`` weights every step equally (FlowER's own scoring script).  The two
#: differ only where steps contribute unequal numbers of predictions.
AGGREGATIONS = ("micro", "macro")
#: Which of a step's predictions are scored: all of them, or the reported one.
SELECTIONS = ("meank", "top1")

_FAILED = (False, False, False, False)


def _flags(reactant: tuple, product: tuple | None) -> tuple[bool, bool, bool, bool]:
    """Score one prediction as ``(validity, electron, heavy_atom, proton)`` flags.

    Following FlowER's protocol an unparseable prediction fails every metric
    rather than being dropped, which is what keeps the four flags on a common
    denominator.

    Parameters
    ----------
    reactant : tuple
        Reactant composition from :func:`_composition`.
    product : tuple or None
        Predicted product composition, ``None`` when unparseable.

    Returns
    -------
    tuple of bool
        One flag per entry of :data:`METRICS`.
    """
    return _FAILED if product is None else (
        True, reactant[2] == product[2], reactant[0] == product[0], reactant[1] == product[1]
    )


def _pool(groups: list[list[tuple]]) -> dict[str, list[float]]:
    """Pool per-step flag groups into one fraction per entry of :data:`METRICS`.

    Parameters
    ----------
    groups : list of list of tuple
        Per step, the flags of the predictions scored for that step.

    Returns
    -------
    dict
        One list of fractions in :data:`METRICS` order per entry of
        :data:`AGGREGATIONS`.
    """
    flat = [flags for group in groups for flags in group]
    columns = range(len(METRICS))
    return {
        "micro": [sum(f[i] for f in flat) / len(flat) for i in columns],
        "macro": [
            sum(sum(f[i] for f in g) / len(g) for g in groups) / len(groups) for i in columns
        ],
    }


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
        Keys: ``step_accuracy`` and ``pathway_accuracy`` (lists, len=max_k), plus
        one scalar ``{metric}_{aggregation}_{selection}`` for every combination of
        :data:`METRICS`, :data:`AGGREGATIONS` and :data:`SELECTIONS`.

    Notes
    -----
    Scoring follows FlowER's protocol: every generated prediction is scored, an
    unparseable one fails all four metrics, and validity and conservation share a
    denominator.  ``meank`` scores all of a step's predictions, ``top1`` only the
    reported one -- the highest-ranked *valid* candidate, matching how the top-1
    accuracy above is defined, so a step whose predictions are all invalid fails
    every metric.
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

    # Parse each molecule's composition at most once across the whole split
    # (reactants and products recur heavily within a pathway), and reuse the
    # reactant composition across all of a step's predictions instead of
    # re-parsing it per prediction.  An empty SMILES marks a candidate the model
    # failed to produce at all, which scores as unparseable.
    comp_cache: dict[str, tuple | None] = {}

    def _comp(smiles: str) -> tuple | None:
        if smiles not in comp_cache:
            comp_cache[smiles] = _composition(smiles) if smiles else None
        return comp_cache[smiles]

    meank: list[list[tuple]] = []
    top1: list[list[tuple]] = []
    for ev in evals:
        reactant = _comp(ev.reactant)
        meank.append([_flags(reactant, _comp(smiles)) for smiles in ev.attempts])
        top1.append([_flags(reactant, _comp(ev.ranked[0])) if ev.ranked else _FAILED])

    pooled = {"meank": _pool(meank), "top1": _pool(top1)}
    return {
        "step_accuracy": step_acc,
        "pathway_accuracy": pathway_acc,
        **{
            f"{metric}_{aggregation}_{selection}": pooled[selection][aggregation][i]
            for selection in SELECTIONS
            for aggregation in AGGREGATIONS
            for i, metric in enumerate(METRICS)
        },
    }
