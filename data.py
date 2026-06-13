"""Dataset, bucketed sampler, and LightningDataModule for mechanistic steps.

All data-layer objects live here, consolidating data utilities into a single
``data.py``.  The ``MechStep`` dataclass, ``MechStepDataset``,
``BucketBatchSampler``, and ``MechDataModule`` form a complete, self-contained
data pipeline.
"""

from __future__ import annotations

import os
import random

import numpy as np
import lightning.pytorch as pl
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, Sampler

from chem import tokenize_smiles


# ---------------------------------------------------------------------------
# Elementary step
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class MechStep:
    """A single elementary reaction step.

    Attributes
    ----------
    reactant : str
        Atom-mapped SMILES of the reacting species before the step.
    product : str
        Atom-mapped SMILES after the step (equal to ``reactant`` when the step
        terminates a pathway).
    seq_idx : str
        Identifier shared by all steps of the same mechanistic pathway.
    """

    reactant: str
    product: str
    seq_idx: str

    @property
    def is_terminal(self) -> bool:
        """Whether this step terminates its pathway (reactant equals product)."""
        return self.reactant == self.product


def _parse_line(line: str) -> MechStep:
    """Parse one dataset line into a MechStep.

    Parameters
    ----------
    line : str
        Raw line ``reactant>>product|...|sequence_idx``.

    Returns
    -------
    MechStep
        The parsed step.
    """
    fields = line.strip().split("|")
    reactant, product = fields[0].split(">>")
    return MechStep(reactant=reactant, product=product, seq_idx=fields[-1])


def read_steps(path: str, limit: int | None = None) -> list[MechStep]:
    """Read a dataset file into a list of MechStep objects.

    Parameters
    ----------
    path : str
        Path to a ``{train,val,test}.txt`` file.
    limit : int, optional
        If given, read at most this many steps.

    Returns
    -------
    list of MechStep
        Parsed steps in file order.
    """
    steps: list[MechStep] = []
    with open(path) as f:
        for line in f:
            if limit is not None and len(steps) >= limit:
                break
            line = line.strip()
            if line:
                steps.append(_parse_line(line))
    return steps


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MechStepDataset(Dataset):
    """A dataset of elementary mechanistic steps.

    Parameters
    ----------
    steps : list of MechStep
        The elementary steps that make up this split.
    """

    def __init__(self, steps: list[MechStep]):
        self.steps = steps
        self.lengths = np.array([len(tokenize_smiles(s.reactant)) for s in steps], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, idx: int) -> MechStep:
        return self.steps[idx]


def load_split(
    path: str,
    limit: int | None = None,
    subsample: int | None = None,
    seed: int = 0,
) -> MechStepDataset:
    """Load a dataset split, optionally truncated or subsampled.

    Parameters
    ----------
    path : str
        Path to the split's ``.txt`` file.
    limit : int, optional
        Read at most this many lines.
    subsample : int, optional
        After loading, keep a uniform random subset of this size.
    seed : int
        Seed for the subsampling RNG.

    Returns
    -------
    MechStepDataset
        The loaded (and optionally reduced) dataset.
    """
    steps = read_steps(path, limit=limit)
    if subsample is not None and subsample < len(steps):
        rng = random.Random(seed)
        steps = rng.sample(steps, subsample)
    return MechStepDataset(steps)


# ---------------------------------------------------------------------------
# Bucketed batch sampler
# ---------------------------------------------------------------------------

class BucketBatchSampler(Sampler):
    """Yield batches of similar-length steps to minimize padding.

    Parameters
    ----------
    lengths : np.ndarray
        Per-step reactant token lengths.
    batch_size : int
        Number of steps per batch.
    shuffle : bool
        Shuffle batch order each epoch.
    seed : int
        Base RNG seed.
    rank : int
        Distributed rank.
    num_replicas : int
        Total number of distributed workers.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        num_replicas: int = 1,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.num_replicas = num_replicas
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic shuffling."""
        self._epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        order = np.argsort(self.lengths).tolist()
        batches = [order[i: i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        shard = batches[self.rank::self.num_replicas]
        for batch in shard:
            yield batch

    def __len__(self) -> int:
        return len(self.lengths) // (self.batch_size * self.num_replicas)


# ---------------------------------------------------------------------------
# LightningDataModule
# ---------------------------------------------------------------------------

class MechDataModule(pl.LightningDataModule):
    """LightningDataModule wrapping the FlowER mechanistic steps dataset.

    Parameters
    ----------
    cfg : DictConfig
        Hydra configuration with ``data`` and ``train`` sub-configs.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.train_ds: MechStepDataset | None = None
        self.val_ds: MechStepDataset | None = None
        self.test_ds: MechStepDataset | None = None

    def setup(self, stage: str) -> None:
        """Load the requested splits from disk.

        Parameters
        ----------
        stage : str
            ``"fit"`` loads train and val; ``"test"`` loads test.
        """
        root = self.cfg.data.root
        if stage == "fit":
            self.train_ds = load_split(
                os.path.join(root, "train.txt"),
                limit=self.cfg.data.get("limit"),
                subsample=self.cfg.data.get("subsample"),
                seed=self.cfg.seed,
            )
            self.val_ds = load_split(os.path.join(root, "val.txt"))
        if stage == "test":
            self.test_ds = load_split(
                os.path.join(root, "test.txt"),
                limit=self.cfg.data.get("test_limit"),
            )

    def train_dataloader(self) -> DataLoader:
        """Return the training DataLoader with bucketed batching."""
        sampler = BucketBatchSampler(
            self.train_ds.lengths,
            self.cfg.batch_size,
            shuffle=True,
            seed=self.cfg.seed,
        )
        return DataLoader(
            self.train_ds,
            batch_sampler=sampler,
            collate_fn=list,
            num_workers=self.cfg.num_workers,
            persistent_workers=self.cfg.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader."""
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            collate_fn=list,
            num_workers=self.cfg.num_workers,
            persistent_workers=self.cfg.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        """Return the test DataLoader."""
        return DataLoader(
            self.test_ds,
            batch_size=self.cfg.eval_batch_size,
            shuffle=False,
            collate_fn=list,
            num_workers=self.cfg.num_workers,
            persistent_workers=self.cfg.num_workers > 0,
        )
