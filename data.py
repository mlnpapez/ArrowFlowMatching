"""Dataset, bucketed sampler, and LightningDataModule for mechanistic steps.

Each dataset item is a plain ``(reactant, product, seq_idx)`` string tuple.
Model-specific collation (featurisation into tensors) is handled by the
functions in ``models/utils.py`` and is configured per-model via the Hydra
``.yaml`` files, keeping all data-class boilerplate out of the pipeline.
"""

from __future__ import annotations

import os
import random

import hydra
import numpy as np
import lightning.pytorch as pl
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, Sampler

from chem import tokenize_smiles
from models.utils import _loader_kwargs


def _parse_line(line: str) -> tuple[str, str, str]:
    fields = line.strip().split("|")
    reactant, product = fields[0].split(">>")
    return reactant, product, fields[-1]


def read_steps(
    path: str, limit: int | None = None
) -> list[tuple[str, str, str]]:
    """Read a dataset file into a list of ``(reactant, product, seq_idx)`` tuples."""
    steps: list[tuple[str, str, str]] = []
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
    """Dataset of elementary mechanistic steps stored as plain string tuples."""

    def __init__(self, steps: list[tuple[str, str, str]]):
        self.steps = steps
        self.lengths = np.array(
            [len(tokenize_smiles(r)) for r, _, _ in steps], dtype=np.int64
        )

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, idx: int) -> tuple[str, str, str]:
        return self.steps[idx]


def load_split(
    path: str,
    limit: int | None = None,
    subsample: int | None = None,
    seed: int = 0,
) -> MechStepDataset:
    """Load a dataset split, optionally truncated or subsampled."""
    steps = read_steps(path, limit=limit)
    if subsample is not None and subsample < len(steps):
        rng = random.Random(seed)
        steps = rng.sample(steps, subsample)
    return MechStepDataset(steps)


# ---------------------------------------------------------------------------
# Bucketed batch sampler
# ---------------------------------------------------------------------------

class BucketBatchSampler(Sampler):
    """Yield batches of similar-length steps to minimise padding waste."""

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
        self._epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        order = np.argsort(self.lengths).tolist()
        batches = [
            order[i : i + self.batch_size]
            for i in range(0, len(order), self.batch_size)
        ]
        if self.shuffle:
            rng.shuffle(batches)
        for batch in batches[self.rank :: self.num_replicas]:
            yield batch

    def __len__(self) -> int:
        return len(self.lengths) // (self.batch_size * self.num_replicas)


# ---------------------------------------------------------------------------
# LightningDataModule
# ---------------------------------------------------------------------------

class MechDataModule(pl.LightningDataModule):
    """LightningDataModule for mechanistic steps.

    The ``collate_fn`` is a stateless ``Collate*`` callable instantiated by
    Hydra from ``cfg.model.collate_fn``.

    Parameters
    ----------
    cfg : DictConfig
        Hydra configuration.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.train_ds: MechStepDataset | None = None
        self.val_ds: MechStepDataset | None = None
        self.test_ds: MechStepDataset | None = None
        # Two instances of the same stateless collate: the train/val loaders skip
        # the eval-only RDKit fields (canonical products, reactant templates/BE
        # matrices) consumed solely by ``predict``/``test_step``; the test loader
        # emits the full set.
        self.collate_train = hydra.utils.instantiate(cfg.model.collate_fn, eval_mode=False)
        self.collate_eval = hydra.utils.instantiate(cfg.model.collate_fn, eval_mode=True)

    def setup(self, stage: str) -> None:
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
        sampler = BucketBatchSampler(
            self.train_ds.lengths,
            self.cfg.batch_size,
            shuffle=True,
            seed=self.cfg.seed,
        )
        return DataLoader(
            self.train_ds,
            batch_sampler=sampler,
            collate_fn=self.collate_train,
            **_loader_kwargs(self.cfg.num_workers),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            collate_fn=self.collate_train,
            **_loader_kwargs(self.cfg.num_workers),
        )

    def test_dataloader(self) -> DataLoader:
        sampler = BucketBatchSampler(
            self.test_ds.lengths,
            self.cfg.eval_batch_size,
            shuffle=False,
        )
        return DataLoader(
            self.test_ds,
            batch_sampler=sampler,
            collate_fn=self.collate_eval,
            **_loader_kwargs(self.cfg.num_workers),
        )
