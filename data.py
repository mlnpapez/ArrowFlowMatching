"""Dataset, bucketed sampler, and LightningDataModule for mechanistic steps.

Each dataset item is a plain ``(reactant, product, seq_idx)`` string tuple.
Model-specific collation (featurisation into tensors) is handled by the
functions in ``models/utils.py`` and is configured per-model via the Hydra
``.yaml`` files, keeping all data-class boilerplate out of the pipeline.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import pickle
import random
from typing import Callable

import hydra
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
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


def load_steps(
    path: str,
    limit: int | None = None,
    subsample: int | None = None,
    seed: int = 0,
) -> list[tuple[str, str, str]]:
    """Read a split's raw steps, optionally truncated or subsampled."""
    steps = read_steps(path, limit=limit)
    if subsample is not None and subsample < len(steps):
        rng = random.Random(seed)
        steps = rng.sample(steps, subsample)
    return steps


def held_out_mechanisms(steps: list[tuple[str, str, str]], share: float, seed: int) -> tuple[list, list]:
    """Split steps into a training and a held-out part along whole mechanisms.

    Consecutive steps of one mechanism share a molecule, the product of one being
    the reactant of the next, and the branches of one reactant share that
    reactant, so a held-out step whose neighbours are trained on is nearly seen.
    Steps linked in either way form one mechanism, and whole mechanisms, in a
    seeded order, are held out until ``share`` of the steps are.

    Returns
    -------
    tuple of list
        The training steps and the held-out steps.
    """
    producer = {product: k for k, (_, product, _) in enumerate(steps)}
    sibling = {reactant: k for k, (reactant, _, _) in enumerate(steps)}
    links = [(k, producer[r]) for k, (r, _, _) in enumerate(steps) if r in producer]
    rows, cols = np.array(links + [(k, sibling[r]) for k, (r, _, _) in enumerate(steps)]).T
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(steps), len(steps)))
    _, label = connected_components(graph, directed=False)
    order = np.random.default_rng(seed).permutation(label.max() + 1)
    count = np.searchsorted(np.cumsum(np.bincount(label)[order]), share * len(steps)) + 1
    held = np.isin(label, order[:count])
    return [s for s, h in zip(steps, held) if not h], [s for s, h in zip(steps, held) if h]


def load_split(
    path: str,
    limit: int | None = None,
    subsample: int | None = None,
    seed: int = 0,
) -> MechStepDataset:
    """Load a dataset split as a length-indexed dataset (used by the test loader)."""
    return MechStepDataset(load_steps(path, limit=limit, subsample=subsample, seed=seed))


# ---------------------------------------------------------------------------
# Featurization cache
# ---------------------------------------------------------------------------

def _cache_path(root: str, split: str, tag: str, key: tuple) -> str:
    """Return the on-disk cache file for one (split, collate, slicing) combination."""
    digest = hashlib.md5(repr(key).encode()).hexdigest()[:12]
    return os.path.join(root, "cache", f"{split}_{tag}_{digest}.pkl")


def _build_cache(
    steps: list[tuple[str, str, str]],
    featurize: Callable[[tuple[str, str, str]], dict],
    cache_path: str,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Featurize all steps once (in parallel) and persist them to disk.

    The per-step featurisation is deterministic, so it is computed a single time
    and reloaded on every subsequent epoch and run.  This is what removes the
    RDKit parse cost — previously paid in the DataLoader workers on every batch
    of every epoch — from the training hot loop.

    The records are stored **not** as a Python list of millions of dicts but as a
    single contiguous ``uint8`` byte blob plus an ``int64`` offsets index (one
    pickled record per ``offsets[i]:offsets[i+1]`` slice).  A list of ~1.9M dicts
    forks into the DataLoader workers as ~30 GB of live Python objects, and
    CPython's per-object refcount writes copy-on-write-duplicate their pages
    across all 16 workers until the host OOMs.  Two NumPy arrays carry no
    per-record Python objects, so the forked workers share the blob's pages
    read-only with no COW growth.

    Parameters
    ----------
    steps : list of (reactant, product, seq_idx)
        Raw dataset steps.
    featurize : callable
        A ``Collate*.featurize`` method (stateless, picklable).
    cache_path : str
        Destination ``.pkl`` file.
    num_workers : int
        Worker processes for the one-off featurisation.

    Returns
    -------
    blob : ndarray of uint8
        Concatenated pickled records.
    offsets : ndarray of int64
        ``len(steps) + 1`` record boundaries into ``blob``.
    """
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as handle:
            return pickle.load(handle)
    workers = max(1, int(num_workers))
    with mp.get_context("fork").Pool(workers) as pool:
        blobs = pool.map(_pickle_record(featurize), steps, chunksize=512)
    offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(b) for b in blobs])
    blob = np.frombuffer(b"".join(blobs), dtype=np.uint8)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "wb") as handle:
        pickle.dump((blob, offsets), handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cache_path)
    return blob, offsets


def _cached_lengths(steps: list[tuple[str, str, str]], cache_path: str) -> np.ndarray:
    """Return the reactant token lengths, caching them next to the blob cache.

    The reactant tokenisation is deterministic per split/slicing, so the
    ``BucketBatchSampler``'s length array is computed once and reloaded on every
    subsequent run instead of re-tokenising ~2M reactants at every startup.

    Parameters
    ----------
    steps : list of (reactant, product, seq_idx)
        Raw dataset steps.
    cache_path : str
        The blob cache path; the length sidecar lives beside it.

    Returns
    -------
    ndarray of int64
        Reactant token length per step.
    """
    lengths_path = cache_path + ".lengths.npy"
    if os.path.exists(lengths_path):
        return np.load(lengths_path)
    lengths = np.array([len(tokenize_smiles(r)) for r, _, _ in steps], dtype=np.int64)
    os.makedirs(os.path.dirname(lengths_path), exist_ok=True)
    np.save(lengths_path, lengths)
    return lengths


class _pickle_record:
    """Picklable ``featurize`` wrapper that serialises each record to bytes.

    Defined at module scope (not a lambda/closure) so ``mp`` fork workers can
    pickle it; serialising inside the worker keeps the parent's memory flat
    during the one-off cache build.
    """

    def __init__(self, featurize: Callable[[tuple[str, str, str]], dict]):
        self.featurize = featurize

    def __call__(self, step: tuple[str, str, str]) -> bytes:
        return pickle.dumps(self.featurize(step), protocol=pickle.HIGHEST_PROTOCOL)


class FeaturizedDataset(Dataset):
    """Dataset of precomputed, cached per-step featurization records.

    Returns the cached record for each step; the cheap per-batch stacking is done
    by the collate's :meth:`~models.utils._Collate.collate`.

    Parameters
    ----------
    steps : list of (reactant, product, seq_idx)
        Raw dataset steps (already sliced/subsampled).
    featurize : callable
        The ``Collate*.featurize`` method to apply.
    cache_path : str
        On-disk cache location.
    num_workers : int
        Worker processes for the one-off cache build.
    trainable : callable or None
        Optional record predicate; records it rejects are dropped from the
        dataset (e.g. ELECTRO trains only on the LEF-representable subset, as
        the paper filters its data).  The boolean mask is cached beside the blob.
    keep : ndarray of bool or None
        Optional per-step mask of a held-out split; the steps it rejects are
        dropped as well, while the cache still covers every step.
    """

    def __init__(
        self,
        steps: list[tuple[str, str, str]],
        featurize: Callable[[tuple[str, str, str]], dict],
        cache_path: str,
        num_workers: int,
        trainable: Callable[[dict], bool] | None = None,
        keep: np.ndarray | None = None,
    ):
        self.steps = steps
        self.blob, self.offsets = _build_cache(steps, featurize, cache_path, num_workers)
        lengths = _cached_lengths(steps, cache_path)
        keep = np.ones(len(steps), dtype=bool) if keep is None else keep
        if trainable is not None:
            keep = keep & self._keep_mask(trainable, cache_path)
        self._index = np.nonzero(keep)[0]
        print(f"kept {len(self._index)}/{len(steps)} steps ({len(self._index) / len(steps):.4f})")
        self.lengths = lengths[self._index]

    def _keep_mask(self, trainable: Callable[[dict], bool], cache_path: str) -> np.ndarray:
        """Evaluate (and cache) the per-record keep mask."""
        keep_path = cache_path + ".keep.npy"
        if os.path.exists(keep_path):
            return np.load(keep_path)
        keep = np.array([trainable(self._load(i)) for i in range(len(self.offsets) - 1)], dtype=bool)
        np.save(keep_path, keep)
        return keep

    def _load(self, idx: int) -> dict:
        return pickle.loads(self.blob[self.offsets[idx] : self.offsets[idx + 1]].tobytes())

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        return self._load(int(self._index[idx]))


# ---------------------------------------------------------------------------
# Bucketed batch sampler
# ---------------------------------------------------------------------------

class BucketBatchSampler(Sampler):
    """Yield batches of similar-length steps to minimise padding waste.

    Batches are capped both by ``batch_size`` and by a token budget
    ``batch_size * cap`` where ``cap`` is the 95th-percentile step length: a
    batch of long steps holds proportionally fewer examples so the padded
    ``(B, L)`` (and, for the graph models, ``(B, N, N)``) tensors stay within a
    bounded footprint.  Without this cap the longest steps — which the
    length-sort groups into the same batch — produced an oversized batch that
    exhausted GPU memory (FlowER's O(B·N²·dim) relative attention OOMed on it).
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
        budget = batch_size * int(np.percentile(lengths, 95))
        order = np.argsort(lengths, kind="stable").tolist()
        self._batches: list[list[int]] = []
        batch: list[int] = []
        batch_max = 0
        for idx in order:
            length = int(lengths[idx])
            batch_max = max(batch_max, length)
            if batch and (len(batch) >= batch_size or batch_max * (len(batch) + 1) > budget):
                self._batches.append(batch)
                batch, batch_max = [], length
            batch.append(idx)
        if batch:
            self._batches.append(batch)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self):
        batches = self._batches
        if self.shuffle:
            batches = list(batches)
            random.Random(self.seed + self._epoch).shuffle(batches)
        # Every rank gets the same number of batches, or data-parallel training
        # would wait forever on the rank that ran out first.
        for batch in batches[: len(self) * self.num_replicas][self.rank :: self.num_replicas]:
            yield batch

    def __len__(self) -> int:
        return len(self._batches) // self.num_replicas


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

    def _featurized(
        self, split: str, steps: list[tuple[str, str, str]], key: tuple, trainable=None, keep=None
    ) -> FeaturizedDataset:
        """Wrap raw steps in a disk-cached, featurized dataset for the warm collate."""
        tag = type(self.collate_train).__name__ + ("_h" if self.collate_train.explicit_h else "")
        path = _cache_path(self.cfg.data.root, split, tag, (tag, *key))
        return FeaturizedDataset(steps, self.collate_train.featurize, path, self.cfg.num_workers, trainable, keep)

    def setup(self, stage: str) -> None:
        root = self.cfg.data.root
        if stage == "fit":
            limit = self.cfg.data.get("limit")
            subsample = self.cfg.data.get("subsample")
            train_steps = load_steps(
                os.path.join(root, "train.txt"), limit=limit, subsample=subsample, seed=self.cfg.seed,
            )
            val_steps = load_steps(os.path.join(root, "val.txt"))
            # Fine-tuning on the training steps of some source tags (``data.tags``,
            # such as the curated PMechDB and RMechDB steps).  The validation split
            # holds no tagged steps, so a seeded tenth of the chosen steps, in whole
            # mechanisms as the test split holds them, is validated on instead.  The
            # tags enter the cache keys, and a run without them keeps its old keys.
            # ``data.replay`` mixes that many seeded untagged training steps into
            # the fine-tuning steps, so that the model keeps seeing its original
            # task; they enter the training cache key.
            tags = self.cfg.data.get("tags")
            # The seed chooses the held-out mechanisms and the replayed steps, so it
            # enters the key of a tagged run.
            tag_key = (tuple(tags), "mechanisms", self.cfg.seed) if tags else ()
            replay = self.cfg.data.get("replay", 0)
            replay_key = (("replay", replay),) if replay else ()
            if tags:
                chosen = [s for s in train_steps if s[2] in tags]
                others = [s for s in train_steps if s[2] not in tags]
                train_steps, val_steps = held_out_mechanisms(chosen, 0.1, self.cfg.seed)
                train_steps += random.Random(self.cfg.seed).sample(others, replay)
            # Some models train only on the steps their target representation
            # covers (ELECTRO's paper filters to the LEF subset); validation and
            # test are never filtered.
            trainable = type(self.collate_train).trainable if self.cfg.model.get("train_filter", False) else None
            # The seed selects *which* steps are drawn only when ``subsample`` is
            # set; over the full split every seed yields the same list, so it is
            # pinned out of the cache key.  Otherwise a repeated-seed study would
            # rebuild the whole multi-gigabyte featurisation once per seed for a
            # file it already has.
            cache_seed = self.cfg.seed * (subsample is not None)
            # A held-out split (``data.split``, such as the move-signature split of
            # ``scripts.experiment_g8``) is a pair of per-step masks over the full
            # train and validation files, so it reuses their caches.
            split = self.cfg.data.get("split")
            masks = np.load(split) if split else {"train": None, "val": None}
            self.train_ds = self._featurized(
                "train", train_steps, (limit, subsample, cache_seed, *tag_key, *replay_key), trainable, masks["train"]
            )
            self.val_ds = self._featurized("val", val_steps, tag_key, keep=masks["val"])
        if stage == "test":
            # ``eval_split`` (default "test") lets the eval entrypoint score the
            # validation split too, e.g. to track val Top-1 while a run trains.
            split = self.cfg.data.get("eval_split", "test")
            self.test_ds = load_split(
                os.path.join(root, f"{split}.txt"),
                limit=self.cfg.data.get("test_limit"),
            )

    def train_dataloader(self) -> DataLoader:
        batch_size = self.cfg.model.get("batch_size", self.cfg.batch_size)
        sampler = BucketBatchSampler(
            self.train_ds.lengths,
            batch_size,
            shuffle=True,
            seed=self.cfg.seed,
            rank=self.trainer.global_rank,
            num_replicas=self.trainer.world_size,
        )
        return DataLoader(
            self.train_ds,
            batch_sampler=sampler,
            collate_fn=self.collate_train.collate,
            **_loader_kwargs(self.cfg.num_workers),
        )

    def val_dataloader(self) -> DataLoader:
        batch_size = self.cfg.model.get("batch_size", self.cfg.batch_size)
        sampler = BucketBatchSampler(
            self.val_ds.lengths,
            batch_size,
            shuffle=False,
            seed=self.cfg.seed,
            rank=self.trainer.global_rank,
            num_replicas=self.trainer.world_size,
        )
        return DataLoader(
            self.val_ds,
            batch_sampler=sampler,
            # Emit the prediction-only fields (canonical products, reactant
            # templates/BE matrices) so the model can run ``predict`` on a few
            # batches per epoch for the val Top-1 / validity progress-bar metrics.
            collate_fn=self.collate_train.collate_with_extras,
            **_loader_kwargs(self.cfg.num_workers),
        )

    def test_dataloader(self) -> DataLoader:
        sampler = BucketBatchSampler(
            self.test_ds.lengths,
            self.cfg.model.get("eval_batch_size", self.cfg.eval_batch_size),
            shuffle=False,
        )
        return DataLoader(
            self.test_ds,
            batch_sampler=sampler,
            collate_fn=self.collate_eval,
            **_loader_kwargs(self.cfg.num_workers),
        )
