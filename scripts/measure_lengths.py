"""Measure SMILES/token-length distributions and profile test-split startup.

Run via SLURM (never on a login node)::

    srun -p amdgpufast --cpus-per-task=16 --mem=128000 --gres=gpu:1 --mpi=none \
        python scripts/measure_lengths.py

Reports, for reactants and products across each split:
  * character-length and token-length percentiles (50/90/99/max)
to pick ``max_len`` for the SMILES sequence models, plus a timing breakdown of
``MechDataModule.setup("test")`` and first-batch fetch to localise the
evaluation-startup bottleneck.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from chem import tokenize_smiles
from data import read_steps

ROOT = "data/flower_new_dataset"


def _percentiles(values: np.ndarray, label: str) -> None:
    pct = np.percentile(values, [50, 90, 99, 99.9])
    print(
        f"  {label:<28} mean={values.mean():7.1f}  p50={pct[0]:5.0f}  "
        f"p90={pct[1]:5.0f}  p99={pct[2]:5.0f}  p99.9={pct[3]:5.0f}  max={values.max():5.0f}"
    )


def measure_split(name: str, limit: int | None) -> None:
    path = os.path.join(ROOT, f"{name}.txt")
    t0 = time.perf_counter()
    steps = read_steps(path, limit=limit)
    t_read = time.perf_counter() - t0

    reactants = [r for r, _, _ in steps]
    products = [p for _, p, _ in steps]

    t0 = time.perf_counter()
    r_tok = np.array([len(tokenize_smiles(r)) for r in reactants], dtype=np.int64)
    t_tok = time.perf_counter() - t0
    p_tok = np.array([len(tokenize_smiles(p)) for p in products], dtype=np.int64)
    r_chr = np.array([len(r) for r in reactants], dtype=np.int64)
    p_chr = np.array([len(p) for p in products], dtype=np.int64)

    print(f"\n=== {name}.txt  ({len(steps):,} steps) ===")
    print(f"  read time:           {t_read:6.2f} s")
    print(f"  tokenize reactants:  {t_tok:6.2f} s  ({len(steps) / t_tok:,.0f} smiles/s)")
    _percentiles(r_chr, "reactant chars")
    _percentiles(r_tok, "reactant tokens")
    _percentiles(p_chr, "product chars")
    _percentiles(p_tok, "product tokens")


def profile_test_setup() -> None:
    """Time the exact operations that precede the first eval batch."""
    from omegaconf import OmegaConf
    from data import MechDataModule

    cfg = OmegaConf.create(
        {
            "seed": 0,
            "eval_batch_size": 256,
            "num_workers": 16,
            "data": {"root": ROOT, "test_limit": None},
            "model": {"collate_fn": {"_target_": "models.utils.CollateFlower"}},
        }
    )
    dm = MechDataModule(cfg)

    t0 = time.perf_counter()
    dm.setup("test")
    t_setup = time.perf_counter() - t0

    loader = dm.test_dataloader()
    t0 = time.perf_counter()
    it = iter(loader)
    first = next(it)
    t_first = time.perf_counter() - t0

    print("\n=== test-startup profile ===")
    print(f"  setup('test'):           {t_setup:6.2f} s")
    print(f"  iter + first batch:      {t_first:6.2f} s  (batch size {len(first['reactants'])})")


if __name__ == "__main__":
    measure_split("test", None)
    measure_split("train", 100_000)
    measure_split("val", None)
    profile_test_setup()
