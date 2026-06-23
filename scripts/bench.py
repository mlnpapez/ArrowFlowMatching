#!/usr/bin/env python3
"""Measure steady-state training throughput for one model.

Builds the featurization cache, runs a short fixed number of optimizer steps, and
reports samples/s, it/s, mean batch size and peak GPU memory measured *after* a
warm-up window (so ``torch.compile`` compilation and DataLoader spin-up are
excluded).  Throughput is per-step and therefore independent of the dataset
subsample, so the reported samples/s extrapolates directly to a full epoch:
``epoch_seconds = train_set_size / samples_per_second``.

Examples
--------
::

    python scripts/bench.py mechllama --warmup 50 --measure 150 --subsample 150000
"""

import argparse
import time

import hydra
import lightning.pytorch as pl
import torch
from hydra import compose, initialize
from lightning.pytorch.callbacks import Callback

import models  # noqa: F401  registers all model classes
from data import MechDataModule
from utils import ignore_warnings, set_seed

ignore_warnings()

TRAIN_SET_SIZE = 1_933_750  #: full train.txt step count, for epoch-time extrapolation


class Throughput(Callback):
    """Time a fixed measurement window after a warm-up of optimizer steps."""

    def __init__(self, warmup: int, measure: int):
        self.warmup = warmup
        self.measure = measure
        self.t0 = 0.0
        self.samples = 0
        self.steps = 0
        self.elapsed = 0.0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == self.warmup and self.t0 == 0.0:
            torch.cuda.reset_peak_memory_stats()
            self.t0 = time.time()
        elif step > self.warmup:
            self.samples += len(batch["reactants"])
            self.steps += 1
        if step >= self.warmup + self.measure:
            self.elapsed = time.time() - self.t0
            trainer.should_stop = True


def main() -> None:
    """Run one throughput measurement and print a one-line RESULT record."""
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--measure", type=int, default=150)
    parser.add_argument("--subsample", type=int, default=150000)
    args = parser.parse_args()

    # subsample <= 0 means "use the full train set": this both stresses the
    # real host-memory footprint (the cache forked across workers) and builds the
    # exact cache the production submit_all runs reuse (matching cache key).
    overrides = [f"model={args.model}", "max_epochs=1000"]
    if args.subsample > 0:
        overrides.append(f"+data.subsample={args.subsample}")
    with initialize(config_path="../configs", version_base=None):
        cfg = compose(config_name="default_train", overrides=overrides)

    set_seed(cfg.seed)
    torch.set_float32_matmul_precision("medium")

    build_t0 = time.time()
    dm = MechDataModule(cfg)
    dm.setup("fit")
    build_s = time.time() - build_t0

    model = hydra.utils.instantiate(cfg.model)
    model.build_vocab(dm.train_ds.steps)

    meter = Throughput(args.warmup, args.measure)
    trainer = pl.Trainer(
        max_steps=args.warmup + args.measure + 1,
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        gradient_clip_val=cfg.gradient_clip_val,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=False,
        callbacks=[meter],
    )
    trainer.fit(model, dm)

    samples_per_s = meter.samples / meter.elapsed
    its_per_s = meter.steps / meter.elapsed
    mean_batch = meter.samples / max(meter.steps, 1)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    epoch_min = TRAIN_SET_SIZE / samples_per_s / 60.0
    bs = cfg.model.get("batch_size", cfg.batch_size)
    print(
        f"RESULT [{args.model}] bs_cap={bs} cache_build={build_s:.0f}s "
        f"samples/s={samples_per_s:.0f} it/s={its_per_s:.2f} mean_batch={mean_batch:.0f} "
        f"peak_mem={peak_gb:.1f}GB epoch_full={epoch_min:.1f}min",
        flush=True,
    )


if __name__ == "__main__":
    main()
