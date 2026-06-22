#!/usr/bin/env python3
"""Fast learning-rate / schedule probe for a single setting.

Trains a model for a fixed, small number of optimizer steps on a subsample of
the training split and reports the running train-loss trajectory plus a quick
held-out loss.  One setting runs per process so a fan-out of SLURM GPU jobs can
sweep a whole grid in parallel.  This is a throwaway diagnostic — it writes no
checkpoints and touches none of the real run outputs.

Examples
--------
::

    python scripts/hp_search.py reactron --lr-mult 3 --warmup 1000 \\
        --schedule cosine --steps 4000 --subsample 80000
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


class LossTrace(Callback):
    """Record the running mean train loss every ``log_every`` optimizer steps."""

    def __init__(self, log_every: int):
        self.log_every = log_every
        self.trace: list[tuple[int, float]] = []
        self._acc = 0.0
        self._n = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._acc += float(outputs["loss"])
        self._n += 1
        step = trainer.global_step
        if step % self.log_every == 0 and self._n:
            self.trace.append((step, self._acc / self._n))
            self._acc, self._n = 0.0, 0


def main() -> None:
    """Parse CLI arguments, run one setting, and print its loss trajectory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--lr-mult", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--schedule", choices=["noam", "cosine"], default="cosine")
    parser.add_argument("--min-ratio", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--subsample", type=int, default=80000)
    parser.add_argument("--log-every", type=int, default=250)
    args = parser.parse_args()

    overrides = [
        f"model={args.model}",
        f"+data.subsample={args.subsample}",
        "max_epochs=1000",
    ]
    with initialize(config_path="../configs", version_base=None):
        cfg = compose(config_name="default_train", overrides=overrides)
    cfg.model.lr = cfg.model.lr * args.lr_mult
    cfg.model.schedule = args.schedule
    cfg.model.min_lr_ratio = args.min_ratio
    if args.warmup is not None:
        cfg.model.warmup_steps = args.warmup

    set_seed(cfg.seed)
    torch.set_float32_matmul_precision("medium")
    dm = MechDataModule(cfg)
    dm.setup("fit")
    model = hydra.utils.instantiate(cfg.model)
    model.build_vocab(dm.train_ds.steps)

    tracer = LossTrace(args.log_every)
    trainer = pl.Trainer(
        max_steps=args.steps,
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        gradient_clip_val=cfg.gradient_clip_val,
        limit_val_batches=20,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=False,
        callbacks=[tracer],
    )
    t0 = time.time()
    trainer.fit(model, dm)
    val = trainer.validate(model, dm, verbose=False)[0]["val_loss"]
    traj = " ".join(f"{s}:{l:.4f}" for s, l in tracer.trace)
    print(
        f"RESULT [{args.model} lr={cfg.model.lr:.2e} warmup={cfg.model.warmup_steps} "
        f"sched={args.schedule} min={args.min_ratio}] {time.time() - t0:.0f}s "
        f"val={val:.4f}\n  TRAJ {traj}",
        flush=True,
    )


if __name__ == "__main__":
    main()
