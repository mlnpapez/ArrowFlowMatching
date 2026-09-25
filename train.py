"""Training script for mechanistic reaction-prediction models.

Examples
--------
Single GPU::

    python train.py model=flower

With fine-tuning from a previous checkpoint::

    python train.py model=flower train.load_from=outputs/flower/checkpoints/best.ckpt
"""

import os
import sys
import hydra
import torch
import lightning.pytorch as pl
import models  # noqa: F401  registers all model classes

from omegaconf import DictConfig, OmegaConf
from data import MechDataModule
from utils import default_callbacks, ignore_warnings, set_seed
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))


# PyTorch 2.6 flipped ``torch.load`` to ``weights_only=True`` by default, which
# rejects the non-tensor objects Lightning stores in a checkpoint (vocab lists,
# saved hyper-parameters).  ``trainer.fit(ckpt_path=...)`` — the auto-resume path —
# loads the whole checkpoint internally and has no ``weights_only`` knob (unlike
# ``trainer.test``, which eval.py already calls with ``weights_only=False``).  We
# only ever load our own checkpoints, so default that flag back to ``False`` for
# the whole process; without this, resuming an interrupted run raises
# ``UnpicklingError: Weights only load failed``.
_torch_load = torch.load


def _trusting_load(*args, **kwargs):
    # Force weights_only=False even when the caller (Lightning's checkpoint
    # connector) passes weights_only=True explicitly -- a setdefault is not enough
    # because Lightning names the argument. We only load our own checkpoints.
    kwargs["weights_only"] = False
    return _torch_load(*args, **kwargs)


torch.load = _trusting_load


ignore_warnings()


@hydra.main(config_path="configs", config_name="default_train", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train the configured model with early stopping and mixed precision.

    Parameters
    ----------
    cfg : DictConfig
        Hydra-resolved configuration.
    """
    print(OmegaConf.to_yaml(cfg))
    set_seed(cfg.seed)
    torch.set_float32_matmul_precision("medium")

    dm = MechDataModule(cfg)
    dm.setup("fit")

    model = hydra.utils.instantiate(cfg.model)

    ckpt_dir = Path(cfg.outputs_dir) / "runs" / cfg.model_name / "checkpoints"
    last_ckpt = ckpt_dir / "last.ckpt"

    if cfg.get("load_from"):
        # Fine-tune: vocab and weights are restored from the checkpoint via
        # on_load_checkpoint; trainer.fit resumes optimizer state too.
        ckpt_path = cfg.load_from
    elif last_ckpt.exists():
        # Auto-resume: an interrupted run (crash, OOM, preemption, walltime) is
        # continued from its last checkpoint instead of restarting from scratch.
        # trainer.fit restores weights, optimizer, LR schedule, and epoch, and
        # on_load_checkpoint restores the model's extra state (vocab / HF
        # backbone) -- so build_vocab is not re-run.  Delete last.ckpt to force a
        # fresh run.
        print(f"Auto-resuming from {last_ckpt}")
        ckpt_path = str(last_ckpt)
    elif cfg.get("finetune_from"):
        # Fine-tune: the weights and extra state of another run, with a fresh
        # optimizer, schedule and epoch count.
        checkpoint = torch.load(cfg.finetune_from, map_location="cpu", weights_only=False)
        model.on_load_checkpoint(checkpoint)
        model.load_state_dict(checkpoint["state_dict"])
        ckpt_path = None
    else:
        model.build_vocab(dm.train_ds.steps)
        ckpt_path = None
    callbacks = default_callbacks(
        monitor=cfg.model.get("monitor", "val_loss"),
        patience=cfg.model.get("patience", 10),
        ckpt_dir=ckpt_dir,
        mode=cfg.model.get("monitor_mode", "min"),
    )

    # Several GPUs train data-parallel, one process per GPU launched by ``srun``.
    # The bucketed batch sampler shards itself by rank, so Lightning must not
    # replace it with its own distributed sampler.
    devices = cfg.model.get("devices", 1)
    trainer = pl.Trainer(
        max_epochs=cfg.model.get("max_epochs", cfg.max_epochs),
        accelerator="gpu",
        devices=devices,
        strategy="ddp" if devices > 1 else "auto",
        use_distributed_sampler=False,
        precision="bf16-mixed",
        gradient_clip_val=cfg.gradient_clip_val,
        accumulate_grad_batches=cfg.accumulate_grad_batches,
        callbacks=callbacks,
        default_root_dir=str(Path(cfg.outputs_dir) / cfg.model_name),
        enable_progress_bar=True,
        logger=False,
    )
    trainer.fit(model, dm, ckpt_path=ckpt_path)
    best_path = ckpt_dir / "best.ckpt"
    print(f"\nTraining completed. Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
