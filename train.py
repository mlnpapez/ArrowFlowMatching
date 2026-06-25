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

    if cfg.get("load_from"):
        # Fine-tune: vocab and weights are restored from the checkpoint via
        # on_load_checkpoint; trainer.fit resumes optimizer state too.
        ckpt_path = cfg.load_from
    else:
        model.build_vocab(dm.train_ds.steps)
        ckpt_path = None

    ckpt_dir = Path(cfg.outputs_dir) / "runs" / cfg.model_name / "checkpoints"
    callbacks = default_callbacks(
        monitor=cfg.model.get("monitor", "val_loss"),
        patience=cfg.model.get("patience", 10),
        ckpt_dir=ckpt_dir,
    )

    trainer = pl.Trainer(
        max_epochs=cfg.model.get("max_epochs", cfg.max_epochs),
        accelerator="gpu",
        devices=1,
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
