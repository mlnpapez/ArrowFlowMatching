"""Evaluation script for mechanistic reaction-prediction models.

Loads a trained checkpoint and evaluates it on the test split, computing
step accuracy, pathway accuracy, validity, and conservation metrics.
Results are printed to stdout and written to a JSON file.

Examples
--------
::

    python eval.py model=flower model_name=flower ckpt_path=outputs/flower/checkpoints/best.ckpt
"""

import json
import os
import sys
import hydra
import torch
import lightning.pytorch as pl
import models  # noqa: F401  registers all model classes

from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from lightning.pytorch.callbacks import TQDMProgressBar
from data import MechDataModule
from utils import AGGREGATIONS, METRICS, SELECTIONS, ignore_warnings, set_seed

sys.path.insert(0, os.path.dirname(__file__))

ignore_warnings()


@hydra.main(config_path="configs", config_name="default_eval", version_base=None)
def main(cfg: DictConfig) -> None:
    """Evaluate a trained model on the test split.

    Parameters
    ----------
    cfg : DictConfig
        Hydra-resolved configuration including ``ckpt_path``.
    """
    print(OmegaConf.to_yaml(cfg))
    set_seed(cfg.seed)
    torch.set_float32_matmul_precision("medium")

    dm = MechDataModule(cfg)
    dm.setup("test")

    # Instantiate with the same architecture config used at training time.
    # Vocab and weights are restored by Lightning via on_load_checkpoint.
    model = hydra.utils.instantiate(cfg.model)

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        enable_progress_bar=True,
        logger=False,
        callbacks=TQDMProgressBar(refresh_rate=100),
    )
    trainer.test(model, dm, ckpt_path=cfg.ckpt_path, weights_only=False)

    metrics = model._test_metrics
    metrics["model"] = cfg.model_name
    metrics["num_params"] = sum(p.numel() for p in model.parameters())

    out_dir = Path(cfg.outputs_dir) / "runs" / cfg.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n=== {cfg.model_name} ===")
    print(f"Top-1  step accuracy:    {metrics['step_accuracy'][0]:.4f}")
    print(f"Top-10 step accuracy:    {metrics['step_accuracy'][-1]:.4f}")
    print(f"Top-1  pathway accuracy: {metrics['pathway_accuracy'][0]:.4f}")
    print(f"Top-10 pathway accuracy: {metrics['pathway_accuracy'][-1]:.4f}")
    print(f"{'':<10}" + "".join(f"{a + '/' + s:>16}" for s in SELECTIONS for a in AGGREGATIONS))
    for metric in METRICS:
        row = "".join(
            f"{metrics[f'{metric}_{a}_{s}']:>16.4f}" for s in SELECTIONS for a in AGGREGATIONS
        )
        print(f"{metric:<10}{row}")
    print(f"Metrics written to {out_path}")


if __name__ == "__main__":
    main()
