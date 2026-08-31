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
from data import MechDataModule, read_steps
from utils import (
    AGGREGATIONS,
    METRICS,
    SELECTIONS,
    build_pathways,
    ignore_warnings,
    pathway_ceiling,
    rollout_accuracy,
    set_seed,
)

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
    metrics["decode"] = cfg.model.decode
    metrics["ranking"] = cfg.model.ranking
    metrics["num_params"] = sum(p.numel() for p in model.parameters())

    # The rollout pathway metric needs the model back in the loop, so it runs after
    # the single-pass test epoch rather than inside it.  It is wrapped in the same
    # bf16 autocast the Trainer applies to the test epoch above, so step accuracy
    # and pathway accuracy are measured at one precision instead of two.
    #
    # That also keeps the rollout off the fp32 cuBLAS path, which is broken on this
    # cluster: torch 2.10.0+cu128 / CUDA 12.8 / driver 575.51.03 on the A100-40GB
    # fails a plain `cublasSgemm` with CUBLAS_STATUS_NOT_INITIALIZED whenever the
    # output width is 1 and the reduction width is 384 or 512 (verified standalone,
    # with 39 GB of the card free).  Those are exactly the pooling heads --
    # GraphAggregator.gate and reactron's source/sink heads -- at emb_dim 384/512,
    # which is why electro/reactron_faithful/flower failed at just those two sizes.
    steps = read_steps(os.path.join(cfg.data.root, f"{cfg.data.eval_split}.txt"))
    pathways = build_pathways(steps, cfg.rollout_pathways, cfg.seed)
    model.eval().to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        metrics.update(rollout_accuracy(model, dm.collate_eval, pathways))
    metrics["pathway_ceiling"] = pathway_ceiling(pathways)
    print(f"Rolled out {len(pathways)} pathways")

    out_dir = Path(cfg.outputs_dir) / "runs" / cfg.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # One file per (decoder, ranking rule), so every protocol of the same run
    # coexists instead of overwriting the previous one.
    out_path = out_dir / f"metrics_{cfg.model.decode}_{cfg.model.ranking}.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n=== {cfg.model_name} ({cfg.model.decode} / {cfg.model.ranking}) ===")
    # Each accuracy is printed under both readings of the ground truth, next to
    # the ceiling the recorded-product reading carries: the dataset answers one
    # reactant with several products, and a deterministic decoder can satisfy only
    # one of them, so a Top-1 number is only legible against its own ceiling.
    print(f"{'':<26}{'recorded':>10}{'branch':>10}{'ceiling':>10}")
    for label, key, ceiling in (
        ("Top-1  step accuracy", "step_accuracy", "step_ceiling"),
        ("Top-1  pathway (forced)", "forced_pathway_accuracy", "forced_pathway_ceiling"),
        ("Top-1  pathway (rollout)", "pathway_accuracy", "pathway_ceiling"),
    ):
        print(
            f"{label:<26}{metrics[key][0]:>10.4f}{metrics[f'{key}_branch'][0]:>10.4f}"
            f"{metrics[ceiling]:>10.4f}"
        )
    print(f"Top-10 step accuracy:    {metrics['step_accuracy'][-1]:.4f}")
    print(f"Top-10 pathway (forced): {metrics['forced_pathway_accuracy'][-1]:.4f}")
    print(f"Top-10 pathway (rollout): {metrics['pathway_accuracy'][-1]:.4f}")
    print(f"{'':<10}" + "".join(f"{a + '/' + s:>16}" for s in SELECTIONS for a in AGGREGATIONS))
    for metric in METRICS:
        row = "".join(
            f"{metrics[f'{metric}_{a}_{s}']:>16.4f}" for s in SELECTIONS for a in AGGREGATIONS
        )
        print(f"{metric:<10}{row}")
    print(f"Metrics written to {out_path}")


if __name__ == "__main__":
    main()
