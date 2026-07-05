#!/usr/bin/env python3
"""Submit the model-size sweep: every model at five parameter budgets, 25 epochs.

Each model is trained at sizes nano < micro < mini < small < base (base == the
canonical ~20M config), then evaluated on the full test split.  Runs are named
``{model}_{size}`` so plot_params_vs_metrics.py can group them and
plot_model_comparison.py can read the ``_base`` entries.  Small sizes go to the
abundant A100 partition; the two largest (tuned for H200 memory) go to H200.
"""
import subprocess
import sys
from pathlib import Path

#: Per-model, per-size Hydra overrides (width knobs), pinned from
#: scripts/param_scan.py measurements to span ~1-6M (nano) .. ~20M (base).  Every
#: model's ``base`` is scaled to ~20M for an equal-budget comparison; the weight-
#: shared electro/reactron_faithful (tiny at their faithful default width) are
#: widened to match.  The x-axis uses the measured ``num_params`` per run, so the
#: exact counts need not align across models -- only span a comparable range.
SIZES: dict[str, dict[str, list[str]]] = {
    "electro": {
        "nano":  ["model.dim=256"],
        "micro": ["model.dim=384"],
        "mini":  ["model.dim=512"],
        "small": ["model.dim=768"],
        "base":  ["model.dim=1024"],
    },
    "reactron_faithful": {
        "nano":  ["model.dim=160"],
        "micro": ["model.dim=256"],
        "mini":  ["model.dim=384"],
        # The faithful default (dim 128) uses lr 5e-4; at 4-5x that width the two
        # largest sizes diverge to NaN by epoch ~3, so their peak rate is lowered
        # and the warmup lengthened for stability (wider stacks need a cooler lr).
        "small": ["model.dim=512", "model.lr=2.0e-4", "model.warmup_steps=2000"],
        "base":  ["model.dim=608", "model.lr=2.0e-4", "model.warmup_steps=2000"],
    },
    "reactron": {
        "nano":  ["model.dim=96"],
        "micro": ["model.dim=160"],
        "mini":  ["model.dim=224"],
        "small": ["model.dim=288"],
        "base":  ["model.dim=384"],
    },
    "flower": {
        "nano":  ["model.emb_dim=128", "model.enc_filter_size=512"],
        # flower's ODE NaNs for emb_dim whose per-head width (emb/16) is not a
        # multiple of 8: emb160 (10) and emb192 (12) both diverge deterministically
        # in epoch 0 (reproduced across lr 3e-4/2e-4 and seeds 0/1), while emb128
        # (8), 256 (16), 384 (24), 512 (32) are all stable.  No intermediate emb_dim
        # sits in that gap, so the micro point instead keeps the stable emb128 and
        # grows its feed-forward width to reach a distinct ~2.8M budget.
        "micro": ["model.emb_dim=128", "model.enc_filter_size=1536"],
        "mini":  ["model.emb_dim=256", "model.enc_filter_size=1024"],
        "small": ["model.emb_dim=384", "model.enc_filter_size=1536"],
        "base":  ["model.emb_dim=512", "model.enc_filter_size=2048"],
    },
    # molecular_transformer & graph2smiles generate long SMILES (up to 1536
    # tokens); their base batch_size=1024 is borderline even on a 140 GB H200 (the
    # B*L*vocab logits dominate) and OOMs on the 40 GB A100s the small sizes use,
    # so the batch is cut to 256 across all their sizes (ample headroom on both).
    "molecular_transformer": {
        "nano":  ["model.dim=64", "model.d_ff=512", "model.batch_size=256"],
        "micro": ["model.dim=96", "model.d_ff=768", "model.batch_size=256"],
        "mini":  ["model.dim=160", "model.d_ff=1280", "model.batch_size=256"],
        "small": ["model.dim=224", "model.d_ff=1792", "model.batch_size=256"],
        "base":  ["model.dim=256", "model.d_ff=2304", "model.batch_size=256"],
    },
    "graph2smiles": {
        "nano":  ["model.dim=128", "model.d_ff=768", "model.batch_size=256"],
        "micro": ["model.dim=192", "model.d_ff=1152", "model.batch_size=256"],
        "mini":  ["model.dim=256", "model.d_ff=1536", "model.batch_size=256"],
        "small": ["model.dim=320", "model.d_ff=2048", "model.batch_size=256"],
        "base":  ["model.dim=384", "model.d_ff=2304", "model.batch_size=256"],
    },
    "mecht5": {
        "nano":  ["model.d_model=128", "model.d_ff=256"],
        "micro": ["model.d_model=192", "model.d_ff=384"],
        "mini":  ["model.d_model=256", "model.d_ff=512"],
        "small": ["model.d_model=384", "model.d_ff=576"],
        "base":  ["model.d_model=512", "model.d_ff=768"],
    },
    "mechllama": {
        "nano":  ["model.hidden_size=128", "model.intermediate_size=320"],
        "micro": ["model.hidden_size=192", "model.intermediate_size=448"],
        "mini":  ["model.hidden_size=256", "model.intermediate_size=576"],
        "small": ["model.hidden_size=384", "model.intermediate_size=832"],
        "base":  ["model.hidden_size=512", "model.intermediate_size=1088"],
    },
}

#: Partition routing.  The ``*fast`` partitions cap at 4 h wall-clock -- far too
#: short for a 25-epoch run -- so small sizes go to the abundant 21-day A100
#: partition and the H200-tuned large sizes to the 3-day H200 partition.  Reactron
#: (BE-delta) is compile-tuned for H200 and crawls on A100 (~7 h/epoch vs ~15 min),
#: so ALL its sizes are forced onto H200.
SMALL_PART = "amdgpuextralong"
LARGE_PART = "h200long"
SMALL_SIZES = {"nano", "micro", "mini"}
#: Models routed to H200 at EVERY size: reactron (compile-tuned, crawls on A100),
#: and the transformer/LM models (long sequences / attention) whose micro+ sizes
#: OOM the 40 GB A100 even at reduced batch.  The lighter electro/flower/
#: reactron_faithful keep their small sizes on the abundant A100 partition.
H200_ONLY = {"reactron", "molecular_transformer", "graph2smiles", "mecht5", "mechllama"}
#: 25 epochs of the largest models fit comfortably in ~2 days; capped under the
#: 3-day h200long maximum.
WALLTIME = "2-23:00:00"

CPUS = 16
MEM = "128000"
MAX_EPOCHS = 25

HEADER = """#!/bin/bash
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --gres=gpu:1
#SBATCH --time={walltime}
#SBATCH --job-name={name}
#SBATCH --output=outputs/logs/{name}_%j.out
{dependency}
set -e
cd {root}
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic
export PYTHONPATH=.
export PYTORCH_ALLOC_CONF=expandable_segments:True
"""


def sbatch(job_script: str) -> str:
    """Submit ``job_script`` via stdin and return the job id."""
    result = subprocess.run(["sbatch", "--parsable"], input=job_script, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"sbatch failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def _jobs(args: list[str]) -> list[tuple[str, str]]:
    """Expand CLI args into ``(model, size)`` jobs.

    An arg is either a model name (all its sizes) or ``model:size`` (one size),
    the latter for resubmitting an individual failed run.  No args = every job.
    """
    if not args:
        return [(m, s) for m in SIZES for s in SIZES[m]]
    jobs = []
    for arg in args:
        if ":" in arg:
            model, size = arg.split(":", 1)
            jobs.append((model, size))
        else:
            jobs.extend((arg, s) for s in SIZES[arg])
    return jobs


def main() -> None:
    root = Path(__file__).parent.parent
    for model, size in _jobs(sys.argv[1:]):
        overrides = SIZES[model][size]
        name = f"{model}_{size}"
        partition = (
            LARGE_PART if model in H200_ONLY
            else SMALL_PART if size in SMALL_SIZES
            else LARGE_PART
        )
        ov = " ".join(overrides)
        script = HEADER.format(
            partition=partition, cpus=CPUS, mem=MEM, walltime=WALLTIME,
            name=name, dependency="", root=root,
        ) + (
            f"echo '=== Training {name} ==='\n"
            f"python train.py model={model} model_name={name} +model.max_epochs={MAX_EPOCHS} {ov}\n"
            f"echo '=== Evaluating {name} ==='\n"
            f"python eval.py model={model} model_name={name} {ov}\n"
            f"echo '=== Done {name} ==='\n"
        )
        job_id = sbatch(script)
        print(f"Submitted {name} as job {job_id} on {partition}")


if __name__ == "__main__":
    main()
