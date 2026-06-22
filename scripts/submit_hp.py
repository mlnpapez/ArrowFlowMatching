#!/usr/bin/env python3
"""Fan out one h200 SLURM job per (model, schedule-setting) probe.

Each job runs ``scripts/hp_search.py`` for a single setting, so the whole grid
sweeps in parallel.  Results land in ``outputs/exp/`` for offline comparison.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent

# (label, lr_mult, warmup, schedule).  ``warmup=None`` keeps the config default.
SETTINGS = [
    ("base_noam", 1.0, None, "noam"),
    ("cos_1x_w1000", 1.0, 1000, "cosine"),
    ("cos_2x_w1000", 2.0, 1000, "cosine"),
    ("cos_3x_w1000", 3.0, 1000, "cosine"),
    ("cos_5x_w1000", 5.0, 1000, "cosine"),
    ("cos_3x_w500", 3.0, 500, "cosine"),
    ("cos_2x_w2000", 2.0, 2000, "cosine"),
    ("noam_3x_w1000", 3.0, 1000, "noam"),
]

# Per-model probe budget: slow language models run fewer steps on less data.
MODELS = {
    "reactron": (4000, 80000),
    "electro": (4000, 80000),
    "molecular_transformer": (4000, 80000),
    "graph2smiles": (4000, 80000),
    "mecht5": (1500, 40000),
}


def submit(model: str, label: str, lr_mult: float, warmup, schedule: str, steps: int, subsample: int) -> None:
    """Submit one probe job for ``model`` under one schedule setting."""
    warmup_arg = f"--warmup {warmup}" if warmup is not None else ""
    job = f"""#!/bin/bash
#SBATCH --partition=h200
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --job-name=hp_{model}_{label}
#SBATCH --output=outputs/exp/hp_{model}_{label}_%j.out
set -e
cd {ROOT}
source ~/.bashrc
export PYTHONPATH=.
export PYTORCH_ALLOC_CONF=expandable_segments:True
python scripts/hp_search.py {model} --lr-mult {lr_mult} {warmup_arg} \
    --schedule {schedule} --steps {steps} --subsample {subsample} --log-every 250
"""
    result = subprocess.run(["sbatch", "--parsable"], input=job, capture_output=True, text=True)
    print(f"{model:22s} {label:14s} -> {result.stdout.strip() or result.stderr.strip()}")


if __name__ == "__main__":
    (ROOT / "outputs" / "exp").mkdir(parents=True, exist_ok=True)
    for model, (steps, subsample) in MODELS.items():
        for label, lr_mult, warmup, schedule in SETTINGS:
            submit(model, label, lr_mult, warmup, schedule, steps, subsample)
