#!/usr/bin/env python3
"""Fan out one h200 SLURM job per model to measure training throughput.

Each job runs ``scripts/bench.py`` for a single model; results land in
``outputs/bench/`` as a one-line ``RESULT`` record for offline tabulation.

Usage::

    python scripts/submit_bench.py                 # all models
    python scripts/submit_bench.py mechllama mecht5 # a subset
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

ALL_MODELS = [
    "mechllama",
    "mecht5",
    "flower",
    "electro",
    "reactron",
    "molecular_transformer",
    "graph2smiles",
]


def submit(model: str) -> None:
    """Submit one throughput-benchmark job for ``model``."""
    job = f"""#!/bin/bash
#SBATCH --partition=h200
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --job-name=bench_{model}
#SBATCH --output=outputs/bench/bench_{model}_%j.out
set -e
cd {ROOT}
source ~/.bashrc
export PYTHONPATH=.
export PYTORCH_ALLOC_CONF=expandable_segments:True
python scripts/bench.py {model} --warmup 50 --measure 150 --subsample 150000
"""
    result = subprocess.run(["sbatch", "--parsable"], input=job, capture_output=True, text=True)
    print(f"{model:24s} -> {result.stdout.strip() or result.stderr.strip()}")


if __name__ == "__main__":
    models = sys.argv[1:] or ALL_MODELS
    (ROOT / "outputs" / "bench").mkdir(parents=True, exist_ok=True)
    for model in models:
        submit(model)
