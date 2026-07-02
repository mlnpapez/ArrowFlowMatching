#!/usr/bin/env python3
"""Submit one train+eval SLURM job per model."""

import subprocess
import sys
from pathlib import Path

MODELS = [
    "flower",
    # "flower_large",
    "electro",
    "reactron",
    "reactron_faithful",
    "molecular_transformer",
    "graph2smiles",
    # "graph2smiles_h",
    "mecht5",
    "mechllama",
]

PARTITION = "h200"
CPUS = 16
MEM = "128000"


def submit(model: str) -> None:
    """Submit a train-then-eval job for ``model``.

    Parameters
    ----------
    model : str
        Hydra model config name.
    """
    job_script = f"""#!/bin/bash
#SBATCH --partition={PARTITION}
#SBATCH --cpus-per-task={CPUS}
#SBATCH --mem={MEM}
#SBATCH --gres=gpu:1
#SBATCH --job-name=mech_{model}
#SBATCH --output=outputs/logs/mech_{model}_%j.out

set -e
cd {Path(__file__).parent.parent}
# sbatch runs a non-login, non-interactive shell in which ~/.bashrc early-returns
# before the conda-init block, so ``conda activate`` fails ("run conda init").
# Source the conda profile explicitly, then activate the project env.
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic

export PYTHONPATH=.
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== Training {model} ==="
python train.py model={model}

echo "=== Evaluating {model} ==="
python eval.py model={model}

echo "=== Done {model} ==="
"""
    # Submit the job script via stdin to sbatch (-) and capture output/errors.
    result = subprocess.run(
        ["sbatch", "--parsable"],
        input=job_script,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        err = result.stderr.strip() or result.stdout.strip()
        print(f"Failed to submit {model}: {err}")
        return
    job_id = result.stdout.strip()
    print(f"Submitted {model} as job {job_id}")


if __name__ == "__main__":
    selected = sys.argv[1:] if len(sys.argv) > 1 else MODELS
    for model in selected:
        submit(model)
