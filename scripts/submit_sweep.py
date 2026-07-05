#!/usr/bin/env python3
"""Submit the electro/reactron correction sweep: cache prep, then 9 GPU probes.

Each GPU job trains a short-horizon variant config and evaluates it on the
validation split (test_limit-capped) so the sweep can be compared on val Top-1.
"""

import subprocess
import sys
from pathlib import Path

#: (model config, partition) — reactron's compiled grid needs NVIDIA; the eager
#: electro/faithful models run on the (larger, emptier) AMD fast partition.
JOBS = [
    ("electro_s1", "amdgpufast"),
    ("electro_s2", "amdgpufast"),
    ("electro_s3", "amdgpufast"),
    ("reactron_faithful_s1", "h200fast"),
    ("reactron_faithful_s2", "h200fast"),
    ("reactron_faithful_s3", "h200fast"),
    ("reactron_s1", "h200fast"),
    ("reactron_s2", "h200fast"),
    ("reactron_s3", "h200fast"),
]

CPUS = 16
MEM = "128000"
EVAL_LIMIT = 8000


def sbatch(job_script: str) -> str:
    """Submit ``job_script`` via stdin and return the job id."""
    result = subprocess.run(
        ["sbatch", "--parsable"], input=job_script, capture_output=True, text=True
    )
    if result.returncode != 0:
        sys.exit(f"sbatch failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


HEADER = """#!/bin/bash
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
{gres}#SBATCH --job-name={name}
#SBATCH --output=outputs/logs/{name}_%j.out
{dependency}
set -e
cd {root}
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic
export PYTHONPATH=.
export PYTORCH_ALLOC_CONF=expandable_segments:True
"""


def main() -> None:
    root = Path(__file__).parent.parent
    prep = HEADER.format(
        partition="amdfast", cpus=32, mem=MEM, gres="", name="mech_prep", dependency="", root=root
    ) + "python scripts/prep_caches.py\n"
    prep_id = sbatch(prep)
    print(f"Submitted cache prep as job {prep_id}")

    for model, partition in JOBS:
        script = HEADER.format(
            partition=partition,
            cpus=CPUS,
            mem=MEM,
            gres="#SBATCH --gres=gpu:1\n",
            name=f"mech_{model}",
            dependency=f"#SBATCH --dependency=afterok:{prep_id}",
            root=root,
        ) + (
            f"echo '=== Training {model} ==='\n"
            f"python train.py model={model}\n"
            f"echo '=== Evaluating {model} (val split) ==='\n"
            f"python eval.py model={model} data.eval_split=val data.test_limit={EVAL_LIMIT}\n"
            f"echo '=== Done {model} ==='\n"
        )
        job_id = sbatch(script)
        print(f"Submitted {model} as job {job_id} on {partition}")


if __name__ == "__main__":
    main()
