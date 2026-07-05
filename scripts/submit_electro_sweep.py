#!/usr/bin/env python3
"""Submit the faithful fixed-parity ELECTRO sweep: cache prep + 6 GPU probes."""
import subprocess, sys
from pathlib import Path

ELECTRO = [f"electro_f{i}" for i in range(1, 7)]
ROOT = Path(__file__).parent.parent
MEM = "128000"

def sbatch(script):
    r = subprocess.run(["sbatch", "--parsable"], input=script, capture_output=True, text=True)
    if r.returncode != 0: sys.exit(f"sbatch failed: {r.stderr or r.stdout}")
    return r.stdout.strip()

HEAD = """#!/bin/bash
#SBATCH --partition={part}
#SBATCH --cpus-per-task=16
#SBATCH --mem={mem}
{gres}#SBATCH --job-name={name}
#SBATCH --output=outputs/logs/{name}_%j.out
{dep}
set -e
cd {root}
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic
export PYTHONPATH=.
export PYTORCH_ALLOC_CONF=expandable_segments:True
"""

def main():
    prep = HEAD.format(part="amdfast", mem=MEM, gres="", name="mech_prep_e", dep="", root=ROOT) + \
        "python scripts/prep_caches.py\n"
    pid = sbatch(prep); print(f"prep: {pid}")
    for m in ELECTRO:
        s = HEAD.format(part="amdgpufast", mem=MEM, gres="#SBATCH --gres=gpu:1\n",
                        name=f"mech_{m}", dep=f"#SBATCH --dependency=afterok:{pid}", root=ROOT) + (
            f"echo '=== Training {m} ==='\npython train.py model={m}\n"
            f"echo '=== Eval {m} (val) ==='\npython eval.py model={m} data.eval_split=val data.test_limit=8000\n"
            f"echo '=== Done {m} ==='\n")
        print(f"{m}: {sbatch(s)}")
    # Relaunch the faithful-reactron confirmatory run (previous one died on a bad override).
    rf = HEAD.format(part="h200", mem=MEM, gres="#SBATCH --gres=gpu:1\n",
                     name="mech_reactron_faithful_final", dep="", root=ROOT) + (
        "rm -f outputs/runs/reactron_faithful/checkpoints/last.ckpt\n"
        "echo '=== Training reactron_faithful (final) ==='\npython train.py model=reactron_faithful +model.max_epochs=20\n"
        "echo '=== Eval reactron_faithful (full test) ==='\npython eval.py model=reactron_faithful\n"
        "echo '=== Done reactron_faithful_final ==='\n")
    print(f"reactron_faithful_final: {sbatch(rf)}")

if __name__ == "__main__": main()
