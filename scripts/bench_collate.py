"""Quick benchmark of collate throughput for each model (CPU, single process).

Run via SLURM: srun -p amdfast --cpus-per-task=16 --mem=128000 python scripts/bench_collate.py
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import read_steps
from models.utils import (
    CollateFlower, CollateElectro, CollateReactron,
    CollateGraph2SMILES, CollateMolecularTransformer, CollateMechLM,
)

N = 4000
BATCH = 32
steps = read_steps("data/flower_new_dataset/train.txt", limit=N)
print(f"loaded {len(steps)} steps")

collates = {
    "flower": CollateFlower(),
    "electro": CollateElectro(),
    "reactron": CollateReactron(),
    "graph2smiles": CollateGraph2SMILES(),
    "molecular_transformer": CollateMolecularTransformer(),
    "mechlm": CollateMechLM(),
}

for name, coll in collates.items():
    batches = [steps[i:i + BATCH] for i in range(0, len(steps), BATCH)]
    t0 = time.perf_counter()
    for b in batches:
        coll(b)
    dt = time.perf_counter() - t0
    print(f"{name:24s} {dt:7.3f}s  {len(steps)/dt:8.1f} steps/s")
