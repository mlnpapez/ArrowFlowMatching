"""Quick benchmark of collate throughput for each model (CPU, single process)."""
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

classes = {
    "flower": CollateFlower,
    "electro": CollateElectro,
    "reactron": CollateReactron,
    "graph2smiles": CollateGraph2SMILES,
    "molecular_transformer": CollateMolecularTransformer,
    "mechlm": CollateMechLM,
}

print(f"{'model':24s} {'train(s)':>9s} {'eval(s)':>9s} {'train/s':>9s} {'eval/s':>9s}")
for name, cls in classes.items():
    batches = [steps[i:i + BATCH] for i in range(0, len(steps), BATCH)]
    res = {}
    for mode, coll in (("train", cls(eval_mode=False)), ("eval", cls(eval_mode=True))):
        t0 = time.perf_counter()
        for b in batches:
            coll(b)
        res[mode] = time.perf_counter() - t0
    print(f"{name:24s} {res['train']:9.3f} {res['eval']:9.3f} "
          f"{N/res['train']:9.1f} {N/res['eval']:9.1f}")
