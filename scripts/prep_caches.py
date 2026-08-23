"""Pre-build the featurization caches and train-filter masks for the sweep.

Building the caches once, here, avoids the concurrent cache-build race when
several sweep jobs start together, and keeps the (hours-long, CPU-bound) RDKit
work off the GPU partitions.  Name the collates to build on the command line;
with no arguments every collate listed in :data:`COLLATES` is built.

Run on a CPU node::

    srun -p amdfast --cpus-per-task=16 --mem=128000 python scripts/prep_caches.py
"""

import os
import sys

from data import FeaturizedDataset, _cache_path, load_steps
from models.flower_cons import CollateConstrained
from models.utils import CollateElectro, CollateReactronFaithful

ROOT = "data/flower_new_dataset"
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))

#: The collates whose featurisation is expensive enough to be worth pre-building.
COLLATES = (CollateConstrained, CollateReactronFaithful, CollateElectro)


def main() -> None:
    wanted = set(sys.argv[1:])
    for collate_cls in COLLATES:
        tag = collate_cls.__name__
        if wanted and tag not in wanted:
            continue
        collate = collate_cls(eval_mode=False)
        for split, key in (("val", ()), ("train", (None, None, 0))):
            steps = load_steps(os.path.join(ROOT, f"{split}.txt"))
            path = _cache_path(ROOT, split, tag, (tag, *key))
            trainable = collate_cls.trainable if split == "train" else None
            print(f"building {tag} {split} cache ({len(steps)} steps) -> {path}", flush=True)
            ds = FeaturizedDataset(steps, collate.featurize, path, WORKERS, trainable)
            print(f"  done: {len(ds)} usable records", flush=True)


if __name__ == "__main__":
    main()
