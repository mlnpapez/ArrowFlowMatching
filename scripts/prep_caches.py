"""Pre-build the featurization caches and train-filter masks for the sweep.

The CollateReactronFaithful featurization changed (typed arrows), so its stale
caches must be deleted before running this; CollateElectro's cache is unchanged
and only gains a keep-mask sidecar.  Building once here avoids the concurrent
cache-build race when several sweep jobs start together.

Run on a CPU node::

    python scripts/prep_caches.py
"""

import os

from data import FeaturizedDataset, _cache_path, load_steps
from models.utils import CollateElectro, CollateReactronFaithful

ROOT = "data/flower_new_dataset"
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def main() -> None:
    for collate_cls in (CollateReactronFaithful, CollateElectro):
        collate = collate_cls(eval_mode=False)
        tag = collate_cls.__name__
        for split, key in (("val", ()), ("train", (None, None, 0))):
            steps = load_steps(os.path.join(ROOT, f"{split}.txt"))
            path = _cache_path(ROOT, split, tag, (tag, *key))
            trainable = collate_cls.trainable if split == "train" else None
            print(f"building {tag} {split} cache ({len(steps)} steps) -> {path}", flush=True)
            ds = FeaturizedDataset(steps, collate.featurize, path, WORKERS, trainable)
            print(f"  done: {len(ds)} usable records", flush=True)


if __name__ == "__main__":
    main()
