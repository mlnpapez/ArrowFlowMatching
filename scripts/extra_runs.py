"""The extra checkpoints the paper's tables need beside the width sweep.

Two groups of runs are trained here, both at the smallest width, because several
experiments read them and none owns them.

* *Random orders*.  Arrow Flow Matching trained with the moves of every training
  step ordered afresh in each batch (:class:`models.afm.CollateAFM` with
  ``random_order``), so that the bridge is a distribution over orders, one run per
  training seed (:data:`scripts.experiment_9.ORDERS`).  These are the
  ``random orders`` rows of Tables 2, 3, 4 and 5 and of the appendix tables.
* *Short steps*.  Arrow Flow Matching and Discrete FlowER retrained on the
  training and validation steps with at most :data:`SHORT` moves of the bridge,
  92% of the training split, with the recipe of ``configs/model/afm.yaml`` on the
  GPUs of :data:`DEVICES` at its effective batch.  They are scored on a seeded
  sample of the test steps with more moves, which is the ``longer steps`` block of
  Table 35 and the ``longer steps`` row of Table 20.

Run from the repository root::

    python -m scripts.extra_runs           # every missing training, then its scoring job
    python -m scripts.extra_runs --masks   # the masks of the short steps (inside a job)

Outputs in ``outputs/extra_runs``: ``split.npz`` (the masks the short-step
trainings read through ``data.split``) and ``split.pkl`` (the longer test steps
and their products).
"""
import os
import random
import sys

import numpy as np

from arrow_flow_matching.chem import canonical_match_smiles
from data import read_steps
from scripts.experiment_9 import EULER, LENGTH, MATCHED, MATCHED_STEPS, NAME as COST, ORDERS, TIMING
from scripts.experiment_5 import AFM_CONFIG, FAST_ANY, MASKS_FLAG, PAIR, PART_STEPS, SPLITS, done, recipe, signature
from scripts.utils import (
    ANALYSIS_CPU, ANALYSIS_MEM, DATA_ROOT, GPU, ROOT, RUN_FLAG, SIZES, TIMED, model_overrides, output_dir, pmap,
    queued, run_name, save_results, submit, submit_multi_gpu,
)

NAME = "extra_runs"
#: The most moves of a training or validation step of the short-step runs.
SHORT = 5
SPLIT_PATH = output_dir(NAME) / "split.npz"
#: GPUs of each short-step training, on the H200, whose memory holds the larger
#: per-GPU batch, so that both trainings fit the per-user limit of five GPUs.
DEVICES = {"afm": 3, "flower_discrete": 2}
TRAIN_QUEUE = ("h200fast", "4:00:00")


def moves(pair: tuple[str, str]) -> int:
    """Moves of the bridge of a mapped step, or -1 for a step without decomposition."""
    found = signature(pair)
    return -1 if found is None else len(found)


def masks() -> None:
    """The training and validation masks, and a seeded sample of the longer test steps with their products."""
    steps = {split: read_steps(os.path.join(DATA_ROOT, f"{split}.txt")) for split in SPLITS}
    counts = {split: np.array(pmap(moves, [s[:2] for s in steps[split]], 256)) for split in SPLITS}
    np.savez(SPLIT_PATH, **{split: counts[split] <= SHORT for split in ("train", "val")})
    longer = np.flatnonzero(counts["test"] > SHORT).tolist()
    picked = sorted(random.Random(0).sample(longer, min(PART_STEPS, len(longer))))
    test = [steps["test"][i] for i in picked]
    save_results(NAME, {"test": test, "product": pmap(canonical_match_smiles, [s[1] for s in test], 256),
                        "moves": counts["test"][picked], "kept": {s: float((counts[s] <= SHORT).mean()) for s in SPLITS},
                        "pool": len(longer)}, "split.pkl")


def cost_job(key: str, queue: tuple[str, str], after: str) -> str:
    """Submit one job of ``experiment_9``, which scores and times a checkpoint."""
    return submit(f"{COST}_{key}", queue, ANALYSIS_MEM, f"python -m scripts.{COST} {RUN_FLAG} {key}\n",
                  gres=GPU, after=after)


def submit_orders(waiting: set[str]) -> None:
    """Submit every missing random-order training and the job that scores it."""
    for seed, key in enumerate(ORDERS):
        run = run_name(key)
        if (ROOT / "outputs" / "runs" / run / "checkpoints" / "best.ckpt").exists() or f"{run}_train" in waiting:
            continue
        command = f"python train.py {model_overrides(key)} model_name={run} seed={seed}"
        trained = submit_multi_gpu(f"{run}_train", command, AFM_CONFIG.devices)
        print(f"Submitted the training of {run} and its scoring as job {cost_job(key, FAST_ANY, trained)}")


def train_command(model: str) -> str:
    """The training on the short steps: the recipe of the pair on the GPUs of :data:`DEVICES` at its effective batch."""
    shared = [o for o in recipe(model, AFM_CONFIG.max_epochs) if not o.startswith(("++model.devices", "++model.batch_size"))]
    return (f"python train.py model={model} model_name={model}_nano{LENGTH} {' '.join(SIZES[model]['nano'])} seed=0 "
            f"{' '.join(shared)} ++model.devices={DEVICES[model]} "
            f"++model.batch_size={AFM_CONFIG.batch_size * AFM_CONFIG.devices // DEVICES[model]} "
            f"+data.split={SPLIT_PATH.relative_to(ROOT)}")


def submit_short_steps() -> None:
    """Submit the masks, the trainings of the pair, and the jobs of ``experiment_9`` that score them."""
    made = "" if SPLIT_PATH.exists() else submit(f"{NAME}_masks", ANALYSIS_CPU, ANALYSIS_MEM,
                                                 f"python -m scripts.{NAME} {MASKS_FLAG}\n")
    scored = {}
    for model in PAIR:
        trained = "" if done(f"{model}_nano{LENGTH}") else submit_multi_gpu(
            f"{NAME}_{model}_train", train_command(model), DEVICES[model], made, queue=TRAIN_QUEUE)
        scored[model] = cost_job(f"{model}{LENGTH}", FAST_ANY, trained)
    for steps in MATCHED_STEPS:
        cost_job(f"flower_discrete{LENGTH}{EULER}{steps}{MATCHED}", FAST_ANY, ":".join(scored.values()))
    cost_job(f"{TIMING}{LENGTH}", TIMED, ":".join(scored.values()))
    print(f"Submitted the trainings and the jobs of {COST} on the steps longer than {SHORT} moves")


def main() -> None:
    if sys.argv[1:] == [MASKS_FLAG]:
        masks()
        return
    submit_orders(queued())
    submit_short_steps()


if __name__ == "__main__":
    main()
