"""R14. Steps longer than any seen in training.

Arrow Flow Matching builds a step from moves, so a step with more moves is a
longer composition of moves it knows.  Discrete FlowER predicts the end state of
the step at once, so a step with more moves is an end state further from the
reactant than any it saw.  The controlled pair (``experiment_g8``) is retrained
with the recipe of ``configs/model/afm.yaml`` on the training and validation
steps with at most :data:`SHORT` moves of the bridge, 92% of the training split.
Each run takes the GPUs of :data:`DEVICES`, so that both fit the per-user limit
of five GPUs at once, with the per-GPU batch raised to keep the recipe's
effective batch, rate, warmup and epochs.
Both models then predict a random sample of the test steps with more moves, the
condition ``_len`` of ``experiment_budget``, which also filters, resamples,
matches the evaluations and times them as in the other conditions.

Run from the repository root::

    python -m scripts.experiment_length           # the masks, the trainings and their jobs of experiment_budget
    python -m scripts.experiment_length --masks   # the masks and the test steps (inside a job)

Outputs in ``outputs/experiment_length``: ``split.npz`` (the masks the trainings
read through ``data.split``) and ``split.pkl`` (the test steps and their products).
"""
import os
import random
import sys

import numpy as np

from chem import canonical_match_smiles
from data import read_steps
from scripts.experiment_budget import LENGTH, MATCHED, MATCHED_STEPS, EULER, NAME as BUDGET_NAME, TIMING
from scripts.experiment_g8 import AFM_CONFIG, FAST_ANY, MASKS_FLAG, PAIR, PART_STEPS, SPLITS, done, recipe, signature
from scripts.utils import (
    ANALYSIS_CPU, ANALYSIS_MEM, DATA_ROOT, GPU, ROOT, RUN_FLAG, SIZES, TIMED, output_dir, pmap, save_results, submit,
    submit_multi_gpu,
)

NAME = "experiment_length"
#: The most moves of a training or validation step.
SHORT = 5
SPLIT_PATH = output_dir(NAME) / "split.npz"
#: GPUs of each training, on the H200, whose memory holds the larger per-GPU batch.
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


def train_command(model: str) -> str:
    """The training on the short steps: the recipe of the pair on the GPUs of :data:`DEVICES` at its effective batch."""
    shared = [o for o in recipe(model, AFM_CONFIG.max_epochs) if not o.startswith(("++model.devices", "++model.batch_size"))]
    return (f"python train.py model={model} model_name={model}_nano{LENGTH} {' '.join(SIZES[model]['nano'])} seed=0 "
            f"{' '.join(shared)} ++model.devices={DEVICES[model]} "
            f"++model.batch_size={AFM_CONFIG.batch_size * AFM_CONFIG.devices // DEVICES[model]} "
            f"+data.split={SPLIT_PATH.relative_to(ROOT)}")


def budget_job(key: str, queue: tuple[str, str], after: str) -> str:
    """Submit one job of ``experiment_budget``."""
    return submit(f"{BUDGET_NAME}_{key}", queue, ANALYSIS_MEM, f"python -m scripts.{BUDGET_NAME} {RUN_FLAG} {key}\n",
                  gres=GPU, after=after)


def submit_missing() -> None:
    """Submit the masks, the trainings of the pair, and the jobs of ``experiment_budget`` that score them."""
    made = "" if SPLIT_PATH.exists() else submit(f"{NAME}_masks", ANALYSIS_CPU, ANALYSIS_MEM,
                                                 f"python -m scripts.{NAME} {MASKS_FLAG}\n")
    scored = {}
    for model in PAIR:
        trained = "" if done(f"{model}_nano{LENGTH}") else submit_multi_gpu(
            f"{NAME}_{model}_train", train_command(model), DEVICES[model], made, queue=TRAIN_QUEUE)
        scored[model] = budget_job(f"{model}{LENGTH}", FAST_ANY, trained)
    for steps in MATCHED_STEPS:
        budget_job(f"flower_discrete{LENGTH}{EULER}{steps}{MATCHED}", FAST_ANY, ":".join(scored.values()))
    budget_job(f"{TIMING}{LENGTH}", TIMED, ":".join(scored.values()))
    print(f"Submitted the trainings and the jobs of {BUDGET_NAME} on the steps longer than {SHORT} moves")


if __name__ == "__main__":
    if sys.argv[1:] == [MASKS_FLAG]:
        masks()
    else:
        submit_missing()
