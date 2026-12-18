"""R8. Arrow Flow Matching trained along random admissible orders of the moves.

The paper trains every step along one greedy admissible order of its moves.  These
runs train the nano model with the recipe of ``configs/model/afm.yaml``, ordering
the moves of every training step afresh in each batch
(:class:`models.afm.CollateAFM` with ``random_order``), so that the bridge is a
distribution over orders.  One run per training seed, each scored by
``experiment_budget`` under its key of :data:`scripts.experiment_budget.ORDERS`.

Run from the repository root::

    python -m scripts.experiment_order     # every missing training chain, then its scoring job
"""
from scripts.experiment_budget import NAME as BUDGET_NAME, ORDERS
from scripts.experiment_g8 import AFM_CONFIG, FAST_ANY
from scripts.utils import ANALYSIS_MEM, GPU, ROOT, RUN_FLAG, model_overrides, queued, run_name, submit, submit_multi_gpu


def main() -> None:
    waiting = queued()
    for seed, key in enumerate(ORDERS):
        run = run_name(key)
        if (ROOT / "outputs" / "runs" / run / "checkpoints" / "best.ckpt").exists() or f"{run}_train" in waiting:
            continue
        command = f"python train.py {model_overrides(key)} model_name={run} seed={seed}"
        trained = submit_multi_gpu(f"{run}_train", command, AFM_CONFIG.devices)
        job = submit(f"{BUDGET_NAME}_{key}", FAST_ANY, ANALYSIS_MEM, f"python -m scripts.{BUDGET_NAME} {RUN_FLAG} {key}\n",
                     gres=GPU, after=trained)
        print(f"Submitted the training of {run} and its scoring as job {job}")


if __name__ == "__main__":
    main()
