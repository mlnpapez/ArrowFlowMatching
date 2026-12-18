"""Does the model's probability of a recorded step flag a combination of arrows it never saw?

Paper outputs
-------------
* Table 24, the AUROC with which a low probability separates held-out from seen test steps.
* The ``novelty AUROC`` row of Table 5.

The checkpoints of ``experiment_5`` are trained without a tenth of the move
signatures, with the training seeds of :data:`SEEDS`.  Each scores the 10,000 seen
and the 10,000 held-out test steps of that split by its own probability of the
recorded step: Arrow Flow Matching by the exact probability of the recorded
mechanism along the order it is trained on, and Discrete FlowER by the
probability the last head of its chains gives the recorded product, averaged over
:data:`scripts.utils.BUDGET` chains, as in ``experiment_11``.  A lower
probability should mark a held-out step.  The score is read whole and per
decision, divided by the moves of the recorded mechanism and its stop, so that a
longer mechanism is not marked for its length alone.  The report reads the AUROC
of each score for held-out against seen, with a bootstrap interval over the
steps, and the same for the checkpoints trained on all data, which see every
signature.

Run from the repository root::

    python -m scripts.experiment_12                    # every missing job
    python -m scripts.experiment_12 --run afm_g8_s1    # one checkpoint (inside a job)
    python -m scripts.experiment_12 --report-only      # the table

Outputs in ``outputs/experiment_12``: ``steps.pkl``, one pickle per checkpoint and ``tables.md``.
"""
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.experiment_11 import flower_scores
from scripts.experiment_5 import FAST_ANY, SEEDS, done, seeded
from scripts.utils import (
    ANALYSIS_MEM, GPU, ORDER, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, family, load_model, load_results, markdown,
    output_dir, queued, run_name, save_markdown, save_results, submit, trajectories,
)

NAME = "experiment_12"
MODELS = ("afm", f"afm{ORDER}", "flower_discrete")
#: Every checkpoint scored: each training seed on the split, and the one trained on all data.
KEYS = tuple(k for m in MODELS for k in (*(seeded(f"{m}_g8", s) for s in SEEDS), m))
DRAWS = 2000


def steps() -> tuple[list, np.ndarray]:
    """The test steps of the split, seen and then held-out, and which are held out."""
    split = load_results("experiment_5", "split.pkl")
    seen = len(split["parts"]["seen"])
    return split["test"], np.arange(len(split["test"])) >= seen


def score(key: str) -> dict:
    """The log-probability one checkpoint gives each recorded step, and the decisions of its recorded mechanism."""
    network, collate, cfg = load_model(key, overrides=PAPER_PROTOCOL)
    size = cfg.model.get("eval_batch_size", cfg.eval_batch_size)
    test = steps()[0]
    if family(key) == "afm":
        moves, logp = trajectories(network, collate, test, size)
        return {"logp": [float(d.sum()) for d in logp], "decisions": [len(m) + 1 for m in moves]}
    return {"logp": [s[0][0] for s in flower_scores(network, collate, size, test, [[s[1]] for s in test])[1]]}


def auroc(held: np.ndarray, logp: np.ndarray) -> tuple[float, float, float]:
    """AUROC of the negative log-probability for held-out against seen, and its 95% bootstrap interval."""
    finite = np.where(np.isfinite(logp), logp, logp[np.isfinite(logp)].min() - 1)
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(held), len(held)) for _ in range(DRAWS)]
    spread = np.percentile([roc_auc_score(held[d], -finite[d]) for d in draws], (2.5, 97.5))
    return roc_auc_score(held, -finite), *spread


def report() -> None:
    """Per checkpoint and score, the AUROC with its interval and the median log-probability of each part."""
    held = steps()[1]
    results = {k: load_results(NAME, f"{k}.pkl") for k in KEYS if (output_dir(NAME) / f"{k}.pkl").exists()}
    # The decisions of the recorded mechanism are a property of the step, read from Arrow Flow Matching.
    decisions = np.array(results["afm"]["decisions"])
    rows = []
    for key, r in results.items():
        logp = np.array(r["logp"])
        for name, value in (("whole", logp), ("per decision", logp / decisions)):
            low = auroc(held, value)
            rows.append([key, name, f"{low[0]:.4f} [{low[1]:.4f}, {low[2]:.4f}]", f"{np.median(value[~held]):.3f}",
                         f"{np.median(value[held]):.3f}"])
    text = (f"### Held-out against seen move signatures, {held.sum()} and {(~held).sum()} test steps\n\n"
            + markdown(["checkpoint", "score", "AUROC [95% interval]", "median, seen", "median, held-out"], rows))
    save_markdown(NAME, "tables.md", text)
    print(text)


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        save_results(NAME, score(sys.argv[2]), f"{sys.argv[2]}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    waiting = queued()
    for key in KEYS:
        run = run_name(key)
        if (output_dir(NAME) / f"{key}.pkl").exists() or f"{NAME}_{key}" in waiting or not done(run):
            continue
        job = submit(f"{NAME}_{key}", FAST_ANY, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {key}\n", gres=GPU)
        print(f"Submitted {key} as job {job}")


if __name__ == "__main__":
    main()
