"""E3. Steering a mechanism: one move of the recorded mechanism fixed, the rest completed by the model.

On the random test steps of the analysis subset whose recorded mechanism has at
least one move, Arrow Flow Matching draws ten trajectories per step twice, once as
in the paper and once with every trajectory starting from a move of the recorded
mechanism, chosen at random among those that can come first.  This is the edit a
chemist makes by fixing one arrow, and the model completes the mechanism from it.
Both decodes rank their products by frequency, as the paper does, and the forced
candidates are checked for validity and conservation.  Each step also records
whether the fixed move is the one the cached greedy order puts first, which is
the order the paper's model is trained along.  One job per key of :data:`MODELS`,
the paper's model and the one trained along random admissible orders.

Run from the repository root::

    python -m scripts.experiment_steer                 # every missing job
    python -m scripts.experiment_steer --run afm       # one job (inside a job)
    python -m scripts.experiment_steer --report-only   # the table

Outputs in ``outputs/experiment_steer``: one pickle per model and ``tables.md``.
"""
import sys

import numpy as np
import torch

from models.recon import canonicalize
from scripts.experiment_budget import ranked, steps_of
from scripts.experiment_g8 import FAST_ANY
from scripts.utils import (
    ANALYSIS_MEM, BUDGET, GPU, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, autocast, batches, candidate_flags,
    load_model, load_results, markdown, output_dir, pmap, queued, save_markdown, save_results, submit,
)

NAME = "experiment_steer"
DECODES = ("free", "forced")
MODELS = {"afm": "trained along the greedy order", "afm_order": "trained along random orders"}


@torch.no_grad()
def compute(model: str) -> dict:
    """The candidates of both decodes per step, which steps were forced and how, and the forced flags."""
    steps, products = steps_of("afm")
    network, collate, cfg = load_model(model, overrides=(*PAPER_PROTOCOL, "model.collate_fn.random_order=true"))
    greedy = load_model(model, overrides=PAPER_PROTOCOL)[1]
    size = cfg.model.get("eval_batch_size", cfg.eval_batch_size)
    out = {d: [[] for _ in steps] for d in DECODES}
    forced, canonical_first = [False] * len(steps), [False] * len(steps)
    with autocast():
        for (group, batch), (_, cached) in zip(batches(steps, collate, size), batches(steps, greedy, size)):
            free = network.mapped_candidates(batch, BUDGET)
            batch["forced"] = batch["move_count"] > 0
            steered = network.mapped_candidates(batch, BUDGET)
            same = (batch["moves"][:, 0] == cached["moves"][:, 0]).all(1)
            for k, i in enumerate(group):
                out["free"][i], out["forced"][i] = free[k], steered[k]
                forced[i], canonical_first[i] = bool(batch["forced"][k]), bool(same[k])
            print(f"{sum(map(bool, out['free']))}/{len(steps)}", flush=True)
    canonical = {d: canonicalize([[m for m, _ in c] for c in out[d]]) for d in DECODES}
    return {"product": products, "forced": forced, "canonical_first": canonical_first, "canonical": canonical,
            "logp": {d: [[s.logp for _, s in c] for c in out[d]] for d in DECODES},
            "length": {d: [[s.length for _, s in c] for c in out[d]] for d in DECODES},
            "flags": pmap(candidate_flags, [(s[0], c) for s, c in zip(steps, canonical["forced"])], 16)}


def hits(results: dict, decode: str, keep: np.ndarray) -> np.ndarray:
    """The rank of the recorded product among a decode's products, :data:`BUDGET` where it is missing."""
    lists = [ranked(results["canonical"][decode][i], results["logp"][decode][i], results["length"][decode][i])
             for i in keep]
    return np.array([l.index(results["product"][i]) if results["product"][i] in l else BUDGET
                     for l, i in zip(lists, keep)])


def report() -> None:
    """Per model, top-1 and top-10 of both decodes overall and by whether the fixed move comes first greedily."""
    rows, notes = [], []
    for model, label in MODELS.items():
        results = load_results(NAME, f"{model}.pkl")
        keep = np.flatnonzero(results["forced"])
        first = np.array(results["canonical_first"])[keep]
        rank = {d: hits(results, d, keep) for d in DECODES}
        for d in DECODES:
            rows.append([label, d, *(f"{np.mean(rank[d][m] == 0):.4f} / {np.mean(rank[d][m] < BUDGET):.4f}"
                                     for m in (slice(None), first, ~first))])
        wrong = rank["free"] > 0
        flags = np.array([f for i in keep for f in results["flags"][i]])
        notes.append(f"{label}: {len(keep)} steps, fixed move first in the greedy order on {first.mean():.4f}.  "
                     f"Top-1 wrong when free, right when forced {np.mean(rank['forced'][wrong] == 0):.4f} of "
                     f"{wrong.sum()}.  Right when free, wrong when forced {np.mean(rank['forced'][~wrong] > 0):.4f} "
                     f"of {(~wrong).sum()}.  Forced candidates valid {flags[:, 0].mean():.6f}, keeping all four "
                     f"counts {flags.all(1).mean():.6f}.")
    text = ("### Steering on the random test steps with at least one move, top-1 / top-10\n\n"
            + markdown(["model", "decode", "all", "fixed move first greedily", "another fixed move"], rows)
            + "\n" + "\n\n".join(notes) + "\n")
    save_markdown(NAME, "tables.md", text)
    print(text)


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        save_results(NAME, compute(sys.argv[2]), f"{sys.argv[2]}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    waiting = queued()
    for model in MODELS:
        if (output_dir(NAME) / f"{model}.pkl").exists() or f"{NAME}_{model}" in waiting:
            continue
        job = submit(f"{NAME}_{model}", FAST_ANY, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {model}\n",
                     gres=GPU)
        print(f"Submitted {model} as job {job}")


if __name__ == "__main__":
    main()
