"""Pathway search: what a candidate that breaks conservation costs a recursive roll-out.

Paper outputs
-------------
* Table 14, the recursive pathway search on 3000 test pathways, with the expansions, evaluations and time of
  every run.
* The ``pathways within 10 expansions / evaluations each`` row of Table 5.

Every run repeats the recursive pathway metric of the paper (:func:`utils.rollout_accuracy`)
on the same :data:`PATHWAYS` test pathways the evaluation draws, with the counters
that the roll-out keeps: the states it expands, those among them whose step broke
the composition of its parent, the number of expansions after which a pathway was
first solved at rank one, and the pathways solved by a branch whose every step kept
the composition of its parent.  :class:`Timed` adds the network evaluations and
the wall-clock time the model spends, and every run goes to the same GPU type, the V100.

A run whose key ends in :data:`FILTER` wraps its model in :class:`Filtered`, which
draws :data:`DRAWS` chains per state, keeps those that are valid and keep the
state's counts, and ranks the first ten of them by frequency.  Its cost counts the
chains a sequential sampler draws until ten pass, :data:`DRAWS` at most.  A run whose
key ends in :data:`SCORED` ranks the products of every state by the model's own
probability of the best trajectory to each: the exact probability for Arrow Flow
Matching, and the probability its last head gives the chain's endpoint for Discrete FlowER.
A run whose key ends in :data:`BEAM` decodes Arrow Flow Matching by beam search, which its
factorisation over moves allows, and ranks the products by their marginal probability.
These runs are split into :data:`SHARDS` jobs over the pathways, each job's key ending
in :data:`PART` and its shard, and the report merges them and sums their times.

Run from the repository root::

    python -m scripts.experiment_13                     # every missing run, then the report
    python -m scripts.experiment_13 --run afm           # one run (inside a job)
    python -m scripts.experiment_13 --report-only       # the tables

Outputs in ``outputs/experiment_13``: one pickle per run and ``tables.md``.
"""
import os
import sys
import time

import numpy as np
import torch

from data import read_steps
from arrow_flow_matching.recon import passes, rank_mapped
from scripts.utils import (
    ANALYSIS_MEM, DATA_ROOT, FILTER, GPU, INCREMENT, ORDER, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, SEARCH,
    count_rows, family,
    load_model, load_results, markdown, output_dir, queued, save_markdown, save_results, submit,
)
from utils import build_pathways, rollout_accuracy

NAME = "experiment_13"
#: Pathways and seed of the subsample, as ``configs/default_eval.yaml`` sets them.
PATHWAYS = 3000
SEED = 0
#: Chains a filtered model draws per state.
DRAWS = 20
#: Suffix of a run whose every state ranks its products by the model's own probability of each.
SCORED = "_scored"
#: Suffix of a run of Arrow Flow Matching that decodes by beam search and ranks by marginal probability.
BEAM = "_beam"
RUNS = ("afm", f"afm{ORDER}", "flower_discrete", f"flower_discrete{FILTER}", "flower", f"flower{FILTER}", f"afm{SCORED}",
        f"flower_discrete{SCORED}", f"afm{BEAM}", f"afm{INCREMENT}", f"afm{INCREMENT}{FILTER}")
#: The decoding overrides of each suffix, sampling ranked by frequency for the rest.
PROTOCOLS = {SCORED: ("model.decode=sample", "model.ranking=score"), BEAM: ("model.decode=beam", "model.ranking=marginal")}
#: Jobs the pathways of a run ranked by probability are split into, each key ending in ``PART`` and the shard.
SHARDS = 4
PART = "_part"
#: Expansion budgets at which the top-1 pathway accuracy is read.
BUDGETS = (5, 10, 20, 50)


class Timed:
    """A model whose calls are timed and whose network evaluations, those of ``network``, are counted.

    ``share`` is the part of the drawn chains a sequential sampler would have
    needed, one for an unfiltered model.
    """

    def __init__(self, model, network, key: str):
        self.model = model
        self.device = network.device
        self.rows = count_rows(network, key)
        self.seconds = 0.0

    def predict_mapped(self, batch: dict, width: int) -> list[list[tuple[str, float]]]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = self.model.predict_mapped(batch, width)
        torch.cuda.synchronize()
        self.seconds += time.perf_counter() - start
        return out

    def costs(self) -> dict:
        share = self.model.needed / self.model.drawn if isinstance(self.model, Filtered) else 1.0
        return {"rollout_evaluations": self.rows[0] * share, "rollout_seconds": self.seconds * share,
                "gpu": torch.cuda.get_device_name()}


class Filtered:
    """A model whose candidates pass the validity and conservation checks.

    It draws :data:`DRAWS` chains per state, keeps those that are valid and keep the
    state's electron, heavy-atom and proton counts, and ranks the first ``width`` of
    them as the model ranks its own.  ``needed`` counts the chains a sequential
    sampler would have drawn until ``width`` passed, and ``drawn`` those drawn.
    """

    def __init__(self, network):
        self.network = network
        self.device = network.device
        self.needed = 0
        self.drawn = 0

    def predict_mapped(self, batch: dict, width: int) -> list[list[tuple[str, float]]]:
        groups = self.network.mapped_candidates(batch, DRAWS)
        passing = [np.flatnonzero(passes(r, g)) for r, g in zip(batch["reactants"], groups)]
        self.needed += sum(int(p[width - 1]) + 1 if len(p) >= width else DRAWS for p in passing)
        self.drawn += DRAWS * len(groups)
        kept = [[group[k] for k in p[:width]] for group, p in zip(groups, passing)]
        return rank_mapped(kept, self.network.aggregate, self.network.hparams.rank_length_penalty)


@torch.no_grad()
def search(job: str) -> dict:
    """Roll out the pathways of one job with one model, filtered or not, and record its costs."""
    run, _, part = job.partition(PART)
    key = run.removesuffix(FILTER).removesuffix(SCORED).removesuffix(BEAM)
    protocol = next((v for s, v in PROTOCOLS.items() if run.endswith(s)), PAPER_PROTOCOL)
    network, collate, _ = load_model(key, overrides=protocol)
    pathways = build_pathways(read_steps(os.path.join(DATA_ROOT, "test.txt")), PATHWAYS, SEED)
    pathways = pathways[int(part)::SHARDS] if part else pathways
    model = Timed(Filtered(network) if run.endswith(FILTER) else network, network, key)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = rollout_accuracy(model, collate, pathways)
    return {**result, **model.costs()}


LABELS = {"afm": "Arrow Flow Matching", "flower_discrete": "Discrete FlowER", "flower": "Continuous FlowER"}


def label(run: str) -> str:
    """The row label of a run."""
    return (LABELS[family(run)] + ", random orders" * (ORDER in run) + ", unit increments" * (INCREMENT in run)
            + " + filter + resample" * run.endswith(FILTER) + ", ranked by its probability" * run.endswith(SCORED)
            + ", beam search" * run.endswith(BEAM))


def jobs(run: str) -> list[str]:
    """The jobs of a run: the run itself, or its :data:`SHARDS` parts for a run ranked by probability."""
    return [f"{run}{PART}{k}" for k in range(SHARDS)] if run.endswith(tuple(PROTOCOLS)) else [run]


def merged(parts: list[dict]) -> dict:
    """The results of the parts of a run as one.

    The accuracy curves are averaged with the parts' pathways as weights, the
    per-pathway lists concatenated and the counts and costs summed.
    """
    sizes = np.array([len(p["rollout_expansions"]) for p in parts])
    curve = lambda k: (np.array([p[k] for p in parts]) * sizes[:, None]).sum(0) / sizes.sum()
    lists = lambda k: [x for p in parts for x in p[k]]
    return {k: curve(k).tolist() if k.startswith("pathway_accuracy") else lists(k)
            if isinstance(parts[0][k], list) else parts[0][k] if isinstance(parts[0][k], str)
            else sum(p[k] for p in parts) for k in parts[0]}


def report() -> None:
    """Pathway accuracy, search cost and wasted expansions of every run on disk."""
    done = {run: merged([load_results(NAME, f"{j}.pkl") for j in jobs(run)]) for run in RUNS
            if all((output_dir(NAME) / f"{j}.pkl").exists() for j in jobs(run))}
    rows = []
    for run, r in done.items():
        expansions = np.array(r["rollout_expansions"])
        cost = np.array(r["rollout_cost_top1"])
        solved = cost >= 0
        rows.append([label(run), f"{r['pathway_accuracy'][0]:.4f}", f"{r['pathway_accuracy_clean'][0]:.4f}",
                     f"{r['pathway_accuracy'][9]:.4f}"]
                    + [f"{np.mean(solved & (cost <= b)):.4f}" for b in BUDGETS]
                    + [f"{expansions.mean():.1f}", f"{np.sum(r['rollout_flawed_expansions']) / expansions.sum():.4f}",
                       f"{r['rollout_flawed_candidates'] / r['rollout_candidates']:.4f}",
                       f"{1000 * solved.sum() / expansions.sum():.1f}",
                       f"{r['rollout_evaluations'] / expansions.sum():.1f}",
                       f"{1000 * r['rollout_seconds'] / expansions.sum():.1f}",
                       f"{1e6 * solved.sum() / r['rollout_evaluations']:.1f}",
                       f"{solved.sum() / r['rollout_seconds'] * 60:.1f}", r["gpu"]])
    text = (f"### Recursive pathway search on {PATHWAYS} test pathways\n\n" + markdown(
        ["model", "path@1", "clean path@1", "path@10"] + [f"path@1 within {b} expansions" for b in BUDGETS]
        + ["expansions/pathway", "expansions on broken states", "broken candidates", "solved per 1000 expansions",
           "evaluations/expansion", "ms/expansion", "solved per 10^6 evaluations", "solved per GPU-minute", "GPU"],
        rows))
    save_markdown(NAME, "tables.md", text)
    print(text)


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        run = sys.argv[2]
        save_results(NAME, search(run), f"{run}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    waiting = queued()
    for job in [j for run in RUNS for j in jobs(run)]:
        if not (output_dir(NAME) / f"{job}.pkl").exists() and f"{NAME}_{job}" not in waiting:
            submitted = submit(f"{NAME}_{job}", SEARCH, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {job}\n", gres=GPU)
            print(f"Submitted {job} as job {submitted}")


if __name__ == "__main__":
    main()
