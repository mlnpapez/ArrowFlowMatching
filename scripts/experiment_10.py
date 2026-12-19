"""Steering a mechanism from one fixed arrow, and the what-if arrow.

Paper outputs
-------------
* Table 21, one recorded arrow fixed: the rows of Arrow Flow Matching come from the *steering* stage and
  those of Discrete FlowER from the *editing* stage.
* Table 22, forced arrows that lead to a product the data never record, from the editing stage.

Both stages read the random test steps of the analysis subset whose recorded
mechanism has at least one move.

*Steering*.  Arrow Flow Matching draws ten trajectories per step twice, once as in
Table 2 and once with every trajectory starting from a move of the recorded
mechanism, chosen at random among those that can come first.  Both
decodes rank their products by frequency, and the forced candidates are checked
for validity and conservation.  Each step also records whether the fixed move is
the one the cached greedy order puts first, the order the paper's model is trained
along.  One job per key of :data:`STEER_MODELS`, the paper's model and the model
trained along random admissible orders.

*Editing*.  A chemist edits a mechanism by fixing an arrow and asking for the
product that follows.  Arrow Flow Matching answers by starting its trajectories
from that move.  Discrete FlowER can answer only by rejection: it draws chains,
keeps those that pass the filter, decomposes the change from the reactant to each
product into moves (:func:`scripts.utils.change_moves`), and keeps the products
whose moves contain the fixed one, ranked by frequency.  Two edits are made, the
*recorded arrow* of the steering stage and the *what-if arrow*, the second most
probable first move of the paper's Arrow Flow Matching, after which it decodes
greedily as in ``experiment_7``.  Discrete FlowER draws :data:`DRAWS` chains per
step once, and the first ``k`` of them serve every budget of :data:`CHAINS`.

Run from the repository root::

    python -m scripts.experiment_10                     # every missing job
    python -m scripts.experiment_10 --run steer_afm     # one steering job (inside a job)
    python -m scripts.experiment_10 --run edit          # the editing job (inside a job)
    python -m scripts.experiment_10 --order             # the editing job of the random-order model
    python -m scripts.experiment_10 --report-only       # the tables

Outputs in ``outputs/experiment_10``: ``steer_<model>.pkl``, ``edit.pkl`` and
``tables.md``; the editing stage of the random-order model writes to
``outputs/experiment_10_order``.
"""
import sys

import numpy as np
import torch

from arrow_flow_matching.chem import canonical_match_smiles
from models.afm import SYMMETRIC
from arrow_flow_matching.recon import canonicalize
from scripts.experiment_9 import ranked, steps_of
from scripts.dump import afm_candidates
from scripts.experiment_5 import FAST_ANY
from scripts.utils import (
    AFM, ANALYSIS_MEM, BUDGET, GPU, ORDER_FLAG, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, VARIANT, afm_trace,
    autocast, batches, candidate_flags, change_moves, load_model, load_results, load_truth, markdown, output_dir,
    pmap, queued, random_part, save_markdown, save_results, step_matrices, submit,
)

NAME = "experiment_10"
#: Prefix of a steering job, followed by its model key.
STEER = "steer_"
#: The editing job, which scores both models on both edits.
EDIT = "edit"
#: The two decodes of the steering stage: free, and started from the fixed move.
DECODES = ("free", "forced")
#: The models steered, each from the move of the recorded mechanism.
STEER_MODELS = {"afm": "trained along the greedy order", "afm_order": "trained along random orders"}
#: Chains of Discrete FlowER drawn per step in the editing stage.
DRAWS = 100
#: Chain budgets whose decomposed products are searched for the fixed move.
CHAINS = (3, 10, 30, 100)


# ---------------------------------------------------------------------------
# Steering: one recorded arrow fixed
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_steer(model: str) -> dict:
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


def steer_table() -> str:
    """Per model, top-1 and top-10 of both decodes overall and by whether the fixed move comes first greedily."""
    rows, notes = [], []
    for model, label in STEER_MODELS.items():
        results = load_results(NAME, f"{STEER}{model}.pkl")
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
    return ("### Steering on the random test steps with at least one move, top-1 / top-10\n\n"
            + markdown(["model", "decode", "all", "fixed move first greedily", "another fixed move"], rows)
            + "\n" + "\n\n".join(notes) + "\n")


# ---------------------------------------------------------------------------
# Editing: the recorded arrow and the what-if arrow, against Discrete FlowER
# ---------------------------------------------------------------------------

def normal(move) -> tuple[int, int, int]:
    """A move as a hashable triple, the atoms of a symmetric kind in increasing order."""
    kind, i, j = (int(v) for v in move)
    return (kind, min(i, j), max(i, j)) if SYMMETRIC[kind] else (kind, i, j)


def moves_of(task: tuple[str, str]) -> frozenset | None:
    """The moves of the change from a reactant to a mapped product, None when it has none or does not parse."""
    reactant, mapped = task
    matrices = step_matrices(reactant, mapped) if canonical_match_smiles(mapped) else None
    found = change_moves(matrices[1], matrices[2]) if matrices else None
    return None if found is None else frozenset(map(normal, found))


@torch.no_grad()
def afm_edits(steps: list) -> dict:
    """Per step the recorded move fixed and the free and steered candidates, and the what-if move and product."""
    order, collate, cfg = load_model("afm_order", overrides=(*PAPER_PROTOCOL, "model.collate_fn.random_order=true"))
    paper, plain, _ = load_model(AFM, overrides=PAPER_PROTOCOL)
    # The traced roll-outs vary in shape, and an analysis script leaves the encoder
    # uncompiled, which spares a recompilation per shape.
    size = cfg.model.get("eval_batch_size", cfg.eval_batch_size)
    out = {k: [None] * len(steps) for k in ("fixed", "free", "steered", "whatif", "whatif_product")}
    with autocast():
        for (group, batch), (_, greedy) in zip(batches(steps, collate, size), batches(steps, plain, size)):
            free = order.mapped_candidates(batch, BUDGET)
            batch["forced"] = batch["move_count"] > 0
            steered = order.mapped_candidates(batch, BUDGET)
            traces = afm_trace(paper, greedy, 1, forced=1)
            whatif = afm_candidates(greedy, traces)
            for k, i in enumerate(group):
                out["fixed"][i] = normal(batch["moves"][k, 0].tolist())
                out["free"][i], out["steered"][i] = free[k], steered[k]
                # A greedy roll-out that never stops falls back to the reactant and keeps no move.
                out["whatif"][i] = next(map(normal, traces[k][0]["moves"]), None)
                out["whatif_product"][i] = canonical_match_smiles(whatif[k][0][0]) if whatif[k][0][0] else ""
            print(f"afm {group[-1] + 1}/{len(steps)}", flush=True)
    return out


@torch.no_grad()
def flower_chains(steps: list) -> list[list[str]]:
    """:data:`DRAWS` mapped candidates of Discrete FlowER per step."""
    network, collate, cfg = load_model("flower_discrete", overrides=PAPER_PROTOCOL)
    out = [[] for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, cfg.model.get("eval_batch_size", cfg.eval_batch_size)):
            for i, found in zip(group, network.mapped_candidates(batch, DRAWS)):
                out[i] = [m for m, _ in found]
            print(f"flower_discrete {group[-1] + 1}/{len(steps)}", flush=True)
    return out


def compute_edit() -> dict:
    """Both edits of both models on the random test steps with at least one move."""
    truth = load_truth()
    chosen = [i for i, (s, ref) in enumerate(zip(truth["steps"], truth["reference"])) if random_part(s) and ref]
    steps = [truth["steps"][i] for i in chosen]
    afm = afm_edits(steps)
    chains = flower_chains(steps)
    distinct = sorted({(s[0], m) for s, ms in zip(steps, chains) for m in ms})
    decomposed = dict(zip(distinct, pmap(moves_of, distinct, 64)))
    canonical = canonicalize(chains)
    return {
        **{k: v for k, v in afm.items() if k not in ("free", "steered")},
        **{f"afm_{k}": canonicalize([[m for m, _ in c] for c in afm[k]]) for k in ("free", "steered")},
        "flower": canonical,
        "flower_moves": [[decomposed[(s[0], m)] for m in ms] for s, ms in zip(steps, chains)],
        "flower_flags": pmap(candidate_flags, [(s[0], c) for s, c in zip(steps, canonical)], 16),
        "recorded_moves": pmap(moves_of, [s[:2] for s in steps], 64),
        "product": [truth["product"][i] for i in chosen], "branches": [truth["branches"][i] for i in chosen],
    }


def rank_of(products: list[str], target: str) -> int:
    """Rank of ``target`` among products ranked by frequency, :data:`BUDGET` when missing."""
    found = ranked(products, [0.0] * len(products), [1] * len(products))
    return found.index(target) if target in found else BUDGET


def rejected(r: dict, i: int, move: tuple, k: int) -> list[str]:
    """The products of the first ``k`` chains of Discrete FlowER that pass the filter and contain ``move``."""
    return [c for c, f, m in zip(r["flower"][i][:k], r["flower_flags"][i][:k], r["flower_moves"][i][:k])
            if all(f) and m is not None and move in m]


def edit_tables(r: dict) -> str:
    """Top-1 / top-10 of the recorded edit and the reach of the what-if edit, for both models."""
    n = len(r["product"])
    agree = np.mean([m is not None and r["fixed"][i] in m for i, m in enumerate(r["recorded_moves"])])
    free = np.array([rank_of(r["afm_free"][i], r["product"][i]) for i in range(n)])
    rows = [["Arrow Flow Matching, free", f"{np.mean(free == 0):.4f}", f"{np.mean(free < BUDGET):.4f}", "1", ""]]
    steered = np.array([rank_of(r["afm_steered"][i], r["product"][i]) for i in range(n)])
    rows.append(["Arrow Flow Matching, recorded arrow fixed", f"{np.mean(steered == 0):.4f}",
                 f"{np.mean(steered < BUDGET):.4f}", "1", f"{np.mean(steered[free > 0] == 0):.4f}"])
    flower_free = np.array([rank_of([c for c, f in zip(r["flower"][i][:BUDGET], r["flower_flags"][i][:BUDGET])
                                     if all(f)], r["product"][i]) for i in range(n)])
    rows.append(["Discrete FlowER + filter, free", f"{np.mean(flower_free == 0):.4f}",
                 f"{np.mean(flower_free < BUDGET):.4f}", "1", ""])
    for k in CHAINS:
        kept = [rejected(r, i, r["fixed"][i], k) for i in range(n)]
        rank = np.array([rank_of(c, r["product"][i]) for i, c in enumerate(kept)])
        rows.append([f"Discrete FlowER + filter + decomposition, {k} chains", f"{np.mean(rank == 0):.4f}",
                     f"{np.mean(rank < BUDGET):.4f}", f"{np.mean([bool(c) for c in kept]):.4f}",
                     f"{np.mean(rank[flower_free > 0] == 0):.4f}"])
    text = (f"### Recorded arrow fixed, {n} random test steps with at least one move\n\n"
            + markdown(["model", "top-1", "top-10", "steps with a candidate", "top-1 where free top-1 is wrong"], rows)
            + f"\nThe fixed move is in the decomposition of the recorded product on {agree:.4f} of the steps.\n")
    product = r["whatif_product"]
    edited = np.array([m is not None for m in r["whatif"]])
    recorded = np.array([p == g for p, g in zip(product, r["product"])])
    branch = np.array([p in b and p != g for p, b, g in zip(product, r["branches"], r["product"])])
    whatif_rows = []
    for name, keep in (("all", edited), ("product recorded for the reactant", edited & (recorded | branch)),
                       ("another recorded product", edited & branch), ("new product", edited & ~(recorded | branch))):
        cells = [name, str(keep.sum())]
        for k in CHAINS:
            cells.append(f"{np.mean([bool(rejected(r, i, r['whatif'][i], k)) for i in np.flatnonzero(keep)]):.4f} / "
                         f"{np.mean([product[i] in r['flower'][i][:k] for i in np.flatnonzero(keep)]):.4f}")
        whatif_rows.append(cells)
    return text + ("\n### What-if arrow: the second most probable first move of Arrow Flow Matching\n\n"
                   f"Arrow Flow Matching's product is the recorded product on {recorded.mean():.4f} of the steps and "
                   f"another recorded product on {branch.mean():.4f}.  Per budget of Discrete FlowER chains: the share "
                   "of steps with a filtered chain whose decomposition contains the what-if move / with a chain that "
                   "reaches Arrow Flow Matching's what-if product.\n\n"
                   + markdown(["Arrow Flow Matching's what-if product", "steps", *(f"{k} chains" for k in CHAINS)],
                              whatif_rows))


# ---------------------------------------------------------------------------
# The two stages under one command line
# ---------------------------------------------------------------------------

#: Where the editing stage keeps its results: the random-order model writes beside the paper's.
EDIT_OUT = NAME + VARIANT


def report() -> None:
    """Both tables, from whichever stages are on disk."""
    text = steer_table() if (output_dir(NAME) / f"{STEER}afm.pkl").exists() else ""
    text += edit_tables(load_results(EDIT_OUT, f"{EDIT}.pkl"))
    save_markdown(EDIT_OUT, "tables.md", text)
    print(text)


def run(key: str) -> None:
    """Compute one stage and store it."""
    if key == EDIT:
        save_results(EDIT_OUT, compute_edit(), f"{EDIT}.pkl")
        return
    save_results(NAME, compute_steer(key.removeprefix(STEER)), f"{key}.pkl")


def submit_missing() -> None:
    """Submit every stage whose results are missing: one steering job per model and the editing job."""
    waiting = queued()
    pending = [(NAME, f"{STEER}{m}") for m in STEER_MODELS] * (not VARIANT) + [(EDIT_OUT, EDIT)]
    for folder, key in pending:
        if (output_dir(folder) / f"{key}.pkl").exists() or f"{folder}_{key}" in waiting:
            continue
        job = submit(f"{folder}_{key}", FAST_ANY, ANALYSIS_MEM,
                     f"python -m scripts.{NAME} {RUN_FLAG} {key} {ORDER_FLAG * bool(VARIANT)}\n", gres=GPU)
        print(f"Submitted {key} as job {job}")


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        run(sys.argv[2])
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    submit_missing()


if __name__ == "__main__":
    main()
