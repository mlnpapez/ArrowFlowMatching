"""R18. Editing a mechanism: Arrow Flow Matching against Discrete FlowER with a filter and post-hoc decomposition.

A chemist edits a mechanism by fixing an arrow and asking for the product that
follows.  Arrow Flow Matching answers by starting its trajectories from that
move.  Discrete FlowER can answer only by rejection: it draws chains, keeps those
that pass the filter, decomposes the change from the reactant to each product
into moves (:func:`scripts.utils.change_moves`), and keeps the products whose
moves contain the fixed one, ranked by frequency.

Two edits are made on every random test step of the analysis subset with at least
one move, the steps of ``experiment_steer``.

* *Recorded arrow*.  One move of the recorded mechanism, chosen at random among
  those that can come first, as in ``experiment_steer``.  Arrow Flow Matching
  trained along random orders draws :data:`BUDGET` trajectories from it.
* *What-if arrow*.  The second most probable first move of the paper's Arrow Flow
  Matching, after which it decodes greedily, as in ``experiment_i2``.

Discrete FlowER draws :data:`DRAWS` chains per step once, and the first ``k`` of
them serve every budget of :data:`CHAINS`.

Run from the repository root::

    python -m scripts.experiment_edit                 # submit
    python -m scripts.experiment_edit --report-only   # the tables

Outputs in ``outputs/experiment_edit``: ``results.pkl`` and ``tables.md``.
"""
import numpy as np
import torch

from chem import canonical_match_smiles
from models.afm import SYMMETRIC
from models.recon import canonicalize
from scripts.experiment_budget import ranked, steps_of
from scripts.experiment_dump import afm_candidates
from scripts.experiment_g8 import FAST_ANY
from scripts.utils import (
    AFM, BUDGET, GPU, PAPER_PROTOCOL, afm_trace, autocast, batches, candidate_flags, change_moves, experiment, load_model,
    load_truth, markdown, pmap, random_part, save_markdown, step_matrices, VARIANT,
)

NAME = "experiment_edit"
DRAWS = 100
#: Chains of Discrete FlowER per step whose decomposed products are searched for the fixed move.
CHAINS = (3, 10, 30, 100)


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
    # The traced roll-outs vary in shape, so the uncompiled encoder spares a recompilation per shape, as in experiment_i2.
    paper.encoder = paper.encoder._orig_mod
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


def compute() -> dict:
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


def report(r: dict) -> None:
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
    text += ("\n### What-if arrow: the second most probable first move of Arrow Flow Matching\n\n"
             f"Arrow Flow Matching's product is the recorded product on {recorded.mean():.4f} of the steps and another "
             f"recorded product on {branch.mean():.4f}.  Per budget of Discrete FlowER chains: the share of steps with "
             "a filtered chain whose decomposition contains the what-if move / with a chain that reaches Arrow Flow "
             "Matching's what-if product.\n\n"
             + markdown(["Arrow Flow Matching's what-if product", "steps", *(f"{k} chains" for k in CHAINS)],
                        whatif_rows))
    save_markdown(NAME + VARIANT, "tables.md", text)
    print(text)


if __name__ == "__main__":
    experiment(NAME, compute, report, FAST_ANY, GPU)
