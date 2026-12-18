"""R16. Ruling out part of a molecule.

A chemist who knows that some atoms do not react, such as a protected group, can
rule them out.  Arrow Flow Matching then offers no move that touches them, and
Discrete FlowER keeps every entry of theirs at its reactant value through every
Euler update.  Both models draw ten candidates per step under the paper's
protocol, on the random test steps of the analysis subset with at least one move,
first freely and then twice under a constraint.

* *Wrong site*.  On the steps whose free top-1 product is wrong, the atoms that
  this product changes and the recorded product leaves alone are ruled out.  The
  recorded product stays reachable, and the share of these steps whose top-1 is
  then right is read.
* *Uninvolved atom*.  On every step, one atom bonded to an atom the recorded
  product changes, and itself left alone by it, is ruled out at random.  The
  share of the steps right when free that the constraint makes wrong is read.

The constrained candidates are checked for validity and conservation, and
Discrete FlowER is also scored after the filter.

Run from the repository root::

    python -m scripts.experiment_exclude                 # every missing job
    python -m scripts.experiment_exclude --run afm       # one job (inside a job)
    python -m scripts.experiment_exclude --report-only   # the table

Outputs in ``outputs/experiment_exclude``: one pickle per model and ``tables.md``.
"""
import random
import sys

import numpy as np
import torch

from models.recon import canonicalize
from scripts.experiment_budget import ranked, steps_of
from scripts.experiment_g8 import FAST_ANY
from scripts.utils import (
    ANALYSIS_MEM, BUDGET, GPU, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, autocast, batches, candidate_flags,
    load_model, load_results, markdown, output_dir, pmap, queued, save_markdown, save_results, step_matrices,
    submit,
)

NAME = "experiment_exclude"
MODELS = ("afm", "flower_discrete")
SETTINGS = ("wrong site", "uninvolved atom")


def changed(pair: tuple[str, str]) -> set[int]:
    """The atoms whose row of the bond--electron matrix differs between a reactant and a mapped product."""
    _, rbe, pbe = step_matrices(*pair)
    return set(np.flatnonzero((rbe != pbe).any(1)).tolist())


def neighbours(task: tuple[str, set[int]]) -> list[int]:
    """The atoms bonded in a reactant to one of ``atoms`` and not among them, for ``task = (reactant, atoms)``."""
    reactant, atoms = task
    _, rbe, _ = step_matrices(reactant, reactant)
    bonded = (rbe - np.diag(np.diag(rbe)))[sorted(atoms)].any(0)
    return sorted(set(np.flatnonzero(bonded).tolist()) - atoms)


@torch.no_grad()
def decode(network, collate, size: int, steps: list, frozen: list[list[int]]) -> list[list[str]]:
    """The mapped candidates of every step with its atoms of ``frozen`` ruled out."""
    out = [[] for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, size):
            mask = torch.zeros(len(group), batch["atom_ids"].shape[1], dtype=torch.bool)
            for row, i in enumerate(group):
                mask[row, frozen[i]] = True
            batch["frozen"] = mask
            for i, found in zip(group, network.mapped_candidates(batch, BUDGET)):
                out[i] = [m for m, _ in found]
            print(f"{sum(map(bool, out))}/{len(steps)}", flush=True)
    return out


def by_frequency(names: list[str]) -> list[str]:
    """The distinct products of some candidates, ranked by frequency as in the paper."""
    return ranked(names, [0.0] * len(names), [1] * len(names))


@torch.no_grad()
def compute(key: str) -> dict:
    """The free candidates of one model and its candidates under both constraints, with their flags."""
    network, collate, cfg = load_model(key, overrides=PAPER_PROTOCOL)
    size = cfg.model.get("eval_batch_size", cfg.eval_batch_size)
    every, products = steps_of("afm")
    recorded = pmap(changed, [s[:2] for s in every], 64)
    keep = [i for i, c in enumerate(recorded) if c]
    steps, products, recorded = [every[i] for i in keep], [products[i] for i in keep], [recorded[i] for i in keep]
    free = decode(network, collate, size, steps, [[] for _ in steps])
    canonical = canonicalize(free)
    first = [by_frequency(c)[0] for c in canonical]
    # A wrong top-1 that the evaluation cannot read changes no atoms it can name.
    wrong = [f not in (p, "") for f, p in zip(first, products)]
    sites = iter(pmap(changed, [(s[0], m[c.index(f)]) for s, m, c, f, w in zip(steps, free, canonical, first, wrong)
                                if w], 64))
    rng = random.Random(0)
    near = pmap(neighbours, list(zip([s[0] for s in steps], recorded)), 64)
    ruled = {"wrong site": [sorted(next(sites) - c) if w else [] for c, w in zip(recorded, wrong)],
             "uninvolved atom": [rng.sample(n, 1) if n else [] for n in near]}
    out = {"product": products, "free": canonical,
           "free_flags": pmap(candidate_flags, [(s[0], c) for s, c in zip(steps, canonical)], 16)}
    for setting, frozen in ruled.items():
        rows = [i for i, f in enumerate(frozen) if f]
        found = canonicalize(decode(network, collate, size, [steps[i] for i in rows], [frozen[i] for i in rows]))
        out[setting] = {"rows": rows, "frozen": [frozen[i] for i in rows], "canonical": found,
                        "flags": pmap(candidate_flags, [(steps[i][0], c) for i, c in zip(rows, found)], 16)}
    return out


def ranks(canonical: list[list[str]], flags: list[list], products: list[str], filtered: bool) -> np.ndarray:
    """The rank of the recorded product among each step's products, :data:`BUDGET` where it is missing."""
    lists = [by_frequency([x for x, f in zip(c, fs) if all(f) or not filtered]) for c, fs in zip(canonical, flags)]
    return np.array([l.index(p) if p in l else BUDGET for l, p in zip(lists, products)])


def report() -> None:
    """Per model and constraint, top-1 and top-10 free and constrained, the share corrected or spoiled, and validity."""
    rows = []
    for model in MODELS:
        result = load_results(NAME, f"{model}.pkl")
        for filtered in (False, True)[: 1 + (model == "flower_discrete")]:
            free = ranks(result["free"], result["free_flags"], result["product"], filtered)
            for setting in SETTINGS:
                part = result[setting]
                products = [result["product"][i] for i in part["rows"]]
                before = free[part["rows"]]
                after = ranks(part["canonical"], part["flags"], products, filtered)
                flags = np.array([f for group in part["flags"] for f in group if all(f) or not filtered])
                changed_share = np.mean(after[before > 0] == 0) if setting == "wrong site" else np.mean(
                    after[before == 0] > 0)
                rows.append([model + " + filter" * filtered, setting, f"{len(products):,}",
                             f"{np.mean(before == 0):.3f} / {np.mean(before < BUDGET):.3f}",
                             f"{np.mean(after == 0):.3f} / {np.mean(after < BUDGET):.3f}", f"{changed_share:.3f}",
                             f"{flags[:, 0].mean():.4f}", f"{flags.all(1).mean():.4f}"])
    text = ("### Ruling out atoms, top-1 / top-10\n\n"
            + markdown(["model", "ruled out", "steps", "free", "constrained", "corrected or spoiled", "valid",
                        "valid and conserving"], rows))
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
