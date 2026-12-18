"""R5. Are the intermediate states of the move bridge molecules a chemist would draw?

On the random part of the analysis subset every step is written as the ordered
moves of the training bridge (:func:`models.afm.decompose`).  The states between
the reactant and the product are read twice.

* *Moves*: every prefix of the ordered moves, the states the network is trained
  on and the sampler visits.
* *Arrows*: the moves merged into the arrows a chemist draws
  (:func:`scripts.utils.chemist_form`), which joins the two halves of a bond
  migration, and the arrows applied one at a time in the order of their first
  move.

A state is a valid molecule when every atom has a local state the table accepts,
the condition under which the chain may stop.

Run from the repository root::

    python -m scripts.experiment_states                 # submit one CPU job
    python -m scripts.experiment_states --report-only   # the table

Outputs in ``outputs/experiment_states``: ``results.pkl`` and ``tables.md``.
"""
from collections import Counter

import numpy as np

from models.afm import BOND_TO_LONE, COLLIGATION, HOMOLYSIS, LONE_TO_BOND, in_sector
from scripts.utils import (
    ANALYSIS_CPU, BB, _EXPANSION, apply_arrows, chemist_form, experiment, load_truth, markdown, pmap, prefix_states,
    random_part, save_markdown, step_matrices,
)

NAME = "experiment_states"
#: Cores of the job.
CORES = 32


def position(arrow: tuple, moves: list[tuple]) -> int:
    """Where the first move of an arrow stands in the ordered moves, the atoms of a single-electron move unordered."""
    kind, i, j = _EXPANSION[arrow[0]](*arrow[1:])[0]
    return next(k for k, m in enumerate(moves)
                if m == (kind, i, j) or (kind in (HOMOLYSIS, COLLIGATION) and m == (kind, j, i)))


def read(task: tuple) -> dict:
    """Whether each intermediate state of one step lies in the sector, by moves and by arrows."""
    (reactant, product, _), moves = task
    ids, rbe, _ = step_matrices(reactant, product)
    arrows = sorted(chemist_form(moves).elements(), key=lambda a: position(a, moves))
    by_arrows = [apply_arrows(rbe, Counter(arrows[:k])) for k in range(1, len(arrows))]
    return {"moves": [in_sector(x, ids) for x in prefix_states(rbe, moves)[1:-1]],
            "arrows": [in_sector(x, ids) for x in by_arrows],
            "migrations": sum(a[0] == BB for a in arrows), "pair_moves": sum(m[0] in (BOND_TO_LONE, LONE_TO_BOND)
                                                                            for m in moves)}


def compute() -> list[dict]:
    """The reading of every step of the random part whose bridge has an intermediate state."""
    truth = load_truth()
    tasks = [(s, m) for s, m in zip(truth["steps"], truth["reference"]) if random_part(s) and m and len(m) > 1]
    return pmap(read, tasks, 16)


def report(results: list[dict]) -> None:
    """Share of intermediate states, and of steps, whose every atom the table accepts."""
    rows = []
    for level in ("moves", "arrows"):
        states = [v for r in results for v in r[level]]
        stepped = [r[level] for r in results if r[level]]
        rows.append([level, str(len(stepped)), str(len(states)), f"{np.mean(states):.4f}",
                     f"{np.mean([all(s) for s in stepped]):.4f}"])
    text = ("### Intermediate states of the move bridge, random test steps with two moves or more\n\n"
            + markdown(["read by", "steps with an intermediate state", "intermediate states", "states valid",
                        "steps with every state valid"], rows)
            + f"\nSteps: {len(results)}. Bond migrations among their arrows: "
              f"{sum(r['migrations'] for r in results)}, pair moves: {sum(r['pair_moves'] for r in results)}.\n")
    save_markdown(NAME, "tables.md", text)
    print(text)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU, cpus=CORES)
