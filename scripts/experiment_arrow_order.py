"""R13. The order of a step's arrows, as PMechDB records it and as Arrow Flow Matching draws it.

PMechDB writes the arrows of a polar step as a sequence.  Each arrow has a source,
an atom whose lone pair or a bond whose pair moves, and a sink, the atom the pair
reaches.  The sequence follows the flow of electrons when every arrow starts where
the previous one ends.  For every PMechDB step with two arrows or more, this
experiment checks whether the recorded sequence follows the flow and whether it is
the only ordering of its arrows that does, in which case the order carries no
information beyond the set.  On the polar steps of Table 3 with two arrows or more
whose top-1 arrows of Arrow Flow Matching equal the chemist's
(``experiment_i1``), it checks the same of the sequence the trajectory draws, each
arrow placed at its first move.  On every polar step of Table 3 with two arrows or
more, it checks whether the top-1 arrows of each model as trained form one chain
along the flow, for every seed of :data:`scripts.utils.ARROW_SEEDS`: Arrow Flow
Matching in the order it draws them, and the products decomposed in
``experiment_posthoc`` in their best order.

Run from the repository root::

    python -m scripts.experiment_arrow_order                 # submit
    python -m scripts.experiment_arrow_order --report-only   # the table

Outputs in ``outputs/experiment_arrow_order``: ``results.pkl`` and ``tables.md``.
"""
import ast
import itertools

import numpy as np
import pandas as pd

from models.afm import BOND_TO_LONE, LONE_TO_BOND
from scripts.experiment_chemist_arrows import PMECHDB
from scripts.experiment_i1 import exact, top1_moves
from scripts.experiment_posthoc import LABELS as FLOWER_LABELS, NAME as POSTHOC, TAILS
from scripts.utils import (
    AFM, ANALYSIS_CPU, ARROW_SEEDS, BA, BB, CHEMIST_GROUPS, LB, chemist_form, experiment, load_dump, load_results,
    load_truth, markdown, save_markdown, seeded, VARIANT,
)

NAME = "experiment_arrow_order"
#: Atoms an arrow's pair leaves and the atom it reaches, per kind of chemist arrow.
SOURCE = {LB: lambda a: {a[1]}, BA: lambda a: {a[1], a[2]}, BB: lambda a: {a[1], a[2]}}
SINK = {LB: lambda a: a[2], BA: lambda a: a[2], BB: lambda a: a[3]}
#: The moves of the alphabet each kind of arrow is written with.
MOVES = {LB: lambda a: [(LONE_TO_BOND, a[1], a[2])], BA: lambda a: [(BOND_TO_LONE, a[1], a[2])],
         BB: lambda a: [(BOND_TO_LONE, a[1], a[2]), (LONE_TO_BOND, a[2], a[3])]}


def code_atoms(end: int | tuple) -> set:
    """The atoms of one end of a PMechDB arrow, an atom or a bond."""
    return {end} if isinstance(end, int) else set(end)


def code_flows(arrows: tuple) -> bool:
    """Whether a sequence of PMechDB arrows follows the flow of electrons."""
    return all(code_atoms(a[1]) & code_atoms(b[0]) for a, b in zip(arrows, arrows[1:]))


def drawn_order(moves: list[tuple]) -> list[tuple]:
    """The chemist arrows of a move sequence, each placed at its first move."""
    position = {}
    for k, move in enumerate(moves):
        position.setdefault(tuple(move), k)
    arrows = chemist_form([tuple(m) for m in moves]).elements()
    return sorted(arrows, key=lambda a: min(position[m] for m in MOVES[a[0]](a)))


def flows(arrows: list[tuple]) -> bool:
    """Whether a sequence of chemist arrows follows the flow of electrons."""
    return all(SINK[a[0]](a) in SOURCE[b[0]](b) for a, b in zip(arrows, arrows[1:]))


def ordered(arrows: tuple, follows) -> tuple[bool, bool]:
    """Whether a sequence of arrows follows the flow by ``follows``, and whether no other order of them does."""
    return follows(arrows), sum(map(follows, itertools.permutations(arrows))) == 1


def chain(arrows: list[tuple], orders) -> bool:
    """Whether arrows, all moving pairs and at least one, follow the flow of electrons in one of ``orders(arrows)``."""
    return bool(arrows) and all(a[0] in SINK for a in arrows) and any(map(flows, orders(arrows)))


def own_order(moves: list[tuple]) -> bool:
    """Whether the top-1 arrows of Arrow Flow Matching, all moving pairs, follow the flow in the order it draws them."""
    return chain(list(chemist_form([tuple(m) for m in moves]).elements()), lambda _: [drawn_order(moves)])


def compute() -> dict:
    """Per PMechDB step and per Table 3 step of Arrow Flow Matching, whether its sequence flows and is the only one."""
    table = pd.concat(pd.read_parquet(PMECHDB / f"{split}.parquet") for split in ("train", "val", "test"))
    codes = [tuple(ast.literal_eval(p) for p in code.split(";"))
             for code in table["mech_smi_ori"].str.split("|").str[-1] if ";" in code]
    i1 = load_results("experiment_i1" + VARIANT)
    polar = next(tags for name, tags in CHEMIST_GROUPS if name.startswith("polar"))
    right = [i for i, (_, _, tag) in enumerate(i1["steps"])
             if tag in polar and sum(i1["drawn"][i].values()) >= 2 and i1["afm_moves"][i]
             and exact(i1["arrows"][AFM][i], i1["drawn"][i], i1["classes"][i])]
    multi = [i for i, (_, _, tag) in enumerate(i1["steps"]) if tag in polar and sum(i1["drawn"][i].values()) >= 2]
    posthoc = load_results(POSTHOC)
    position = {s: i for i, s in enumerate(load_truth()["steps"])}
    index = [position[s] for s in i1["steps"]]
    # Per seed, the top-1 moves of Arrow Flow Matching and the decomposed top-1 arrows of each FlowER model.
    moves = [top1_moves(load_dump(seeded(AFM, s)), index) for s in ARROW_SEEDS]
    decomposed = {"recorded product, decomposed": [posthoc["oracle"]] * len(ARROW_SEEDS)} | {
        f"{label}{' + filter + resample' * bool(tail)}, decomposed": [posthoc[f"{seeded(model, s)}{tail}/top1"]
                                                                     for s in ARROW_SEEDS]
        for model, label in FLOWER_LABELS.items() for tail in TAILS}
    return {"recorded": [ordered(c, code_flows) for c in codes],
            "afm": [ordered(tuple(drawn_order(i1["afm_moves"][i])), flows) for i in right],
            "chain": {"Arrow Flow Matching, own moves": [[own_order(m[i]) for i in multi] for m in moves]}
            | {name: [[chain(list(f[i].elements()) if f[i] else [], itertools.permutations) for i in multi]
                      for f in found] for name, found in decomposed.items()}}


def report(results: dict) -> None:
    """The share of sequences along the flow of electrons, and of those that are the only order along it."""
    rows = [[name, f"{len(results[key]):,}", *(f"{v:.3f}" for v in np.mean(results[key], axis=0))]
            for name, key in (("PMechDB, recorded", "recorded"), ("Arrow Flow Matching, top-1, arrows correct", "afm"))]
    text = ("### Polar steps with two arrows or more\n\n"
            + markdown(["sequence", "steps", "along the flow", "the only order along the flow"], rows)
            + "\n### Top-1 arrows of every polar step of Table 3 with two arrows or more, one chain along the flow, "
            + f"mean over seeds {', '.join(map(str, ARROW_SEEDS))}\n\n"
            + markdown(["arrows", "steps", "along the flow (%)"],
                       [[name, str(len(v[0])), f"{100 * np.mean(v):.1f}"] for name, v in results["chain"].items()]))
    save_markdown(NAME + VARIANT, "tables.md", text)
    print(text)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
