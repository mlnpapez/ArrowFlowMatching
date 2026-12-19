"""Counterfactual arrows: edit the first arrow and let the model finish.

Paper outputs
-------------
* Figure 29, where a mechanism ends when its first decision is forced to the second or third choice, as
  ``paper/figs/counterfactual_outcomes.tex``.
* Figure 30, one original and one edited mechanism drawn, as ``paper/figs/counterfactual_examples.tikz``.

A chemist reading a mechanism may ask what happens if the first arrow is drawn
differently.  Arrow Flow Matching can answer, because its trajectory is a
sequence of arrows it can be made to continue from any admissible state.  On test
steps with at least one move, the first move is forced to the second or the third
most probable admissible move, and the rest is decoded greedily.  The resulting
product is compared with the greedy product of the unedited model, with the
recorded product, with the other products the data record for the same reactant,
and with the reactant.  No entrywise model offers this: it has no arrow to edit.

Outputs in ``outputs/experiment_7``: ``counterfactual_outcomes`` (what the edited
trajectories reach) and ``counterfactual_examples`` (one original and one edited
trajectory, drawn, with its TikZ source for the paper).
"""
import random

import numpy as np
import torch

from arrow_flow_matching.chem import canonical_match_smiles
from scripts.dump import afm_candidates
from scripts.utils import (
    AFM, ANALYSIS_GPU, GPU, PAPER_FIGS, SOURCE_TAGS, VARIANT, STACKED_LABELS, Scene, afm_trace, autocast, batches, bootstrap,
    electro_candidates, experiment, load_model, load_truth, prefix_states, save_body, save_drawing, save_figure,
    output_dir, stacked, stacked_rows, step_matrices, trajectory_tikz,
)

NAME = "experiment_7"
#: Steps edited.
STEPS = 5000
#: Ranks of the forced first move, 0 being the unedited greedy trajectory.
RANKS = (0, 1, 2)
#: What an edited trajectory reaches, its legend text and its colour.
OUTCOMES = (
    ("recorded", "the recorded product", "okc"),
    ("branch", "another recorded product", "okc!45"),
    ("original", "the unedited product", "elec"),
    ("reactant", "the reactant", "muted!55"),
    ("other", "another valid product", "nogo"),
    ("invalid", "no valid product", "ink!85"),
)


@torch.no_grad()
def compute() -> dict:
    """Greedy trajectories with the first move forced to each rank."""
    truth = load_truth()
    pool = [i for i, (s, ref) in enumerate(zip(truth["steps"], truth["reference"])) if s[2] not in SOURCE_TAGS and ref]
    chosen = random.Random(0).sample(pool, STEPS)
    steps = [truth["steps"][i] for i in chosen]
    network, collate, _ = load_model(AFM)
    # Many short greedy roll-outs of varying size: an analysis script leaves the
    # encoder uncompiled, which avoids a recompilation per shape and runs the same
    # on a GPU or on the cores of a CPU node.
    runs = {k: [None] * STEPS for k in RANKS}
    with autocast():
        for group, batch in batches(steps, collate, 16):
            for k in RANKS:
                traces = afm_trace(network, batch, 1, forced=k)
                products = afm_candidates(batch, traces)
                for j, i in enumerate(group):
                    mapped = products[j][0][0]
                    runs[k][i] = {"product": canonical_match_smiles(mapped) if mapped else "",
                                  "moves": traces[j][0]["moves"]}
    reactants = [canonical_match_smiles(r) for r, _, _ in steps]
    return {"runs": {"afm": runs, "electro": electro_runs(steps)}, "steps": steps, "reactants": reactants,
            "product": [truth["product"][i] for i in chosen], "branches": [truth["branches"][i] for i in chosen],
            "reference": [truth["reference"][i] for i in chosen]}


@torch.no_grad()
def electro_runs(steps: list) -> dict:
    """ELECTRO's greedy paths with the start atom forced to each rank.

    ELECTRO's first decision is the atom its electron path starts from, scored by
    its start head.  That atom is forced to its ``(r + 1)``-th most probable
    choice and the rest of the path is decoded greedily (a beam of width one).
    The edit is coarser than Arrow Flow Matching's, which fixes a whole move.
    """
    network, collate, _ = load_model("electro")
    runs = {k: [None] * len(steps) for k in RANKS}
    for group, batch in batches(steps, collate, 16):
        node = network._node_mask(batch["lengths"], batch["atom_index"].size(1))
        h0 = network._encode_graphs(batch, batch["bond_order"].unsqueeze(1), node)[:, 0]
        context = network.reagent_agg(h0, batch["reagent_mask"].bool())
        start = network._action_logits(network.start_head, h0, context, node, None)
        rows = torch.arange(len(group), device=node.device)
        for k in RANKS:
            mask = torch.zeros_like(node)
            mask[rows, start.topk(k + 1, dim=1).indices[:, k]] = True
            candidates, paths = electro_candidates(network, batch, 1, mask)
            for j, i in enumerate(group):
                mapped = candidates[j][0][0]
                runs[k][i] = {"product": canonical_match_smiles(mapped) if mapped else "", "path": paths[j][0]}
    return runs


def outcome(product: str, original: str, recorded: str, branches: frozenset, reactant: str) -> str:
    """What one edited trajectory reached, first match in the order of :data:`OUTCOMES`."""
    order = ((not product, "invalid"), (product == recorded, "recorded"), (product in branches, "branch"),
             (product == original, "original"), (product == reactant, "reactant"))
    return next((name for test, name in order if test), "other")


def report(results: dict) -> None:
    """Stacked bars of the outcomes per rank and the drawn example."""
    n = len(results["steps"])
    kinds = {
        (model, k): [outcome(runs[k][i]["product"], runs[0][i]["product"] if k else "", results["product"][i],
                             results["branches"][i], results["reactants"][i]) for i in range(n)]
        for model, runs in results["runs"].items() for k in RANKS
    }
    names = {"afm": "Arrow Flow Matching", "electro": "ELECTRO"}
    edits = {0: "unedited", 1: "second choice forced", 2: "third choice forced"}
    order = list(reversed(list(kinds)))
    # Two-line tick labels, the model over the edit, leave the bars most of the width.
    ticks = ",".join(rf"{{{names[model]}\\{edits[k]}}}" for model, k in order)
    bars = "".join(
        rf"\addplot[fill={c}, draw=ink!50] coordinates {{"
        + " ".join(stacked(100 * np.mean(np.array(kinds[key]) == name), str(p)) for p, key in enumerate(order))
        + rf"}};\addlegendentry{{{text}}}"
        for name, text, c in OUTCOMES
    )
    runs = results["runs"]["afm"]
    kinds_afm = {k: kinds[("afm", k)] for k in RANKS}
    body = (
        r"\begin{tikzpicture}\begin{axis}[xbar stacked, bar width=11pt, width=12cm, height=6.4cm, xmin=0, xmax=100, "
        rf"ytick={{0,...,{len(order) - 1}}}, yticklabels={{{ticks}}}, yticklabel style={{align=right}}, "
        r"xlabel={share of edited trajectories (\%)}, "
        r"label style={font=\small}, tick label style={font=\scriptsize}, legend style={font=\scriptsize, draw=none, "
        r"fill=none, at={(0.5,1.02)}, anchor=south}, legend columns=3, " + STACKED_LABELS + "]" + bars
        + r"\end{axis}\end{tikzpicture}"
    )
    in_reference = {k: bootstrap([bool(runs[k][i]["moves"]) and runs[k][i]["moves"][0] in results["reference"][i]
                                  for i in range(n)]) for k in RANKS}
    centres = [{a for move in ref for a in move[1:]} for ref in results["reference"]]
    start_in_centre = {k: float(np.mean([bool(results["runs"]["electro"][k][i]["path"])
                                         and results["runs"]["electro"][k][i]["path"][0] in centres[i]
                                         for i in range(n)])) for k in RANKS}
    caption = (
        rf"On {n:,} test steps with at least one move, the first decision of Arrow Flow Matching and of ELECTRO, the "
        r"two models that build a mechanism in sequence, is forced to its second or third choice. For Arrow Flow "
        r"Matching the first move is forced to the "
        r"second or the third most probable admissible move and the rest of the trajectory is decoded "
        r"greedily. The unedited greedy trajectory is the reference row. A forced move is still an arrow the "
        r"mask admits, so every edited trajectory ends in a valid state. Green: the edit lands on a product the "
        r"data record for this reactant. Purple: the model steers back to the unedited product when that one "
        r"is not recorded, the edit being undone or absorbed. Orange: a new product. Each trajectory counts in "
        r"the first class it fits, in the order of the legend. The forced move is one of the reference moves on "
        rf"{100 * in_reference[1][0]:.1f}\% (second) and {100 * in_reference[2][0]:.1f}\% (third) of the "
        rf"steps, against {100 * in_reference[0][0]:.1f}\% for the unedited first move. ELECTRO's first "
        r"decision is the atom its electron path starts from, so its edit forces that atom to its second or third "
        r"choice, a coarser edit than a whole move; its paths start on an atom of the reaction centre on "
        rf"{100 * start_in_centre[1]:.1f}\% and {100 * start_in_centre[2]:.1f}\% of the edited steps, against "
        rf"{100 * start_in_centre[0]:.1f}\% unedited."
    )
    save_figure(output_dir(NAME + VARIANT) / "counterfactual_outcomes", body, caption, "15cm")
    save_body(PAPER_FIGS / "counterfactual_outcomes", body)
    draw_example(results, kinds_afm)


def draw_example(results: dict, kinds: dict) -> None:
    """One step where editing the first arrow leads to another recorded product."""
    runs, steps = results["runs"]["afm"], results["steps"]
    sizes = [len(step_matrices(r, r)[0]) for r, _, _ in steps]
    pick = min((i for i in range(len(steps)) if kinds[1][i] == "branch" and kinds[0][i] == "recorded"
                and 1 <= len(runs[0][i]["moves"]) <= 3 and 1 <= len(runs[1][i]["moves"]) <= 3),
               key=lambda i: sizes[i])
    reactant, product, _ = steps[pick]
    ids, rbe, _ = step_matrices(reactant, product)
    both = [prefix_states(rbe, runs[k][pick]["moves"]) for k in (0, 1)]
    scene = Scene(ids, both[0] + both[1][1:])
    rows = []
    for k in (0, 1):
        moves = runs[k][pick]["moves"]
        labels = [r"$B^r$"] + [rf"$x_{{{j}}}$" for j in range(1, len(moves))] + [r"product"]
        rows.append((f"({'ab'[k]})", trajectory_tikz(scene, both[k], moves, labels, prefix=f"k{k}s")[0], scene.height))
    caption = (
        r"A test step whose reactant the data resolve to two products. (a) The greedy trajectory of Arrow Flow "
        r"Matching reaches the recorded product. (b) With its first move replaced by the second most probable "
        r"admissible move, the model completes the edited mechanism to the other recorded product. Changed "
        r"atoms and bonds are orange, a breaking bond is dotted."
    )
    save_drawing(output_dir(NAME + VARIANT) / "counterfactual_examples", stacked_rows(rows), caption)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_GPU, GPU)
