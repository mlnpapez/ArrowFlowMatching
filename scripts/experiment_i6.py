"""I6. Agreement with chemist-drawn arrows.

On the chemist-arrow test set every source of arrows
(:func:`scripts.utils.chemist_sources`) is compared with the arrows the PMechDB or
RMechDB curator drew for the step, after mapping every atom to its symmetry
class.  Three measures are read per step: whether the two arrow multisets are
equal, their arrow-level F1, and whether they are equal once both are expanded
into moves of the alphabet (which ignores whether a bond shift is drawn as one
arrow or as two).  A source without arrows scores zero.

A correct product nearly fixes the arrows, so on correct candidates the agreement
mostly measures the recovery and its convention.  The recovery of the recorded
product is therefore the ceiling, its disagreements with the curator are counted,
incorrect candidates are reported apart, and a paired table compares every
source with Arrow Flow Matching recovered from its product on the same steps.
A last table compares the models on the net change of their products, a measure
that involves no drawing convention at all.

Outputs in ``outputs/experiment_i6``: ``chemist_agreement``, ``chemist_paired``,
``net_change`` and ``chemist_trajectories`` (three test steps drawn beside the
curator's arrows).
"""
import numpy as np

from scripts.utils import (
    ANALYSIS_CPU, BB, CHEMIST_GROUPS, DISPLAY_NAMES, DRAW_WIDTH, FINETUNE_MODELS, FINETUNED, MAPPED_MODELS,
    PLACES_NOTE, ROOT, Scene, bootstrap, chemist_form, chemist_sources, delta_units, drawing_width, expand,
    experiment, f1, load_dump, load_results, load_truth, paired_difference, paired_rows, prefix_states,
    ranked_cells, save_figure, split_rows, step_matrices, symmetry_classes, top1_mapped, trajectory_tikz,
    up_to_symmetry,
)

NAME = "experiment_i6"
#: The models of the net-change table: every atom-mapped model and the fine-tuned flow models.
NET_MODELS = (*MAPPED_MODELS, *(m + FINETUNED for m in FINETUNE_MODELS))


def single_arrows(moves):
    """A move multiset written as one-move arrows, so that it maps to symmetry classes."""
    return sum((chemist_form([m]) for m in moves.elements()), chemist_form([]))


def measures(predicted, drawn, classes) -> tuple[float, float, float]:
    """Exact arrows, arrow F1 and exact moves up to symmetry; all zero without a prediction."""
    if predicted is None:
        return 0.0, 0.0, 0.0
    ours, theirs = up_to_symmetry(predicted, classes), up_to_symmetry(drawn, classes)
    moves = up_to_symmetry(single_arrows(expand(predicted)), classes) == up_to_symmetry(single_arrows(expand(drawn)), classes)
    return float(ours == theirs), f1(ours, theirs), float(moves)


def arrow_f1(predicted, drawn, classes) -> tuple[float]:
    """The arrow F1 of :func:`measures` alone, for the paired table."""
    return measures(predicted, drawn, classes)[1:2]


def net_change_f1(reactant: str, candidate: str, product: str, classes: np.ndarray) -> float:
    """F1 of the signed unit changes of a candidate against those of the recorded product."""
    _, rbe, pbe = step_matrices(reactant, product)
    matrices = step_matrices(reactant, candidate) if candidate else None
    return 0.0 if matrices is None else f1(delta_units(rbe, matrices[2], classes), delta_units(rbe, pbe, classes))


def compute() -> dict:
    """Arrows of every source and net-change agreement of every model on the chemist-arrow test steps."""
    truth = load_truth()
    chemist = load_results("experiment_chemist_arrows")["arrows"]
    steps = truth["steps"]
    index = [i for i, (r, p, _) in enumerate(steps) if (r, p) in chemist]
    arrows, correct = chemist_sources(truth, index)
    classes = [symmetry_classes(steps[i][0]) for i in index]
    net = {}
    for name in NET_MODELS:
        records = load_dump(name)
        net[name] = [net_change_f1(steps[i][0], top1_mapped(records[i]), steps[i][1], c) for i, c in zip(index, classes)]
    afm = load_dump("afm")
    return {"index": index, "drawn": [chemist[steps[i][:2]] for i in index], "arrows": arrows, "correct": correct,
            "classes": classes, "net": net, "steps": [steps[i] for i in index],
            "afm_moves": [[] if not afm[i]["ranked"] or afm[i]["trace"][0]["fallback"] else afm[i]["trace"][0]["moves"]
                          for i in index]}


def net_rows(results: dict, members: list[int]) -> list[str]:
    """Rows of the net-change table: the mean over the group, and paired differences from Arrow Flow Matching.

    The first three places of each column are coloured as in the paper's table.
    """
    base = [results["net"]["afm"][k] for k in members]
    cells = []
    for name in NET_MODELS:
        key = f"{name}_recovered" if name.startswith("afm") else name
        mine = [results["net"][name][k] for k in members]
        both = [n for n, k in enumerate(members)
                if not results["correct"][key][k] and not results["correct"]["afm_recovered"][k]]
        cells.append([bootstrap(mine), paired_difference(mine, base), str(len(both)),
                      paired_difference([mine[n] for n in both], [base[n] for n in both]) if len(both) >= 5 else "--"])
    names = [DISPLAY_NAMES[n.removesuffix(FINETUNED)] + (" fine-tuned" if n.endswith(FINETUNED) else "")
             for n in NET_MODELS]
    return [f"{name} & " + " & ".join(row) + r" \\" for name, row in zip(names, ranked_cells(cells, [True] * len(cells)))]


def report(results: dict) -> None:
    """The agreement tables and the drawn trajectories."""
    drawn, arrows, correct, classes = results["drawn"], results["arrows"], results["correct"], results["classes"]
    tags = [s[2] for s in results["steps"]]
    split, paired, nets = [], [], []
    for group, group_tags in CHEMIST_GROUPS:
        members = [k for k, t in enumerate(tags) if t in group_tags]
        title = rf"\emph{{{group}}} ({len(members)} steps)"
        split.append(rf"\midrule\multicolumn{{9}}{{@{{}}l}}{{{title}}} \\ \midrule "
                     + " ".join(split_rows(measures, arrows, correct, drawn, classes, members)))
        paired.append(rf"\midrule\multicolumn{{5}}{{@{{}}l}}{{{title}}} \\ \midrule "
                      + " ".join(paired_rows(arrow_f1, arrows, correct, drawn, classes, members)))
        nets.append(rf"\midrule\multicolumn{{5}}{{@{{}}l}}{{{title}}} \\ \midrule "
                    + " ".join(net_rows(results, members)))
    table = (
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule & \multicolumn{4}{c}{correct top-1} & \multicolumn{4}{c}{incorrect top-1} \\"
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9} source of the arrows & steps & exact arrows & arrow F1 & exact moves "
        r"& steps & exact arrows & arrow F1 & exact moves \\ " + " ".join(split) + r"\bottomrule\end{tabular}"
    )
    ref = [measures(a, d, c) for a, d, c in zip(arrows["reference"], drawn, classes)]
    same = sum(r[0] == 1 for r in ref)
    merge = sum(r[0] == 0 and r[2] == 1 for r in ref)
    missing = sum(a is None for a in arrows["reference"])
    migrations_ref = sum(sum(v for a, v in r.items() if a[0] == BB) for r in arrows["reference"] if r is not None)
    migrations_drawn = sum(sum(v for a, v in d.items() if a[0] == BB) for d in drawn)
    caption = (
        rf"Agreement with the arrows the PMechDB and RMechDB curators drew, on the {len(drawn)} steps of the "
        r"chemist-arrow test set. \emph{Exact arrows}: the arrow multisets are equal. \emph{Arrow F1}: the "
        r"harmonic mean of their multiset precision and recall. \emph{Exact moves}: they are equal once "
        r"expanded into the four moves, so a bond shift drawn as one arrow and as two counts as the same. A "
        r"radical step is compared in homolyses and colligations, the pairs of half-arrows a curator draws. "
        r"Atoms a symmetry of the reactant exchanges count as one, and a source without arrows scores zero. "
        r"Entries are means with 95\% bootstrap intervals. The recovery of the recorded product is the ceiling: "
        rf"its arrows equal the curator's on {same} steps, differ only in how bond shifts are merged on {merge}, "
        rf"are missing on {missing} and differ otherwise on {len(drawn) - same - merge - missing}; it draws "
        rf"{migrations_ref} bond migrations where the curators draw {migrations_drawn}. An incorrect product can "
        r"never carry the curator's arrows, so the informative number for incorrect candidates is the arrow F1."
        + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / NAME / "chemist_agreement", table,
                "I6. Do the predicted arrows agree with the chemist's?", caption, "20cm")
    table = (
        r"\begin{tabular}{@{}lrrrr@{}}\toprule & \multicolumn{2}{c}{all steps} & \multicolumn{2}{c}{both wrong} \\"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5} source of the arrows & arrow F1 & difference & steps & difference \\ "
        + " ".join(paired) + r"\bottomrule\end{tabular}"
    )
    caption = (
        r"The arrow F1 of the previous table compared on the same steps. \emph{All steps}: the mean over every "
        r"step of the group, and its difference from Arrow Flow Matching recovered from its product. \emph{Both "
        r"wrong}: the difference on the steps where both models' top-1 candidates are wrong. Differences carry "
        r"95\% paired-bootstrap intervals." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / NAME / "chemist_paired", table, "I6. Arrow F1 compared on the same steps",
                caption, "17cm")
    table = (
        r"\begin{tabular}{@{}lrrrr@{}}\toprule & \multicolumn{2}{c}{all steps} & \multicolumn{2}{c}{both wrong} \\"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5} model & net-change F1 & difference & steps & difference \\ "
        + " ".join(nets) + r"\bottomrule\end{tabular}"
    )
    caption = (
        r"Agreement of every model's top-1 product with the recorded product on its net change, the multiset of "
        r"signed unit changes of the bond--electron matrix over symmetry classes. No factorisation into arrows "
        r"enters, so no drawing convention can favour a model. Differences are from Arrow Flow Matching, with "
        r"95\% paired-bootstrap intervals." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / NAME / "net_change", table, "I6. Net change of the products, free of convention",
                caption, "15cm")
    draw_examples(results)


def draw_examples(results: dict) -> None:
    """Three test steps: the curator's arrows, Arrow Flow Matching's arrows and its trajectory."""
    drawn, correct, steps, moves = results["drawn"], results["correct"]["afm"], results["steps"], results["afm_moves"]
    sizes = [len(step_matrices(r, r)[0]) for r, _, _ in steps]
    candidates = sorted(range(len(steps)), key=lambda k: sizes[k])
    right = [k for k in candidates if correct[k] and 2 <= len(moves[k]) <= 3]
    wrong = [k for k in candidates if not correct[k] and 1 <= len(moves[k]) <= 3]
    shift_step = next((k for k in right if any(a[0] == BB for a in drawn[k])), right[0])
    chosen = [shift_step, next(k for k in right if k != shift_step)] + wrong[:1]
    blocks, cursor, widest = [], 0.0, 0.0
    for e, k in enumerate(chosen):
        reactant, product, _ = steps[k]
        ids, rbe, _ = step_matrices(reactant, product)
        states = prefix_states(rbe, moves[k])
        scene = Scene(ids, states, {a for arrow in drawn[k] for a in arrow[1:]})
        curator = scene.draw(f"c{e}", rbe) + "\n" + "\n".join(
            scene.arrow(f"c{e}", a, "pairarrow,okc") for a in drawn[k].elements())
        labels = [r"$B^r$"] + [rf"$x_{{{j}}}$" for j in range(1, len(states) - 1)] + [r"$B^p$"]
        trajectory, depth, width = trajectory_tikz(scene, states, moves[k], labels, DRAW_WIDTH - scene.width - 2.2,
                                                   prefix=f"e{e}s")
        widest = max(widest, scene.width + 2.2 + width)
        own = "\n".join(scene.arrow(f"e{e}s0", a) for a in chemist_form(moves[k]).elements())
        verdict = "recorded product" if correct[k] else "not the recorded product"
        y = cursor - scene.height - 1.0
        cursor = y - depth - 0.5
        blocks.append(
            rf"\begin{{scope}}[shift={{(0,{y:.3f})}}]"
            rf"\node[pcap, anchor=south west] at (-0.3,{scene.height + 0.55:.3f}) {{({'abc'[e]}) {verdict}}};"
            + curator
            + rf"\node[font=\scriptsize, anchor=north] at ({scene.width / 2:.3f},-0.7) {{curator}};"
            + rf"\begin{{scope}}[shift={{({scene.width + 2.2:.3f},0)}}]" + trajectory + own + r"\end{scope}"
            + rf"\draw[muted!40] ({scene.width + 1.1:.3f},-0.6) -- ({scene.width + 1.1:.3f},{scene.height + 0.4:.3f});"
            + r"\end{scope}"
        )
    caption = (
        r"Three steps of the chemist-arrow test set. Left of the rule: the reactant with the arrows the database "
        r"curator drew (green). Right of it: the top-1 trajectory of Arrow Flow Matching, its arrows in chemist "
        r"form drawn on the reactant (orange), then one panel per move. In (a) the curator draws a bond shift "
        r"as one arrow, which the alphabet writes as a bond-to-lone move followed by a lone-to-bond move from "
        r"the shared atom. (c) is an incorrect candidate, whose arrows can be read against the curator's to "
        r"see where it departs from them. Changed atoms and bonds are orange, a breaking bond is dotted."
    )
    save_figure(ROOT / "outputs" / NAME / "chemist_trajectories",
                r"\begin{tikzpicture}[font=\small]" + "".join(blocks) + r"\end{tikzpicture}",
                "I6. Predicted trajectories beside the chemist's arrows", caption, drawing_width(widest))


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
