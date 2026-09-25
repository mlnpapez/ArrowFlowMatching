"""I1. Do the models' own mechanisms give the arrows a chemist draws?

Only models whose own process can be read as curly arrows take part
(:data:`scripts.utils.NATIVE_SOURCES`): Arrow Flow Matching (its move sequence),
ELECTRO (its electron path), and Discrete and Continuous FlowER (the chain of
states behind their top-1 candidate, read as arrows where every update
conserves electrons), each also fine-tuned on two sets of curated steps
(:data:`scripts.utils.NATIVE_RUNS`).  On the chemist-arrow test
set every model's own arrows for its top-1 candidate are compared with the arrows
the PMechDB or RMechDB curator drew, after mapping every atom to its symmetry
class.

Per group of steps (polar, radical) the main table gives three shares: the steps
on which the model's process gives arrows at all (its *arrow account*), the
steps on which those arrows equal the curator's, and the same among the steps
whose top-1 product is correct.  A second table gives the arrow F1 with paired
differences from Arrow Flow Matching on the same steps, over all steps and over
the steps both models get wrong.  A figure draws two steps of Arrow Flow
Matching beside the curator's arrows, a polar step with a bond shift and a
radical step drawn with half-arrows, one row each; its TikZ source is written
separately for the paper, which sets it with its own caption.

Outputs in ``outputs/experiment_i1``: ``arrow_account``, ``arrow_f1``,
``chemist_trajectories`` and ``chemist_trajectories.tikz``.
"""
import numpy as np

from scripts.utils import (
    ANALYSIS_CPU, BB, CHEMIST_GROUPS, CO, HO, NATIVE_RUNS, PLACES_NOTE, ROOT, Scene, bootstrap, group_rule,
    experiment, f1, load_dump, load_results, load_truth, native_sources, paired_difference, prefix_states,
    ranked_cells, save_drawing, save_figure, stacked_rows, step_matrices, symmetry_classes, table_label,
    trajectory_tikz, up_to_symmetry,
)

NAME = "experiment_i1"
#: The row every paired difference is taken against.
PAIRED_AGAINST = "afm"


def exact(predicted, drawn, classes) -> float:
    """Whether a model's arrows equal the curator's up to symmetry; zero without arrows."""
    return float(predicted is not None and up_to_symmetry(predicted, classes) == up_to_symmetry(drawn, classes))


def arrow_f1(predicted, drawn, classes) -> float:
    """Multiset F1 of a model's arrows against the curator's up to symmetry; zero without arrows."""
    return 0.0 if predicted is None else f1(up_to_symmetry(predicted, classes), up_to_symmetry(drawn, classes))


def compute() -> dict:
    """Every native source's arrows on the chemist-arrow test steps, and the curator's."""
    truth = load_truth()
    chemist = load_results("experiment_chemist_arrows")["arrows"]
    steps = truth["steps"]
    index = [i for i, (r, p, _) in enumerate(steps) if (r, p) in chemist]
    arrows, correct = native_sources(truth, index)
    afm = load_dump("afm")
    return {"steps": [steps[i] for i in index], "drawn": [chemist[steps[i][:2]] for i in index], "arrows": arrows,
            "correct": correct, "classes": [symmetry_classes(steps[i][0]) for i in index],
            "afm_moves": [[] if not afm[i]["ranked"] or afm[i]["trace"][0]["fallback"] else afm[i]["trace"][0]["moves"]
                          for i in index]}


def report(results: dict) -> None:
    """The arrow-account table, the paired arrow-F1 table and the drawn trajectories."""
    drawn, arrows, correct, classes = results["drawn"], results["arrows"], results["correct"], results["classes"]
    groups = [(group, [k for k, s in enumerate(results["steps"]) if s[2] in tags]) for group, tags in CHEMIST_GROUPS]
    cells = []
    for source in NATIVE_RUNS:
        row = []
        for _, members in groups:
            right = [k for k in members if correct[source][k]]
            row += [(100 * np.mean([arrows[source][k] is not None for k in members]),),
                    (100 * np.mean([exact(arrows[source][k], drawn[k], classes[k]) for k in members]),),
                    (100 * np.mean([exact(arrows[source][k], drawn[k], classes[k]) for k in right]),) if right else "--"]
        cells.append(row)
    shown = ranked_cells(cells, [True] * len(cells), show=lambda s: f"{s[0]:.1f}")
    keys = list(NATIVE_RUNS)
    rows = " ".join(f"{table_label(key)} & " + " & ".join(row) + r" \\" + group_rule(keys, r)
                    for r, (key, row) in enumerate(zip(keys, shown)))
    header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{group.split(',')[0]} ({len(m)})}}" for group, m in groups)
    columns = (r"\shortstack{arrow\\account} & \shortstack{chemist's\\arrows} & "
               r"\shortstack{chemist's arrows,\\correct product}")
    table = (
        r"\begin{tabular}{@{}lrrrrrr@{}}\toprule & " + header + r" \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"
        rf"model & {columns} & {columns} \\ \midrule " + rows + r"\bottomrule\end{tabular}"
    )
    caption = (
        rf"Each model's own mechanism read as curly arrows, on {len(drawn)} test steps whose arrows chemists drew "
        r"in PMechDB (polar) and RMechDB (radical): the moves of Arrow Flow Matching, the electron path of "
        r"ELECTRO and the chain of states of the FlowER models, each as trained and fine-tuned on curated "
        r"training steps, either the polar steps alone or the polar and radical steps. \emph{Arrow account}: the share of steps on "
        r"which the mechanism gives arrows at all, that is, every one of its steps conserves electrons. "
        r"\emph{Chemist's arrows}: the share on which these arrows equal the chemist's, over all steps and over "
        r"the steps whose predicted product is correct. Values in \%." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / NAME / "arrow_account", table, caption, "16cm")

    paired = []
    for group, members in groups:
        base = [arrow_f1(arrows[PAIRED_AGAINST][k], drawn[k], classes[k]) for k in members]
        grid = []
        for source in NATIVE_RUNS:
            mine = [arrow_f1(arrows[source][k], drawn[k], classes[k]) for k in members]
            both = [n for n, k in enumerate(members) if not correct[source][k] and not correct[PAIRED_AGAINST][k]]
            grid.append([bootstrap(mine), paired_difference(mine, base), str(len(both)),
                         paired_difference([mine[n] for n in both], [base[n] for n in both]) if len(both) >= 5 else "--"])
        paired.append(rf"\midrule\multicolumn{{5}}{{@{{}}l}}{{\emph{{{group}}} ({len(members)} steps)}} \\ \midrule "
                      + " ".join(f"{name} & " + " & ".join(row) + r" \\"
                                 for name, row in zip(map(table_label, NATIVE_RUNS),
                                                      ranked_cells(grid, [True] * len(grid)))))
    table = (
        r"\begin{tabular}{@{}lrrrr@{}}\toprule & \multicolumn{2}{c}{all steps} & \multicolumn{2}{c}{both wrong} \\"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5} model & arrow F1 & difference & steps & difference \\ "
        + " ".join(paired) + r"\bottomrule\end{tabular}"
    )
    caption = (
        r"Arrow F1 of each model's own arrows against the chemist's, the harmonic mean of the multiset precision "
        r"and recall, with zero where the mechanism gives no arrows. \emph{Difference}: from Arrow Flow Matching "
        r"on the same steps, over all steps and over the steps where both predicted products are wrong, with 95\% "
        r"paired-bootstrap intervals." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / NAME / "arrow_f1", table, caption, "14cm")
    draw_examples(results)


def examples(results: dict) -> list[int]:
    """The two drawn steps, each the smallest drawing among the correct steps of its kind.

    The polar step is an organometallic addition to a carbonyl group that the
    curator draws with a bond shift; the radical step is a hydrogen abstraction,
    one homolysis and one colligation.
    """
    drawn, correct, steps, moves = results["drawn"], results["correct"]["afm"], results["steps"], results["afm_moves"]

    def atoms(k: int) -> int:
        ids, rbe, _ = step_matrices(*steps[k][:2])
        return len(Scene(ids, prefix_states(rbe, moves[k]), {a for arrow in drawn[k] for a in arrow[1:]}).atoms)

    polar = [k for k, s in enumerate(steps) if s[2] == "PM" and correct[k] and "Mg" in s[0]
             and any(a[0] == BB for a in drawn[k])]
    radical = [k for k, s in enumerate(steps) if s[2] in ("RS", "RC") and correct[k]
               and sorted(a[0] for a in drawn[k].elements()) == sorted([HO, CO])]
    return [min(polar, key=atoms), min(radical, key=atoms)]


def draw_examples(results: dict) -> None:
    """Two steps, one row each: the curator's arrows on the reactant, then Arrow Flow Matching's trajectory.

    The panels of both rows share one pitch, so that the columns line up.
    """
    drawn, steps, moves = results["drawn"], results["steps"], results["afm_moves"]
    picked = examples(results)
    matrices = [step_matrices(*steps[k][:2]) for k in picked]
    paths = [prefix_states(rbe, moves[k]) for k, (_, rbe, _) in zip(picked, matrices)]
    scenes = [Scene(ids, states, {a for arrow in drawn[k] for a in arrow[1:]})
              for k, (ids, _, _), states in zip(picked, matrices, paths)]
    pitch = max(scene.width for scene in scenes) + 2.4
    rows = []
    for e, (k, scene, states) in enumerate(zip(picked, scenes, paths)):
        labels = [r"$B^r$"] + [rf"$x_{{{j}}}$" for j in range(1, len(states) - 1)] + [r"$B^p$"]
        trajectory, _ = trajectory_tikz(scene, states, moves[k], labels, pitch - scene.width, prefix=f"e{e}s")
        chemist = "\n".join(scene.arrow(f"e{e}s0", a, "pairarrow,okc") for a in drawn[k].elements())
        rows.append((f"({'ab'[e]})", trajectory + chemist, scene.height))
    caption = (
        r"Two test steps whose arrows chemists drew, one per row. The first panel is the reactant with the "
        r"chemist's arrows (green), and the following panels are the top-1 trajectory of Arrow Flow Matching, "
        r"one panel per move. On both steps the arrows of the model equal the chemist's. (a) A polar step, the "
        r"addition of a carbon--magnesium bond to a carbonyl group, with two arrows of the chemist. The first, "
        r"from the carbon--magnesium bond to the carbonyl carbon, is a bond shift, which the model makes as a "
        r"bond-to-lone move and a lone-to-bond move from the shared carbon. The second, from the carbonyl bond "
        r"onto the oxygen, is the third move. (b) A radical step, a hydrogen abstraction. The chemist's "
        r"four half-arrows are the homolysis of the O--H bond and the colligation of the hydrogen with the "
        r"other oxygen radical, the model's two moves. Changed atoms and bonds are orange, a breaking bond is "
        r"dotted, and grey stubs are bonds to atoms not drawn."
    )
    save_drawing(ROOT / "outputs" / NAME / "chemist_trajectories", stacked_rows(rows), caption)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
