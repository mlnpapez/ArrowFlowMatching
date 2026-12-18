"""Move-level uncertainty: where along a trajectory is the model unsure?

Paper outputs
-------------
* Figure 31, the entropy along the chain behind the top-1 candidate, as ``paper/figs/move_entropy.tex``.
* Figure 32, one branching step drawn with its alternative first arrows and their probabilities, as
  ``paper/figs/uncertain_arrow.tikz``.

Before every decision the move head of Arrow Flow Matching is a distribution over
the admissible moves and the stop.  Its entropy says how unsure the model is about
the next arrow.  A step whose reactant the data resolve to several products (a
*branching* reactant) should put that uncertainty on the one decision that
chooses the branch, and the moves that follow from the choice, such as the
departure of a leaving group after an attack, should be nearly certain.

The entropies are read from the top-1 trajectories of the dump.  For Discrete
FlowER, which shares the network and changes entries instead of moving arrows, the
analogue is the summed entropy of its per-entry heads at every Euler step: its
uncertainty cannot be pinned on one arrow.

Outputs in ``outputs/experiment_8``: ``move_entropy`` (entropy against the
position in the trajectory) and ``uncertain_arrow`` (one branching step drawn
with its alternative first arrows and their probabilities, and its TikZ source
for the paper).
"""
import numpy as np

from scripts.utils import (
    AFM, ANALYSIS_CPU, PAPER_FIGS, VARIANT, Scene, bootstrap, changed_atoms, chemist_form, color, experiment, load_dump, load_truth,
    pmap, prefix_states, random_part, output_dir, save_body, save_drawing, save_figure, step_matrices, trajectory_tikz,
)

NAME = "experiment_8"
#: Decisions shown on the position axis.
POSITIONS = 6


def centre_size(pair: tuple[str, str]) -> tuple[int, int]:
    """Atom count of a step and the size of its reaction centre."""
    _, rbe, pbe = step_matrices(*pair)
    return len(rbe), len(changed_atoms(rbe, pbe))


def compute() -> dict:
    """Entropy and its share on the reaction centre along the chains behind both models' top-1 candidates."""
    truth = load_truth()
    afm = load_dump(AFM)
    discrete = load_dump("flower_discrete")
    keep = [i for i, s in enumerate(truth["steps"]) if random_part(s)]
    rows = []
    for i in keep:
        trace = afm[i]["trace"][0] if afm[i]["ranked"] else None
        if trace is not None and not trace["fallback"]:
            rows.append({
                "entropy": trace["entropy"], "centre_entropy": trace["centre_entropy"],
                "centre_mass": trace["centre_mass"], "branching": len(truth["branches"][i]) > 1,
                "correct": afm[i]["ranked"][0] == truth["product"][i], "top": trace["top"],
                "moves": trace["moves"], "index": i,
            })
    sizes = pmap(centre_size, [truth["steps"][i][:2] for i in keep])
    example = max(
        (row for row in rows if row["branching"] and row["correct"] and 2 <= len(row["moves"]) <= 4
         and row["top"][0][1][1] > 0.12 and all(m is not None for m, _ in row["top"][0])),
        key=lambda row: row["entropy"][0] - 0.002 * len(truth["steps"][row["index"]][0]),
    )
    return {"rows": rows, "flow": np.stack([discrete[i]["entropy"] for i in keep]),
            "flow_centre": np.stack([discrete[i]["centre_entropy"] for i in keep]),
            "flow_branching": np.array([len(truth["branches"][i]) > 1 for i in keep]),
            "uniform": float(np.mean([1 - ((n - z) / n) ** 2 for n, z in sizes if z])),
            "example": example, "example_step": truth["steps"][example["index"]]}


def _series(values: list[np.ndarray]) -> str:
    """pgfplots coordinates with symmetric error bars from bootstrap intervals."""
    out = []
    for k, v in enumerate(values):
        mean, lo, hi = bootstrap(v)
        out.append(f"({k + 1},{mean:.5f}) +- (0,{(hi - lo) / 2:.5f})")
    return " ".join(out)


def _panel(title: str, xlabel: str, ylabel: str, ticks: int, plots: str, extra: str = "") -> str:
    """One panel of the entropy figure."""
    return (
        rf"\nextgroupplot[title={{{title}}}, xlabel={{{xlabel}}}, ylabel={{{ylabel}}}, xtick={{1,...,{ticks}}}{extra}]"
        + plots
    )


def report(results: dict) -> None:
    """The entropy profiles, their share on the centre, and the drawing of an uncertain arrow."""
    rows = results["rows"]
    groups = (("branching reactant", True, color("afm"), "*"), ("single-product reactant", False, "ink!55", "o"))
    flow, flow_centre, branching = results["flow"], results["flow_centre"], results["flow_branching"]
    steps = flow.shape[1]

    def afm_lines(key: str, legend: bool) -> str:
        out = ""
        for label, flag, c, m in groups:
            chosen = [r for r in rows if r["branching"] == flag]
            per_position = [np.array([r[key][k] for r in chosen if len(r[key]) > k]) for k in range(POSITIONS)]
            out += (rf"\addplot[color={c}, mark={m}, thick, error bars/.cd, y dir=both, y explicit] coordinates "
                    rf"{{{_series(per_position)}}};" + (rf"\addlegendentry{{{label}}}" if legend else ""))
        return out

    def flow_lines(values: np.ndarray) -> str:
        return "".join(
            rf"\addplot[color={c}, mark={m}, thick, error bars/.cd, y dir=both, y explicit] coordinates "
            rf"{{{_series([values[branching == flag, k] for k in range(steps)])}}};"
            for _, flag, c, m in groups
        )

    def uniform(ticks: int) -> str:
        return rf"\addplot[black, densely dashed, domain=0.5:{ticks + 0.5}, samples=2, forget plot] {{{results['uniform']:.4f}}};"
    share = ", ymin=0, ymax=1.02"
    body = (
        r"\begin{tikzpicture}\begin{groupplot}[group style={group name=g, group size=2 by 2, horizontal sep=62pt, "
        r"vertical sep=58pt}, width=7.6cm, height=5.6cm, ymin=0, ymajorgrids=true, grid style={dashed,opacity=0.3}, "
        r"label style={font=\small}, tick label style={font=\scriptsize}, title style={font=\small}, "
        r"legend style={font=\scriptsize, fill=white, fill opacity=0.8, text opacity=1, draw=none, at={(0.97,0.97)}, "
        r"anchor=north east}, xmin=0.5]"
        + _panel("(a) Arrow Flow Matching", "decision of the top-1 trajectory", "entropy of the move head (nats)",
                 POSITIONS, afm_lines("entropy", True))
        + _panel("(b) Discrete FlowER", "Euler step of the top-1 chain", "summed entropy of the entry heads (nats)",
                 steps, flow_lines(flow))
        + _panel("(c) Arrow Flow Matching", "decision of the top-1 trajectory", "share of entropy on the centre",
                 POSITIONS, uniform(POSITIONS) + afm_lines("centre_entropy", False), share)
        + _panel("(d) Discrete FlowER", "Euler step of the top-1 chain", "share of entropy on the centre",
                 steps, uniform(steps) + flow_lines(flow_centre), share)
        + r"\end{groupplot}\end{tikzpicture}"
    )
    first = np.array([int(np.argmax(r["entropy"]) == 0) for r in rows if r["branching"] and len(r["entropy"]) > 2])
    caption = (
        r"Uncertainty along the chain that produced each model's top-1 candidate, on the "
        rf"{len(rows):,} steps of the random part of the analysis subset, with 95\% bootstrap intervals. (a) Entropy "
        r"of the masked move head of Arrow Flow Matching before each decision, a decision being a move or the "
        r"final stop; on "
        rf"{100 * first.mean():.0f}\% of the branching trajectories with at least two moves the most uncertain "
        r"decision is the first. (b) The summed entropy of Discrete FlowER's entry heads at each Euler step. The "
        r"two scales differ, one a single categorical and the other a sum over the entries, so (c) and (d) put "
        r"both on one scale: the share of the entropy carried by the moves or entries that touch the reaction "
        r"centre, the atoms whose row the recorded step changes. The dashed line is the share of atom pairs that "
        r"touch the centre, the value of uncertainty spread evenly."
    )
    save_figure(output_dir(NAME + VARIANT) / "move_entropy", body, caption, "17cm")
    save_body(PAPER_FIGS / "move_entropy", body)

    example = results["example"]
    reactant, product, _ = results["example_step"]
    ids, rbe, _ = step_matrices(reactant, product)
    moves = example["moves"]
    states = prefix_states(rbe, moves)
    alternatives = [(m, p) for m, p in example["top"][0]]
    focus = {a for m, _ in alternatives for a in m[1:]}
    scene = Scene(ids, states, focus)
    drawing, _ = trajectory_tikz(
        scene, states, moves,
        [r"$B^r$"] + [rf"$x_{{{k}}}$" for k in range(1, len(moves))] + [r"$B^p$"],
    )
    overlay = "\n".join(
        scene.arrow("s0", next(iter(chemist_form([m]))), "pairarrow" + ("" if k == 0 else ",opacity=0.35"), f"{p:.2f}")
        for k, (m, p) in enumerate(alternatives)
    )
    entropy = ", ".join(f"{h:.2f}" for h in example["entropy"])
    caption = (
        r"A test step whose reactant the data resolve to several products. The first panel draws, on the "
        r"reactant, the three most probable first moves of Arrow Flow Matching as curly arrows, the chosen "
        r"one solid and the others faded, each labelled with its probability under the move head. The "
        r"following panels are the top-1 trajectory, whose product is the recorded one. The entropies of "
        rf"its decisions are {entropy} nats: the uncertainty sits on the first arrow, and the moves that "
        r"follow it are nearly certain. Atoms and bonds that change are drawn in orange, a bond that breaks "
        r"is dotted, and grey stubs are bonds to atoms not drawn."
    )
    save_drawing(output_dir(NAME + VARIANT) / "uncertain_arrow",
                 r"\begin{tikzpicture}[font=\small]" + drawing + overlay + r"\end{tikzpicture}", caption)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
