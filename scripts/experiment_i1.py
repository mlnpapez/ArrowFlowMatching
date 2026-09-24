"""I1. Stop diagnostics: does Arrow Flow Matching stop at the right time?

The stop class is the one place where the validity table enters the dynamics, so
its behaviour has to be understood before any arrow is read.  For every step of
the analysis subset the number of moves of the top-1 trajectory is compared with
the number of moves of the reference decomposition, the path the model was
trained on.  A trajectory that stops *early* has fewer moves than the reference,
one that stops *late* has more.  Identity steps, whose product is the reactant,
have no moves, and a correct model stops at once on them and only on them.

Outputs in ``outputs/experiment_i1``:

* ``stop_counts`` -- the joint distribution of the two move counts, row-normalised,
  and the timing of the stop on correct and on incorrect top-1 candidates;
* ``stop_table`` -- the stop on identity steps and the share of errors that are
  timing errors.
"""
import numpy as np
from omegaconf import OmegaConf

from scripts.utils import (
    ANALYSIS_CPU, ROOT, bootstrap, decompose, experiment, load_dump, load_truth, pmap, prefix_states, random_part,
    save_figure, STACKED_LABELS, stacked, step_matrices,
)

NAME = "experiment_i1"
#: Move counts at or above this are pooled into one bin.
CAP = 8


def own_moves(record: dict) -> list[tuple]:
    """The moves behind the top-1 candidate; none when the model's fallback emitted the reactant."""
    trace = record["trace"][0]
    return [] if trace["fallback"] else trace["moves"]


def reached_reference(task: tuple[str, list[tuple]]) -> int:
    """Move count of the reference path to the matrix the trajectory actually reached.

    A correct candidate is judged by canonical SMILES, so the trajectory may end
    in another Kekule form or on a symmetric atom of the recorded product.  The
    reference path to that very matrix is the fair yardstick of its length.  The
    count is -1 when the bridge cannot write that matrix.
    """
    reactant, moves = task
    ids, rbe, _ = step_matrices(reactant, reactant)
    path = decompose(ids.astype(np.int64), rbe, prefix_states(rbe, moves)[-1])
    return -1 if path is None else len(path)


def compute() -> dict:
    """Move counts of the reference and of the top-1 trajectory, per step."""
    truth = load_truth()
    records = load_dump("afm")
    keep = [i for i, s in enumerate(truth["steps"]) if random_part(s) and truth["reference"][i] is not None]
    correct = [records[i]["ranked"][0] == truth["product"][i] for i in keep]
    reached = pmap(reached_reference, [(truth["steps"][i][0], own_moves(records[i])) for i in keep])
    rows = [
        (reached_count if ok and reached_count >= 0 else len(truth["reference"][i]), len(own_moves(records[i])), ok,
         records[i]["trace"][0]["stopped"], len(truth["reference"][i]))
        for i, ok, reached_count in zip(keep, correct, reached)
    ]
    population = sum(random_part(s) for s in truth["steps"])
    return {"rows": np.array(rows, dtype=int), "unusable": population - len(keep), "steps": population,
            "fallback": sum(records[i]["trace"][0]["fallback"] for i in keep),
            "budget": int(OmegaConf.load(ROOT / "configs" / "model" / "afm.yaml").max_moves)}


def _timing(rows: np.ndarray) -> list[float]:
    """Fractions of early, on-time and late stops among ``rows``."""
    return [float(np.mean(rows[:, 1] < rows[:, 0])), float(np.mean(rows[:, 1] == rows[:, 0])),
            float(np.mean(rows[:, 1] > rows[:, 0]))]


def report(results: dict) -> None:
    """Draw the heatmap of the move counts and the table of the stop."""
    rows = results["rows"]
    ref, pred, correct = np.minimum(rows[:, 0], CAP), np.minimum(rows[:, 1], CAP), rows[:, 2].astype(bool)
    joint = np.zeros((CAP + 1, CAP + 1))
    np.add.at(joint, (ref, pred), 1)
    share = joint / joint.sum(1, keepdims=True).clip(min=1)
    cells = " ".join(rf"{p} {r} {100 * share[r, p]:.2f} \\" for r in range(CAP + 1) for p in range(CAP + 1))
    labels = ",".join(str(k) for k in range(CAP)) + f",{CAP}+"
    heat = (
        r"\begin{axis}[name=heat, width=8.2cm, height=8.2cm, enlargelimits=false, "
        r"colormap={afmred}{rgb255=(255,255,255) rgb255=(242,196,196) rgb255=(178,24,43)}, "
        r"colorbar, colorbar style={ylabel={share of the row (\%)}, width=2.5mm, font=\scriptsize}, "
        rf"point meta min=0, point meta max=100, xtick={{0,...,{CAP}}}, ytick={{0,...,{CAP}}}, "
        rf"xticklabels={{{labels}}}, yticklabels={{{labels}}}, y dir=reverse, "
        r"xlabel={moves of the top-1 trajectory}, ylabel={moves of the reference decomposition}, "
        r"title={(a) Move count, predicted against reference}, title style={font=\small}, "
        r"label style={font=\small}, tick label style={font=\scriptsize}, "
        r"]"
        rf"\addplot[matrix plot*, mesh/cols={CAP + 1}, point meta=explicit] table[meta index=2, row sep=\\, header=false] {{{cells}}};"
        + "".join(rf"\node[font=\tiny, text={'white' if share[r, p] > 0.6 else 'ink'}] at (axis cs:{p},{r}) {{{100 * share[r, p]:.0f}}};"
                  for r in range(CAP + 1) for p in range(CAP + 1) if share[r, p] >= 0.005)
        + r"\end{axis}"
    )
    groups = [("correct", rows[correct]), ("incorrect", rows[~correct])]
    colors = ("elec", "okc", "nogo")
    names = ("early", "on time", "late")
    bars = "".join(
        rf"\addplot[fill={c}!75, draw={c}] coordinates {{"
        + " ".join(stacked(_timing(g)[k] * 100, label) for label, g in groups) + "};"
        rf"\addlegendentry{{{n}}}"
        for k, (c, n) in enumerate(zip(colors, names))
    )
    timing = (
        r"\begin{axis}[at={(heat.east)}, anchor=west, xshift=3.6cm, width=7.2cm, height=4.6cm, "
        r"xbar stacked, bar width=14pt, xmin=0, xmax=100, symbolic y coords={incorrect,correct}, "
        r"ytick=data, xlabel={share of top-1 candidates (\%)}, "
        r"title={(b) Timing of the stop}, title style={font=\small}, label style={font=\small}, "
        r"tick label style={font=\scriptsize}, legend style={font=\scriptsize, draw=none, fill=none, "
        r"at={(0.5,-0.42)}, anchor=north}, legend columns=3, " + STACKED_LABELS + "]"
        + bars + r"\end{axis}"
    )
    n_correct, n_wrong = int(correct.sum()), int((~correct).sum())
    caption = (
        rf"Top-1 trajectories of Arrow Flow Matching (nano) on the {len(rows):,} steps of the random part of the "
        rf"analysis subset ({results['steps']:,} steps) whose step the training bridge can write, against the reference "
        r"decomposition, the path the model is trained on. For a correct candidate the reference is the path to "
        r"the matrix the trajectory actually reached, which may be another Kekule form of the recorded product. "
        r"(a) Row $r$ gives, for the steps whose reference has $r$ moves, how the predicted move count "
        r"is distributed. A diagonal matrix means that the stop comes when the reference stops. "
        rf"(b) The same comparison on the {n_correct:,} correct and the {n_wrong:,} incorrect top-1 "
        r"candidates. A correct candidate can take more moves than the reference only through moves "
        r"that cancel. The shares of the incorrect candidates say how many errors come from stopping "
        r"at the wrong time."
    )
    save_figure(ROOT / "outputs" / NAME / "stop_counts", r"\begin{tikzpicture}" + heat + timing + r"\end{tikzpicture}",
                "I1. When does Arrow Flow Matching stop?", caption, "17.5cm")

    identity = rows[:, 0] == 0
    stops = rows[:, 1] == 0
    precision = bootstrap(identity[stops])
    recall = bootstrap(stops[identity])
    wrong = rows[~correct]
    ontime = bootstrap(wrong[:, 1] == wrong[:, 0])
    unstopped = bootstrap(1 - rows[:, 3])

    def cell(stat: tuple) -> str:
        return rf"{stat[0]:.4f} {{\scriptsize [{stat[1]:.4f}, {stat[2]:.4f}]}}"

    body = (
        r"\begin{tabular}{@{}lr@{}}\toprule quantity & value [95\% interval] \\ \midrule "
        rf"identity steps (reference has no move) & {int(identity.sum()):,} of {len(rows):,} \\"
        rf"precision of stopping at once & {cell(precision)} \\"
        rf"recall of stopping at once & {cell(recall)} \\ \midrule "
        rf"incorrect top-1 candidates & {n_wrong:,} \\"
        rf"\quad of which stopped on time & {cell(ontime)} \\"
        rf"\quad of which stopped early & {cell(bootstrap(wrong[:, 1] < wrong[:, 0]))} \\"
        rf"\quad of which stopped late & {cell(bootstrap(wrong[:, 1] > wrong[:, 0]))} \\ \midrule "
        rf"top-1 trajectories that never stop within the budget & {cell(unstopped)} \\"
        rf"steps the training bridge cannot write (left out) & {results['unusable']:,} \\"
        rf"correct candidates whose reached matrix has a reference path of another length & {int((rows[:, 2] & (rows[:, 0] != rows[:, 4])).sum()):,} \\"
        rf"top-1 candidates emitted by the fallback (the reactant) & {results['fallback']:,} \\"
        r"\bottomrule\end{tabular}"
    )
    caption = (
        r"The stop of the top-1 trajectory of Arrow Flow Matching. \emph{Precision}: of the trajectories "
        r"that stop before any move, the share whose step is an identity step. \emph{Recall}: of the "
        r"identity steps, the share on which the trajectory stops before any move. An incorrect "
        r"candidate that stopped on time has the reference's number of moves but not its product, "
        r"so its error lies in which moves were taken, not in when the chain ended. A trajectory "
        rf"that never stops within the budget of {results['budget']} moves emits the last state at which stopping "
        r"was admissible. Intervals are 95\% bootstrap intervals over steps."
    )
    save_figure(ROOT / "outputs" / NAME / "stop_table", body, "I1. The stop move in numbers", caption, "13cm")


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
