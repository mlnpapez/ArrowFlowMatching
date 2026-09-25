"""G4. Data efficiency: the controlled pair trained on a small share of the training split.

Arrow Flow Matching conserves electrons and emits valid molecules by
construction, while Discrete FlowER has to learn both from data.  If this
inductive bias helps, the gap between the two should open when training data
are scarce.  Both models train on the same seeded 1% and 10% of the training
split, with the optimiser of ``configs/model/afm.yaml``: the same effective
batch, rate and warmup, on one GPU with the gradient accumulated over as many
batches as the recipe has GPUs.  A smaller split gives fewer optimiser steps per
epoch, so the epochs are raised.  Every run trains for its whole budget without
early stopping, and the lowest validation loss picks the checkpoint, so that a
noisy loss cannot end one model's run sooner than the other's.

Both models predict the two parts of the test split of the move-signature split
(``experiment_g8``) under the protocol of the paper's table.  The seen part is a
random sample of the test steps with at least one move and a common signature,
and the held-out part are steps with rarer signatures.  The runs on the full
training split are the nano checkpoints.

Run from the repository root::

    python -m scripts.experiment_g4                  # masks, four trainings, predictions, report
    python -m scripts.experiment_g4 --masks          # the training masks (inside a job)
    python -m scripts.experiment_g4 --run afm_g4_1   # one checkpoint predicts both parts (inside a job)
    python -m scripts.experiment_g4 --repredict      # rerun the predictions of the trained checkpoints
    python -m scripts.experiment_g4 --report-only    # the figure and the table

Outputs in ``outputs/experiment_g4``: ``data_efficiency`` and ``data_efficiency_table``.
"""
import sys

import numpy as np

from scripts.experiment_g8 import (
    AFM_CONFIG, FAST_ANY, MASKS_FLAG, PAIR, PARTS, RECIPE, REPREDICT_FLAG, predict, scores, submit_predictions,
)
from scripts.utils import (
    ANALYSIS_CPU, ANALYSIS_MEM, DISPLAY_NAMES, GPU, MEM, PLACES_NOTE, PLOT, REPORT_ONLY_FLAG, ROOT, RUN_FLAG, SIZES,
    bootstrap, color, load_results, mark, output_dir, ranked_cells, save_figure, save_results, submit,
)

NAME = "experiment_g4"
#: Percent of the training split kept, and the epochs a run of that size trains for.
PERCENT = {1: 300, 10: 100}
#: Queues of a training, which needs more than the four hours of a fast partition.
LONG_ANY = ("amdgpu,h200", "23:00:00")
EXPERIMENT_G8 = "experiment_g8"


def mask_path(percent: int):
    """The masks of the run on ``percent``% of the training split."""
    return output_dir(NAME) / f"train_{percent}.npz"


def masks() -> None:
    """Write the nested seeded training masks; validation is the whole split."""
    split = np.load(output_dir(EXPERIMENT_G8) / "split.npz")
    steps = len(split["train"])
    order = np.random.default_rng(0).permutation(steps)
    val = np.ones(len(split["val"]), dtype=bool)
    for percent in PERCENT:
        train = np.zeros(steps, dtype=bool)
        train[order[: steps * percent // 100]] = True
        np.savez(mask_path(percent), train=train, val=val)


def run(model: str, percent: int) -> str:
    """The model key of one run: the model with its data share appended."""
    return f"{model}_g4_{percent}"


def train_command(model: str, percent: int) -> str:
    """The recipe of Arrow Flow Matching on one GPU, the gradient accumulated to its effective batch."""
    recipe = [f"++model.{k}={AFM_CONFIG[k]}" for k in RECIPE if k not in ("devices", "max_epochs")]
    return (f"python train.py model={model} model_name={model}_nano_g4_{percent} {' '.join(SIZES[model]['nano'])} "
            f"{' '.join(recipe)} ++model.devices=1 accumulate_grad_batches={AFM_CONFIG.devices} "
            f"++model.max_epochs={PERCENT[percent]} ++model.patience={PERCENT[percent]} "
            f"+data.split={mask_path(percent).relative_to(ROOT)}")


def submit_all() -> None:
    """Submit the masks, the four trainings, their predictions and the report."""
    made = submit(f"{NAME}_masks", ANALYSIS_CPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {MASKS_FLAG}\n")
    predictions = []
    for model in PAIR:
        for percent in PERCENT:
            trained = submit(f"{NAME}_{model}_{percent}_train", LONG_ANY, MEM,
                             train_command(model, percent) + "\n", gres=GPU, after=made)
            predictions.append(submit(f"{NAME}_{run(model, percent)}", FAST_ANY, ANALYSIS_MEM,
                                      f"python -m scripts.{NAME} {RUN_FLAG} {run(model, percent)}\n", gres=GPU,
                                      after=trained))
    report = submit(f"{NAME}_report", PLOT, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                    after=":".join(predictions), kind="afterany")
    print(f"Submitted the masks ({made}), the trainings and predictions ({' '.join(predictions)}) and the report ({report})")


def report() -> None:
    """Top-1 and validity of the pair against the share of training data."""
    split = load_results(EXPERIMENT_G8, "split.pkl")
    shares = (*PERCENT, 100)
    name = lambda m, p: m if p == 100 else run(m, p)
    ready = {m: [p for p in shares if (output_dir(NAME if p < 100 else EXPERIMENT_G8) / f"{name(m, p)}.pkl").exists()]
             for m in PAIR}
    stats = {}
    for m in PAIR:
        for p in ready[m]:
            s = scores(split, name(m, p), EXPERIMENT_G8 if p == 100 else NAME)
            stats[m, p] = {"top1": {q: bootstrap(s["top1"][q]) for q in PARTS}, "valid": bootstrap(s["valid"]["seen"]),
                           "conserved": bootstrap(s["conserved"]["seen"]),
                           "unique": bootstrap(s["top1"]["held-out"][s["unique"]["held-out"]])}
    lines = "".join(
        rf"\addplot[color={color(m)}, mark={mark(m)}, thick{', densely dashed' if q == 'held-out' else ''}] "
        rf"coordinates {{" + " ".join(f"({p},{stats[m, p]['top1'][q][0]:.4f})" for p in ready[m])
        + rf"}};\addlegendentry{{{DISPLAY_NAMES[m]}, {q}}}"
        for m in PAIR for q in PARTS
    )
    body = (
        r"\begin{tikzpicture}\begin{axis}[width=9cm, height=6cm, xmode=log, ymajorgrids=true, "
        r"grid style={dashed,opacity=0.3}, label style={font=\small}, tick label style={font=\scriptsize}, "
        r"legend style={font=\scriptsize, draw=none, fill=white, fill opacity=0.8, text opacity=1, "
        r"at={(0.97,0.03)}, anchor=south east}, xlabel={share of the training split (\%)}, ylabel={top-1}, "
        rf"ymin=0, ymax=1, xtick={{{','.join(map(str, shares))}}}, xticklabels={{{','.join(map(str, shares))}}}]"
        + lines + r"\end{axis}\end{tikzpicture}"
    )
    caption = (
        r"Arrow Flow Matching and Discrete FlowER trained on 1\%, 10\% and all of the training split with one "
        r"optimiser recipe, scored under the protocol of the paper's table on the seen (solid) and the held-out "
        r"(dashed) part of the test split of the move-signature split. Both parts are test steps with at least one "
        r"move. The held-out part holds steps with rarer signatures."
    )
    save_figure(output_dir(NAME) / "data_efficiency", body, caption, "10cm")
    keys = [(m, p) for p in shares for m in PAIR if p in ready[m]]
    cells = [[stats[k]["top1"]["seen"], stats[k]["top1"]["held-out"], stats[k]["unique"], stats[k]["valid"],
              stats[k]["conserved"]] for k in keys]
    rows = ranked_cells(cells, [True] * len(keys))
    table = (
        r"\begin{tabular}{@{}lrccccc@{}}\toprule model & data (\%) & top-1, seen & top-1, held-out & "
        r"top-1, held-out, one product & validity, seen & conservation, seen "
        r"\\ \midrule " + " ".join(f"{DISPLAY_NAMES[m]} & {p} & " + " & ".join(r) + r" \\"
                                   for (m, p), r in zip(keys, rows)) + r" \bottomrule\end{tabular}"
    )
    caption = (
        r"Top-1 and validity of the controlled pair against the share of the training split, with 95\% bootstrap "
        r"intervals over steps. \emph{One product} keeps the held-out steps whose reactant has one recorded product, "
        r"where no choice between recorded reactions is involved. Validity is the share of candidates that parse as "
        r"molecules, and conservation the mean share that keeps the reactant's valence electrons, heavy atoms and "
        r"protons." + PLACES_NOTE
    )
    save_figure(output_dir(NAME) / "data_efficiency_table", table, caption, "12cm")


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == [MASKS_FLAG]:
        masks()
    elif args[:1] == [RUN_FLAG]:
        save_results(NAME, predict(args[1]), f"{args[1]}.pkl")
    elif args[:1] == [REPORT_ONLY_FLAG]:
        report()
    elif args[:1] == [REPREDICT_FLAG]:
        submit_predictions(NAME, [run(m, p) for m in PAIR for p in PERCENT])
    else:
        submit_all()


if __name__ == "__main__":
    main()
