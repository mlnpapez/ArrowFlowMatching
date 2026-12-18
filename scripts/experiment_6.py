"""Data efficiency, and the paper's table and figure of the three shifts.

Paper outputs
-------------
* Table 4 and Figure 15, the four models under the three shifts, as ``paper/figs/shift_table.tex`` and
  ``paper/figs/shift.tex``. Both combine the move-signature split and its few-shot adaptation
  (``experiment_5``) with the runs trained on a share of the data below.
* Table 34, the models trained on 1%, 10% and all of the training split, as ``paper/figs/g4_table.tex``.

Arrow Flow Matching conserves electrons and emits valid molecules by
construction, while the other models have to learn both from data.  Every model
trains on the same seeded 1% and 10% of the training split, with three training
seeds.  Arrow Flow Matching and Discrete FlowER use the optimiser of
``configs/model/afm.yaml``: the same effective batch, rate and warmup, on one GPU
with the gradient accumulated over as many batches as the recipe has GPUs.
ELECTRO and Continuous FlowER use their own settings.  A smaller split gives
fewer optimiser steps per epoch, so the epochs are raised.  Every run trains for
its whole budget without early stopping, and the lowest validation loss picks the
checkpoint, so that a noisy loss cannot end one model's run sooner than another's.

Every model predicts the two parts of the test split of the move-signature split
(``experiment_5``) under the protocol of Table 2.  The seen part is a
random sample of the test steps with at least one move and a common signature,
and the held-out part are steps with rarer signatures.  The runs on the full
training split are the nano checkpoints.

The report also writes Table 4 and the three-panel figure of the paper's
generalisation question, which combine the move-signature split, its few-shot
adaptation and these runs, all averaged over the training seeds.

Run from the repository root::

    python -m scripts.experiment_6                    # every missing stage, for every model and seed
    python -m scripts.experiment_6 --masks            # the training masks (inside a job)
    python -m scripts.experiment_6 --run afm_g4_1_s1  # one checkpoint predicts both parts (inside a job)
    python -m scripts.experiment_6 --repredict        # rerun the predictions of the trained checkpoints
    python -m scripts.experiment_6 --report-only      # the figures and the tables

Outputs in ``outputs/experiment_6``: ``data_efficiency`` and ``data_efficiency_table``;
in ``paper/figs``: ``shift.tex`` and ``shift_table.tex``.
"""
import sys

import numpy as np

from scripts.experiment_5 import (
    AFM_CONFIG, LONG_ANY, MASKS_FLAG, MODELS, PAIR, PARTS, REPREDICT_FLAG, ROWS, SEEDS, SHOTS, SUFFIX, TABLE_SEEDS,
    TABLE_SHOT, available, averaged, done, keyed, predict, predict_job, recipe, revised, seeded, selection,
    submit_predictions, write_table,
)
from scripts.utils import (
    ANALYSIS_CPU, ANALYSIS_MEM, DISPLAY_NAMES, FILTER, FILTERED_MODELS, GPU, MEM, PAPER_FIGS, PLACES_NOTE, PLOT,
    REPORT_ONLY_FLAG, ROOT, RUN_FLAG, color, family, legend_name, line, load_results, mark, model_overrides, output_dir,
    ranked_cells, row_label, run_name, save_body, save_figure, save_results, submit,
)

NAME = "experiment_6"
#: Percent of the training split kept, and the epochs a run of that size trains for.
PERCENT = {1: 300, 10: 100}
EXPERIMENT_G8 = "experiment_5"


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


def run(model: str, percent: int, seed: int = 0) -> str:
    """The model key of one run: the model with its data share and training seed appended."""
    return seeded(f"{model}_g4_{percent}", seed)


def train_command(model: str, percent: int, seed: int) -> str:
    """One training on ``percent``% of the training split.

    The controlled pair runs the recipe of Arrow Flow Matching on one GPU, the
    gradient accumulated to its effective batch.
    """
    single = f"++model.devices=1 accumulate_grad_batches={AFM_CONFIG.devices}" * (family(model) in PAIR)
    return (f"python train.py {model_overrides(model)} model_name={run_name(run(model, percent, seed))} "
            f"seed={seed} {' '.join(recipe(model, PERCENT[percent]))} {single} "
            f"+data.split={mask_path(percent).relative_to(ROOT)}")


def submit_missing(models: list[str], seeds: list[int]) -> None:
    """Submit every training and prediction whose output is not on disk, for the given models and seeds, and the report."""
    made = "" if mask_path(max(PERCENT)).exists() else submit(
        f"{NAME}_masks", ANALYSIS_CPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {MASKS_FLAG}\n")
    jobs = []
    for model in models:
        for seed in seeds:
            for percent in PERCENT:
                key = run(model, percent, seed)
                trained = "" if done(run_name(key)) else submit(
                    f"{NAME}_{key}_train", LONG_ANY, MEM, train_command(model, percent, seed) + "\n", gres=GPU,
                    after=made)
                jobs += [predict_job(NAME, name, trained) for name in (key, key + FILTER)[:1 + (model in FILTERED_MODELS)]
                         if not (output_dir(NAME) / f"{name}.pkl").exists()]
    report = submit(f"{NAME}_report", PLOT, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                    after=":".join(jobs), kind="afterany")
    print(f"Submitted {len(jobs)} predictions with their trainings, and the report ({report})")


#: The conditions of the paper's trade-off panel, as (label, pgfplots mark).
CONDITIONS = (("all data", "o"), ("10\\% of the data", "square"), ("1\\% of the data", "triangle"),
              ("unseen comb.", "diamond"))


def stats(split: dict) -> dict:
    """Every quantity of :func:`scripts.experiment_5.summary` at the seeds of the tables, per row and condition.

    The conditions are ``full`` (the full-data checkpoint), the shares of
    :data:`PERCENT`, ``unseen`` (retrained on the move-signature split) and
    ``k`` for each few-shot budget.  A condition with no run on disk is left out.
    """
    names = lambda m: {
        "full": ([m], EXPERIMENT_G8), **{p: ([keyed(m, f"_g4_{p}", seed) for seed in TABLE_SEEDS], NAME) for p in PERCENT},
        "unseen": ([keyed(m, SUFFIX, seed) for seed in TABLE_SEEDS], EXPERIMENT_G8),
        **{f"k{k}": ([keyed(m, SUFFIX, seed, f"_k{k}") for seed in TABLE_SEEDS], EXPERIMENT_G8) for k in SHOTS},
    }
    return {m: {c: averaged(split, n, e) for c, (n, e) in names(m).items() if available(n, e)} for m in ROWS}


def appendix(table: dict) -> None:
    """Top-1, validity and conservation of every model against the share of training data."""
    shares = (*PERCENT, 100)
    key = lambda p: "full" if p == 100 else p
    ready = {m: [p for p in shares if key(p) in table[m]] for m in ROWS}
    lines = "".join(
        rf"\addplot[color={color(m)}, mark={mark(m)}, thick{', densely dashed' if q == 'held-out' else ''}] "
        rf"coordinates {{" + " ".join(f"({p},{table[m][key(p)][f'top1/{q}']:.4f})" for p in ready[m])
        + rf"}};\addlegendentry{{{DISPLAY_NAMES[m]}, {q}}}"
        for m in MODELS for q in PARTS if ready[m]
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
        r"Every model trained on 1\%, 10\% and all of the training split, scored under the protocol of the paper's "
        r"table on the seen (solid) and the held-out (dashed) part of the test split of the move-signature split, "
        r"averaged over the training seeds. Both parts are test steps with at least one move. The held-out part holds "
        r"steps with rarer signatures."
    )
    save_figure(output_dir(NAME) / "data_efficiency", body, caption, "10cm")
    keys = [(m, p) for p in shares for m in ROWS if p in ready[m]]
    point = lambda v: (v, v, v)
    cells = [[point(table[m][key(p)][q]) for q in ("top1/seen", "top1/held-out", "unique/held-out", "valid/seen",
                                                    "electron/seen", "atom/seen", "proton/seen")] for m, p in keys]
    rows = ranked_cells(cells, [True] * len(keys), show=lambda v: f"{v[0]:.3f}")
    body = (
        r"\begin{tabular}{@{}lrccccccc@{}}\toprule & & \multicolumn{3}{c}{top-1} & \multicolumn{4}{c}{seen part} \\ "
        r"\cmidrule(lr){3-5}\cmidrule(l){6-9} model & data (\%) & seen & held-out & one product & valid. & elec. & "
        r"atom & prot. \\ \midrule "
        + " ".join(revised(m, [row_label(m), str(p), *r]) for (m, p), r in zip(keys, rows)) + r" \bottomrule\end{tabular}"
    )
    caption = (
        r"Top-1, validity and conservation against the share of the training split, averaged over the training "
        r"seeds. \emph{One product} keeps the held-out steps whose reactant has one recorded product, where no choice "
        r"between recorded reactions is involved. Validity is the share of candidates that parse as molecules, "
        r"electron the share that keeps the reactant's valence electrons, and conservation the mean of the electron, "
        r"heavy-atom and proton checks." + PLACES_NOTE
    )
    save_figure(output_dir(NAME) / "data_efficiency_table", body, caption, "14cm")
    write_table("g4_table", body)


def paper_table(table: dict) -> None:
    """The paper's table of the generalisation question, as a bare tabular in :data:`PAPER_FIGS`.

    Three shifts are compared: the held-out part of the move-signature split for
    a model retrained on it, the same part after fine-tuning on ten examples per
    held-out signature, and the seen part for a model trained on 1% of the data.
    A model without runs of a shift gets dashes.
    """
    columns = (("unseen", "held-out", ("top1", "valid", "electron", "score")),
               (f"k{TABLE_SHOT}", "held-out", ("top1", "valid", "electron", "score")),
               (1, "seen", ("top1", "valid", "electron", "score")))
    cells = [[(lambda v: (v, v, v))(table[m][c][f"{q}/{p}"]) if c in table[m] else "--"
              for c, p, qs in columns for q in qs] for m in ROWS]
    rows = ranked_cells(cells, [True] * len(ROWS), show=lambda v: f"{v[0]:.3f}")
    names = [rf"\textbf{{{DISPLAY_NAMES[m]}}}" if m == "afm" else row_label(m) for m in ROWS]
    body = (
        r"\begin{tabular}{@{}l" + "r" * sum(len(qs) for _, _, qs in columns) + r"@{}}" "\n\\toprule\n"
        r"& \multicolumn{4}{c}{unseen combination} & \multicolumn{4}{c}{ten examples} & \multicolumn{4}{c}{1\% of the data} \\"
        "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}" "\n"
        r"model & top-1 & valid. & elec. & score & top-1 & valid. & elec. & score & top-1 & valid. & elec. & score \\" "\n\\midrule\n"
        + "\n".join(revised(m, [n, *r]) for m, n, r in zip(ROWS, names, rows)) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write_table("shift_table", body)


def paper_figure(table: dict) -> None:
    """The paper's three-panel figure of the generalisation question, one short row in :data:`PAPER_FIGS`.

    (a) The trade-off between top-1 and electron conservation under every shift:
    one point per model and condition.  (b) Top-1 on the held-out part against
    the examples per held-out signature.  (c) The three-pillar score on the seen
    part against the share of training data.  Every row of :data:`ROWS` is drawn in
    the colour of its model, a filtered model dashed and open, random orders dotted.
    """
    conditions = ("full", 10, 1, "unseen")
    part = lambda c: "held-out" if c == "unseen" else "seen"
    points = "".join(
        rf"\addplot[only marks, color={color(family(m))}, mark={shape}, mark size=1.8pt, thick, forget plot"
        rf"{', mark options={fill=white}' * (m != family(m))}] coordinates "
        rf"{{({table[m][c][f'top1/{part(c)}']:.4f},{table[m][c][f'electron/{part(c)}']:.4f})}};"
        for m in ROWS for c, (_, shape) in zip(conditions, CONDITIONS) if c in table[m]
    )
    key = "".join(rf"\addlegendimage{{{line(m)}, thick}}\addlegendentry{{{legend_name(m)}}}"
                  for m in ROWS) + "".join(
        rf"\addlegendimage{{only marks, mark={shape}, ink, thick}}\addlegendentry{{{label}}}" for label, shape in CONDITIONS)
    budget = (0, *SHOTS)
    shot = lambda k: "unseen" if k == 0 else f"k{k}"
    shots = "".join(
        rf"\addplot[{line(m)}, thick] coordinates {{"
        + " ".join(f"({budget.index(k)},{table[m][shot(k)]['top1/held-out']:.4f})" for k in budget if shot(k) in table[m])
        + "};" for m in ROWS
    )
    shares = (*PERCENT, 100)
    share = lambda p: "full" if p == 100 else p
    scores = "".join(
        rf"\addplot[{line(m)}, thick] coordinates {{"
        + " ".join(f"({p},{table[m][share(p)]['score/seen']:.4f})" for p in shares if share(p) in table[m]) + "};"
        for m in ROWS
    )
    body = (
        r"\begin{tikzpicture}\begin{groupplot}[group style={group name=shift, group size=3 by 1, horizontal sep=26pt}, "
        r"width=4.1cm, height=3.6cm, ymajorgrids=true, grid style={dashed,opacity=0.3}, "
        r"label style={font=\tiny}, tick label style={font=\tiny}, title style={font=\scriptsize, yshift=-4pt}, "
        r"xlabel shift=-4pt, ylabel shift=-5pt, every axis plot/.append style={mark size=1.4pt}]"
        r"\nextgroupplot[title={(a) Top-1 and conservation}, xlabel={top-1}, ylabel={electron conservation}, "
        r"legend style={font=\tiny, draw=none, fill=none, legend columns=4, cells={anchor=west}, "
        r"/tikz/every even column/.append style={column sep=3pt}}, legend to name=shiftkey]" + key + points
        + rf"\nextgroupplot[title={{(b) Few examples}}, xlabel={{examples per combination}}, "
          rf"ylabel={{top-1}}, xtick={{0,...,{len(budget) - 1}}}, xticklabels={{{','.join(map(str, budget))}}}]" + shots
        + r"\nextgroupplot[title={(c) Scarce data}, xmode=log, xlabel={share of the data (\%)}, "
          r"ylabel={score}, xtick={1,10,100}, xticklabels={1,10,100}]" + scores
        + r"\end{groupplot}\node[anchor=north] at ([yshift=-0.5cm]shift c2r1.south) "
          r"{\pgfplotslegendfromname{shiftkey}};\end{tikzpicture}"
    )
    save_body(PAPER_FIGS / "shift", body)


def report() -> None:
    """The data-efficiency figure and Table 34, and Table 4 and Figure 15 of the three shifts."""
    split = load_results(EXPERIMENT_G8, "split.pkl")
    table = stats(split)
    appendix(table)
    paper_table(table)
    paper_figure(table)


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == [MASKS_FLAG]:
        masks()
    elif args[:1] == [RUN_FLAG]:
        save_results(NAME, predict(args[1]), f"{args[1]}.pkl")
    elif args[:1] == [REPORT_ONLY_FLAG]:
        report()
    elif args[:1] == [REPREDICT_FLAG]:
        submit_predictions(NAME, [run(m, p, seed) for m in MODELS for p in PERCENT for seed in SEEDS
                                  if (output_dir(NAME) / f"{run(m, p, seed)}.pkl").exists()])
    else:
        submit_missing(*selection(args))


if __name__ == "__main__":
    main()
