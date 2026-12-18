#!/usr/bin/env python3
"""The comparison of the nine models at the smallest width, over repeated runs.

Paper outputs
-------------
* Table 2, the nine models at the smallest width; its accuracy, validity, conservation and score columns are
  the means written here, and its two cost columns come from ``experiment_9``.
* Table 33, the same table with the sample standard deviation of every entry, which this script subscripts
  to each mean.

Every model of the table is trained :data:`TRAIN_SEEDS` times at the ``nano``
width, each of the resulting checkpoints is evaluated :data:`EVAL_SEEDS` times,
and each table entry is the mean over the resulting 25 measurements.  Splitting
the repetition in two is what makes the two sources of spread separable: a
training seed moves the weights, an evaluation seed moves only the candidates
drawn from fixed weights and the pathway subsample they are rolled out on.

The whole study is one submission.  A cache-prep job runs first so that jobs
starting together do not all featurise the same split at once, every training job
waits on it, every evaluation job waits on its own training job, and a final
job waits on all of them and draws the table.  A run that has not finished simply
is not there, so the table can be drawn at any point and says, per model, how
many repetitions it rests on.  The columns, the row order and the colouring of
the three best entries per column follow Table 2 of the paper exactly.

Everything the study writes lives under :data:`OUTPUTS`, so it neither reads nor
overwrites anything belonging to the size sweep in ``outputs/runs``.

Run from the repository root::

    python -m scripts.experiment_1                  # the whole study
    python -m scripts.experiment_1 afm electro      # only these models
    python -m scripts.experiment_1 afm:3            # one training seed
    python -m scripts.experiment_1 :3               # that seed for every model
    python -m scripts.experiment_1 afm:3 --eval-only
    python -m scripts.experiment_1 --report-only    # redraw the table
    python -m scripts.experiment_1 --prep           # build the featurisation caches

A resubmitted training seed resumes from its ``last.ckpt``; ``--eval-only`` scores
an existing checkpoint again without touching it.
"""
import json
import math
import sys
from pathlib import Path

from pylatex import NoEscape

from utils import composite_score
from scripts.utils import (
    EVAL, EVAL_ONLY_FLAG, FEW_CPUS, FILTER, FILTER_DRAWS, FILTERED_MODELS, GPU, MAX_EPOCHS, MEM, PLOT, PREP,
    REPORT_ONLY_FLAG, TABLE_MODELS, TABLE_RULE, colored, compile_pdf, document,
    model_overrides, places, prep_caches, row_label, submit,
)
from scripts.experiment_2 import train_queue

#: Flag that builds the featurisation caches, the first job of the study.
PREP_FLAG = "--prep"

#: Width every model of the table is compared at.
SIZE = "nano"
#: Training seeds, one checkpoint each.
TRAIN_SEEDS = tuple(range(5))
#: Evaluation seeds each checkpoint is scored under.  The seed drives both the
#: sampler that draws the candidates and the subsample of pathways the roll-out
#: metric is measured on, so the spread it produces is that of the whole
#: measurement and not of the decoder alone.
EVAL_SEEDS = tuple(range(5))
#: The single protocol the table is reported under: candidates drawn from the
#: model and ranked by how often each product arrived.  It is the one regime all
#: nine models can fill, ``flower`` having neither a beam to extend nor a
#: per-candidate score to rank by.
DECODE, RANKING = "sample", "frequency"

#: The rows of the table, each filtered model followed by its filtered row.
ROWS = tuple(row for m in TABLE_MODELS for row in (m, f"{m}{FILTER}")[:1 + (m in FILTERED_MODELS)])

#: Everything this study writes, kept apart from the size sweep's ``outputs/runs``.
OUTPUTS = "outputs/experiment_1"

#: Host memory of the cache-prep job, which holds a whole split's records.  The
#: featurisation caches are shared by every run, so they are built once, up
#: front.  With the caches already on disk the job just reads them and exits,
#: which is what makes it safe to leave in the chain unconditionally.
PREP_MEM = "128000"
#: Host memory of the plotting job, a LaTeX compile over a few hundred JSON files.
PLOT_MEM = "16000"


def runs(args: list[str]) -> list[tuple[str, int]]:
    """Expand the command line into ``(model, training seed)`` pairs.

    Parameters
    ----------
    args : list of str
        Model names, each standing for all of :data:`TRAIN_SEEDS`, or
        ``model:seed`` for a single one.  A bare ``:seed`` stands for that seed
        of every model in the table.  Empty means the whole table.

    Returns
    -------
    list of (str, int)
        One entry per training run to submit.
    """
    pairs = []
    for arg in args or TABLE_MODELS:
        model, _, seed = arg.partition(":")
        models = [model] if model else TABLE_MODELS
        seeds = [int(seed)] if seed else TRAIN_SEEDS
        pairs.extend((m, s) for m in models for s in seeds)
    return pairs


RUNS_DIR = Path(OUTPUTS) / "runs"
OUTPUT_FILE = Path(OUTPUTS) / "table"

#: Decimal places every entry is printed and ranked at.  Ranking on the printed
#: value rather than on the full float is what makes ties in the table ties in the
#: colouring too.
PRECISION = 4

#: The metric each column reports, as a function of one run's metrics dict.  The
#: accuracies are read off the Top-k curve, validity and conservation at the
#: macro/meank protocol -- every step weighted equally, every candidate in the
#: budget scored -- and the overall score is derived rather than stored.
COLUMNS = (
    ("top-1", lambda m: m["step_accuracy"][0]),
    ("top-3", lambda m: m["step_accuracy"][2]),
    ("top-5", lambda m: m["step_accuracy"][4]),
    ("top-10", lambda m: m["step_accuracy"][9]),
    ("path@1", lambda m: m["pathway_accuracy"][0]),
    ("valid.", lambda m: m["validity_macro_meank"]),
    ("elec.", lambda m: m["electron_macro_meank"]),
    ("atom", lambda m: m["heavy_atom_macro_meank"]),
    ("prot.", lambda m: m["proton_macro_meank"]),
    ("score", composite_score),
)

#: Width the table and its note are typeset into.  The tabular is scaled to it, so
#: the note below wraps to exactly the width of the table above it.
WIDTH = "19cm"


def load_runs(runs_dir: Path) -> dict[str, list[dict]]:
    """Collect the finished repetitions of each model.

    Parameters
    ----------
    runs_dir : Path
        Directory holding one subdirectory per ``{row}_{size}_s{t}_e{e}`` run.

    Returns
    -------
    dict
        ``{row: [metrics, ...]}`` over :data:`ROWS`, rows with no finished repetition omitted.
    """
    found = {
        model: [
            json.loads(path.read_text())
            for path in sorted(
                runs_dir.glob(f"{model}_{SIZE}_s*_e*/metrics_{DECODE}_{RANKING}.json")
            )
        ]
        for model in ROWS
    }
    return {model: runs for model, runs in found.items() if runs}


def spread(values: list[float]) -> float:
    """Sample standard deviation of ``values``, and zero for a single value."""
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1))


def cell(mean: float, deviation: float, place: int) -> str:
    """Typeset one entry as its mean with the spread subscripted, coloured by place."""
    return colored(rf"${mean:.{PRECISION}f}_{{\pm {deviation:.{PRECISION}f}}}$", place)


def build_rows(runs: dict[str, list[dict]]) -> list[str]:
    """Typeset one LaTeX row per model, colouring the three best entries per column.

    Parameters
    ----------
    runs : dict
        Finished repetitions per model, as returned by :func:`load_runs`.

    Returns
    -------
    list of str
        One row per entry of :data:`ROWS` with runs, in that order.
    """
    models = [m for m in ROWS if m in runs]
    values = {
        header: [[read(r) for r in runs[m]] for m in models] for header, read in COLUMNS
    }
    ranks = {header: places([sum(v) / len(v) for v in col], precision=PRECISION) for header, col in values.items()}
    rows = []
    for i, model in enumerate(models):
        params = sum(r["num_params"] for r in runs[model]) / len(runs[model]) / 1e6
        entries = [
            cell(sum(values[header][i]) / len(values[header][i]),
                 spread(values[header][i]), ranks[header][i])
            for header, _ in COLUMNS
        ]
        name = row_label(model)
        emphasised = rf"\textbf{{{name}}}" if model == "afm" else name
        rows.append(
            f"{emphasised} & {len(runs[model])} & {params:.2f}\\,M & " + " & ".join(entries) + r" \\"
        )
    return rows


def build_table(runs: dict[str, list[dict]], output_file: Path) -> None:
    """Compile the table to a standalone PDF.

    Parameters
    ----------
    runs : dict
        Finished repetitions per model, as returned by :func:`load_runs`.
    output_file : Path
        Output path without extension.
    """
    doc = document(tikz=False)

    rows = build_rows(runs)
    # The rule separating the five baselines from ELECTRO and the three flow models sits after
    # however many baselines actually have runs, so a partially finished study
    # still rules off in the right place.
    baselines = sum(1 for m in TABLE_MODELS[:TABLE_RULE] if m in runs)
    body = "\n".join(rows[:baselines] + [r"\midrule "] + rows[baselines:])
    header = " & ".join(["model", "reps", "params"] + [h for h, _ in COLUMNS])
    repetitions = ", ".join(str(n) for n in sorted({len(r) for r in runs.values()}))

    doc.append(NoEscape(
        rf"\begin{{minipage}}{{{WIDTH}}}"
        r"\centering"
        r"{\large\bfseries The comparison at the smallest width, over repeated runs}"
        r"\par\medskip"
        r"\setlength{\tabcolsep}{4pt}"
        rf"\resizebox{{{WIDTH}}}{{!}}{{"
        r"\begin{tabular}{@{}lrrrrrrrrrrrr@{}}"
        r"\toprule "
        rf"{header} \\"
        r"\midrule "
        rf"{body}"
        r"\bottomrule "
        r"\end{tabular}}"
        r"\par\medskip"
        r"\footnotesize Every model is trained five times and each checkpoint is "
        r"evaluated five times, so an entry is the mean over up to 25 measurements "
        r"with the sample standard deviation subscripted. The \emph{reps} column "
        rf"gives how many of them the row rests on (present: {repetitions}). "
        r"Candidates are drawn by sampling and ranked by frequency, the one "
        r"protocol every model can fill. Path@1 is the recursive roll-out; the "
        r"last four columns are validity and electron, heavy-atom and proton "
        r"conservation, each averaged over the candidate budget; the score column "
        r"is the geometric-mean composite. In each column the "
        r"{\color{okc}\textbf{1st}}, {\color{elec}\textbf{2nd}} and "
        r"{\color{nogo}\textbf{3rd}} best mean is coloured, ties sharing a place. "
        r"The top-1 ceiling induced by branching in the data is 0.8840."
        r"\end{minipage}"
    ))

    compile_pdf(doc, output_file)



def submit_study(args: list[str]) -> None:
    """Submit the cache preparation, the trainings, the evaluations and the table job."""
    eval_only = EVAL_ONLY_FLAG in args

    # An empty job id stands for "nothing to wait on", which is what lets an
    # evaluation-only submission reuse the chain below unchanged.
    prep = "" if eval_only else submit(
        "table_prep", PREP, PREP_MEM, f"python -m scripts.experiment_1 {PREP_FLAG}\n",
    )
    print(f"Cache prep: job {prep or '-'}")

    eval_ids = []
    for model, seed in runs([a for a in args if a != EVAL_ONLY_FLAG]):
        overrides = model_overrides(model, SIZE)
        queue = train_queue(model, SIZE)
        run = f"{model}_{SIZE}_s{seed}"
        train = "" if eval_only else submit(
            f"{run}_train", queue, MEM,
            f"python train.py {overrides} model_name={run} seed={seed} "
            f"outputs_dir={OUTPUTS} +model.max_epochs={MAX_EPOCHS}\n",
            gres=GPU, after=prep,
        )
        # The five evaluation seeds share one job: each is a single pass over the
        # test split at the smallest width, and chaining them costs one queue wait
        # instead of five.
        ckpt = f"{OUTPUTS}/runs/{run}/checkpoints/best.ckpt"
        passes = "".join(
            f"python eval.py {overrides} model_name={run}_e{e} seed={e} "
            f"ckpt_path={ckpt} outputs_dir={OUTPUTS} model.decode={DECODE} model.ranking={RANKING}\n"
            for e in EVAL_SEEDS
        )
        evaluate = submit(
            f"{run}_eval", EVAL, MEM, passes, gres=GPU, after=train,
        )
        eval_ids.append(evaluate)
        # The filtered row scores the same checkpoint under the same seeds, in a job
        # of its own, as every pass draws three times the chains.
        filtered = [submit(
            f"{run}{FILTER}_eval", EVAL, MEM, passes.replace(f"model_name={run}_", f"model_name={model}{FILTER}_{SIZE}_s{seed}_")
            .replace("\n", f" model.filter_draws={FILTER_DRAWS}\n"), gres=GPU, after=train,
        )] if model in FILTERED_MODELS else []
        eval_ids.extend(filtered)
        print(f"Submitted {run}: train {train or '-'} on {queue[0]}, "
              f"eval {evaluate} {' '.join(filtered)} on {EVAL[0]}")

    # ``afterany``: the table is drawn from whatever finished, and reports how many
    # repetitions each of its entries rests on, rather than being cancelled
    # outright because one run of one model failed.
    plot = submit(
        "table_plot", PLOT, PLOT_MEM, f"python -m scripts.experiment_1 {REPORT_ONLY_FLAG}\n",
        after=":".join(eval_ids), kind="afterany", cpus=FEW_CPUS,
    )
    print(f"Submitted table plot as job {plot} after {len(eval_ids)} evaluation jobs")



def main() -> None:
    args = sys.argv[1:]
    if REPORT_ONLY_FLAG in args:
        data = load_runs(RUNS_DIR)
        if data:
            build_table(data, OUTPUT_FILE)
        else:
            print(f"No finished repetitions under {RUNS_DIR}; nothing to plot.")
    elif PREP_FLAG in args:
        prep_caches({a for a in args if a != PREP_FLAG})
    else:
        submit_study(args)


if __name__ == "__main__":
    main()
