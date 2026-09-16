#!/usr/bin/env python3
"""Submit the repeated-measurement study behind the headline table, and plot it.

Every model of the table is trained :data:`TRAIN_SEEDS` times at the ``nano``
width, each of the resulting checkpoints is evaluated :data:`EVAL_SEEDS` times,
and each table entry is the mean over the resulting 25 measurements.  Splitting
the repetition in two is what makes the two sources of spread separable: a
training seed moves the weights, an evaluation seed moves only the candidates
drawn from fixed weights and the pathway subsample they are rolled out on.

The whole study is one submission.  A cache-prep job runs first so that jobs
starting together do not all featurise the same split at once, every training job
waits on it, every evaluation job waits on its own training job, and a final
plotting job waits on all of them and writes ``outputs/table.pdf``.  Nothing has
to be launched by hand once this returns.

Everything the study writes lives under :data:`OUTPUTS`, so it neither reads nor
overwrites anything belonging to the size sweep in ``outputs/runs``.

Run from the repository root::

    python scripts/submit_table.py                  # the whole study
    python scripts/submit_table.py afm electro      # only these models
    python scripts/submit_table.py afm:3            # one training seed
    python scripts/submit_table.py :3               # that seed for every model
    python scripts/submit_table.py afm:3 --eval-only

A resubmitted training seed resumes from its ``last.ckpt``; ``--eval-only`` scores
an existing checkpoint again without touching it.
"""
import sys

from scripts.slurm import EVAL, FEW_CPUS, GPU, PLOT, PREP, submit
from scripts.style import TABLE_MODELS
from scripts.submit_sizes import EVAL_ONLY_FLAG, MAX_EPOCHS, MEM, SIZES, train_queue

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

#: Everything this study writes, kept apart from the size sweep's ``outputs/runs``.
OUTPUTS = "outputs/table"
LOGS = f"{OUTPUTS}/logs"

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


def main() -> None:
    args = sys.argv[1:]
    eval_only = EVAL_ONLY_FLAG in args

    # An empty job id stands for "nothing to wait on", which is what lets an
    # evaluation-only submission reuse the chain below unchanged.
    prep = "" if eval_only else submit(
        "table_prep", PREP, PREP_MEM, "python scripts/prep_caches.py\n", logs=LOGS,
    )
    print(f"Cache prep: job {prep or '-'}")

    eval_ids = []
    for model, seed in runs([a for a in args if a != EVAL_ONLY_FLAG]):
        overrides = " ".join(SIZES[model][SIZE])
        queue = train_queue(model, SIZE)
        run = f"{model}_{SIZE}_s{seed}"
        train = "" if eval_only else submit(
            f"{run}_train", queue, MEM,
            f"python train.py model={model} model_name={run} seed={seed} "
            f"outputs_dir={OUTPUTS} +model.max_epochs={MAX_EPOCHS} {overrides}\n",
            gres=GPU, after=prep, logs=LOGS,
        )
        # The five evaluation seeds share one job: each is a single pass over the
        # test split at the smallest width, and chaining them costs one queue wait
        # instead of five.
        ckpt = f"{OUTPUTS}/runs/{run}/checkpoints/best.ckpt"
        passes = "".join(
            f"python eval.py model={model} model_name={run}_e{e} seed={e} "
            f"ckpt_path={ckpt} outputs_dir={OUTPUTS} model.decode={DECODE} "
            f"model.ranking={RANKING} {overrides}\n"
            for e in EVAL_SEEDS
        )
        evaluate = submit(
            f"{run}_eval", EVAL, MEM, passes, gres=GPU, after=train, logs=LOGS,
        )
        eval_ids.append(evaluate)
        print(f"Submitted {run}: train {train or '-'} on {queue[0]}, "
              f"eval {evaluate} on {EVAL[0]}")

    # ``afterany``: the table is drawn from whatever finished, and reports how many
    # repetitions each of its entries rests on, rather than being cancelled
    # outright because one run of one model failed.
    plot = submit(
        "table_plot", PLOT, PLOT_MEM, "python scripts/plot_table.py\n",
        after=":".join(eval_ids), kind="afterany", cpus=FEW_CPUS, logs=LOGS,
    )
    print(f"Submitted table plot as job {plot} after {len(eval_ids)} evaluation jobs")


if __name__ == "__main__":
    main()
