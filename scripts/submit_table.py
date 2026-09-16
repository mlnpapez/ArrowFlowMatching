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
from pathlib import Path

from scripts.style import TABLE_MODELS
from scripts.submit_sizes import (
    CPUS,
    EVAL_ONLY_FLAG,
    EVAL_PART,
    EVAL_WALLTIME,
    GPU,
    HEADER,
    MAX_EPOCHS,
    MEM,
    SIZES,
    directives,
    partition_for,
    sbatch,
)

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

#: The featurisation caches are shared by every run, so they are built once,
#: up front, on a CPU partition long enough for the full RDKit pass over the
#: training split.  With the caches already on disk the job just reads them and
#: exits, which is what makes it safe to leave in the chain unconditionally.
PREP_PART = "amdlong"
PREP_WALLTIME = "2-00:00:00"
PREP_MEM = "128000"
#: The plot is a LaTeX compile over a few hundred small JSON files.
PLOT_PART = "amdfast"
PLOT_WALLTIME = "1:00:00"
PLOT_MEM = "16000"
PLOT_CPUS = 4


def submit(
    job: str, partition: str, walltime: str, mem: str, body: str,
    gres: str = "", after: str = "", kind: str = "afterok", cpus: int = CPUS,
) -> str:
    """Format one job around :data:`scripts.submit_sizes.HEADER` and submit it.

    Parameters
    ----------
    job : str
        Queue entry name, which also names the log file under :data:`LOGS`.
    partition, walltime, mem : str
        Reservation.
    body : str
        Shell commands appended after the preamble.
    gres : str
        :data:`scripts.submit_sizes.GPU` for a GPU job, empty for a CPU one.
    after : str
        Job id this one waits on, or empty for no dependency.  Several ids are
        given colon-separated, as SLURM takes them.
    kind : str
        Dependency type: ``afterok`` where the downstream job is meaningless
        without its input, ``afterany`` where it should still run on what did
        finish.
    cpus : int
        Cores reserved; the default is the DataLoader's worker count, which only
        a training or evaluation job needs.

    Returns
    -------
    str
        The submitted job's id.
    """
    dependency = f"#SBATCH --dependency={kind}:{after}" if after else ""
    script = HEADER.format(
        partition=partition, cpus=cpus, mem=mem, walltime=walltime, job=job,
        logs=LOGS, extra=directives(gres, dependency), root=Path(__file__).parent.parent,
    ) + body
    return sbatch(script)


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
    Path(LOGS).mkdir(parents=True, exist_ok=True)

    # An empty job id stands for "nothing to wait on", which is what lets an
    # evaluation-only submission reuse the chain below unchanged.
    prep = "" if eval_only else submit(
        "table_prep", PREP_PART, PREP_WALLTIME, PREP_MEM,
        "python scripts/prep_caches.py\n",
    )
    print(f"Cache prep: job {prep or '-'}")

    eval_ids = []
    for model, seed in runs([a for a in args if a != EVAL_ONLY_FLAG]):
        overrides = " ".join(SIZES[model][SIZE])
        partition, walltime = partition_for(model, SIZE)
        run = f"{model}_{SIZE}_s{seed}"
        train = "" if eval_only else submit(
            f"{run}_train", partition, walltime, MEM,
            f"python train.py model={model} model_name={run} seed={seed} "
            f"outputs_dir={OUTPUTS} +model.max_epochs={MAX_EPOCHS} {overrides}\n",
            gres=GPU, after=prep,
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
            f"{run}_eval", EVAL_PART, EVAL_WALLTIME, MEM, passes, gres=GPU, after=train,
        )
        eval_ids.append(evaluate)
        print(f"Submitted {run}: train {train or '-'} on {partition}, "
              f"eval {evaluate} on {EVAL_PART}")

    # ``afterany``: the table is drawn from whatever finished, and reports how many
    # repetitions each of its entries rests on, rather than being cancelled
    # outright because one run of one model failed.
    plot = submit(
        "table_plot", PLOT_PART, PLOT_WALLTIME, PLOT_MEM,
        "python scripts/plot_table.py\n",
        after=":".join(eval_ids), kind="afterany", cpus=PLOT_CPUS,
    )
    print(f"Submitted table plot as job {plot} after {len(eval_ids)} evaluation jobs")


if __name__ == "__main__":
    main()
