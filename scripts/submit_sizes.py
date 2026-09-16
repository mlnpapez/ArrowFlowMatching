#!/usr/bin/env python3
"""Submit the model-size sweep: every model at five parameter budgets, 100 epochs.

Each model is trained at sizes nano < micro < mini < small < base (base == the
canonical ~20M config), then evaluated on the full test split.  Runs are named
``{model}_{size}`` so plot_params_vs_metrics.py can group them and
plot_model_comparison.py can read the ``_base`` entries.  Small sizes go to the
abundant A100 partition; the two largest (tuned for H200 memory) go to H200,
chained across multiple jobs so 100 epochs fits within h200long's 3-day cap.
"""
import subprocess
import sys
from pathlib import Path

#: Per-model, per-size Hydra overrides (width knobs), pinned from
#: scripts/param_scan.py measurements to span ~1-6M (nano) .. ~20M (base).  Every
#: model's ``base`` is scaled to ~20M for an equal-budget comparison; the weight-
#: shared electro/reactron_faithful (tiny at their faithful default width) are
#: widened to match.  The x-axis uses the measured ``num_params`` per run, so the
#: exact counts need not align across models -- only span a comparable range.
SIZES: dict[str, dict[str, list[str]]] = {
    "electro": {
        "nano":  ["model.dim=256"],
        "micro": ["model.dim=384"],
        "mini":  ["model.dim=512"],
        "small": ["model.dim=768"],
        "base":  ["model.dim=1024"],
    },
    "reactron_faithful": {
        "nano":  ["model.dim=160"],
        "micro": ["model.dim=256"],
        "mini":  ["model.dim=384"],
        # The faithful default (dim 128) uses lr 5e-4; at 4-5x that width the two
        # largest sizes diverge to NaN by epoch ~3, so their peak rate is lowered
        # and the warmup lengthened for stability (wider stacks need a cooler lr).
        "small": ["model.dim=512", "model.lr=2.0e-4", "model.warmup_steps=2000"],
        "base":  ["model.dim=608", "model.lr=2.0e-4", "model.warmup_steps=2000"],
    },
    "reactron": {
        "nano":  ["model.dim=96"],
        "micro": ["model.dim=160"],
        "mini":  ["model.dim=224"],
        "small": ["model.dim=288"],
        "base":  ["model.dim=384"],
    },
    "flower": {
        "nano":  ["model.emb_dim=128", "model.enc_filter_size=512"],
        # flower's ODE NaNs for emb_dim whose per-head width (emb/16) is not a
        # multiple of 8: emb160 (10) and emb192 (12) both diverge deterministically
        # in epoch 0 (reproduced across lr 3e-4/2e-4 and seeds 0/1), while emb128
        # (8), 256 (16), 384 (24), 512 (32) are all stable.  No intermediate emb_dim
        # sits in that gap, so the micro point instead keeps the stable emb128 and
        # grows its feed-forward width to reach a distinct ~2.8M budget.
        "micro": ["model.emb_dim=128", "model.enc_filter_size=1536"],
        "mini":  ["model.emb_dim=256", "model.enc_filter_size=1024"],
        "small": ["model.emb_dim=384", "model.enc_filter_size=1536"],
        "base":  ["model.emb_dim=512", "model.enc_filter_size=2048"],
    },
    # Discrete FlowER shares flower's architecture, so it takes the same width
    # ladder; its pairwise embedding and endpoint heads scale with emb_dim.
    "flower_discrete": {
        "nano":  ["model.emb_dim=128", "model.enc_filter_size=512"],
        "micro": ["model.emb_dim=128", "model.enc_filter_size=1536"],
        "mini":  ["model.emb_dim=256", "model.enc_filter_size=1024"],
        "small": ["model.emb_dim=384", "model.enc_filter_size=1536"],
        "base":  ["model.emb_dim=512", "model.enc_filter_size=2048"],
    },
    # Arrow Flow Matching shares that stack too, so the three flow models sit on
    # one width ladder and their curves are read against each other directly.
    "afm": {
        "nano":  ["model.emb_dim=128", "model.enc_filter_size=512"],
        "micro": ["model.emb_dim=128", "model.enc_filter_size=1536"],
        "mini":  ["model.emb_dim=256", "model.enc_filter_size=1024"],
        "small": ["model.emb_dim=384", "model.enc_filter_size=1536"],
        "base":  ["model.emb_dim=512", "model.enc_filter_size=2048"],
    },
    # molecular_transformer & graph2smiles generate long SMILES (up to 1536
    # tokens); their base batch_size=1024 is borderline even on a 140 GB H200 (the
    # B*L*vocab logits dominate) and OOMs on the 40 GB A100s the small sizes use,
    # so the batch is cut to 256 across all their sizes (ample headroom on both).
    "molecular_transformer": {
        "nano":  ["model.dim=64", "model.d_ff=512", "model.batch_size=256"],
        "micro": ["model.dim=96", "model.d_ff=768", "model.batch_size=256"],
        "mini":  ["model.dim=160", "model.d_ff=1280", "model.batch_size=256"],
        "small": ["model.dim=224", "model.d_ff=1792", "model.batch_size=256"],
        "base":  ["model.dim=256", "model.d_ff=2304", "model.batch_size=256"],
    },
    "graph2smiles": {
        "nano":  ["model.dim=128", "model.d_ff=768", "model.batch_size=256"],
        "micro": ["model.dim=192", "model.d_ff=1152", "model.batch_size=256"],
        "mini":  ["model.dim=256", "model.d_ff=1536", "model.batch_size=256"],
        "small": ["model.dim=320", "model.d_ff=2048", "model.batch_size=256"],
        "base":  ["model.dim=384", "model.d_ff=2304", "model.batch_size=256"],
    },
    "mecht5": {
        "nano":  ["model.d_model=128", "model.d_ff=256"],
        "micro": ["model.d_model=192", "model.d_ff=384"],
        "mini":  ["model.d_model=256", "model.d_ff=512"],
        "small": ["model.d_model=384", "model.d_ff=576"],
        "base":  ["model.d_model=512", "model.d_ff=768"],
    },
    "mechllama": {
        "nano":  ["model.hidden_size=128", "model.intermediate_size=320"],
        "micro": ["model.hidden_size=192", "model.intermediate_size=448"],
        "mini":  ["model.hidden_size=256", "model.intermediate_size=576"],
        "small": ["model.hidden_size=384", "model.intermediate_size=832"],
        "base":  ["model.hidden_size=512", "model.intermediate_size=1088"],
    },
}

#: Partition routing.  The ``*fast`` partitions cap at 4 h wall-clock -- far too
#: short for a 25-epoch run -- so small sizes go to the abundant 21-day A100
#: partition and the H200-tuned large sizes to the 3-day H200 partition.  Reactron
#: (BE-delta) is compile-tuned for H200 and crawls on A100 (~7 h/epoch vs ~15 min),
#: so ALL its sizes are forced onto H200.
SMALL_PART = "amdgpuextralong"
LARGE_PART = "h200extralong"
SMALL_SIZES = {"nano", "micro", "mini"}
#: Models routed to H200 at EVERY size: reactron (compile-tuned, crawls on A100),
#: the transformer/LM models (long sequences / attention) whose micro+ sizes OOM
#: the 40 GB A100 even at reduced batch, and afm, whose roll-out holds a
#: beam of running states and their O(N^2) attention at once.  The lighter
#: electro/flower/reactron_faithful keep their small sizes on the A100 partition.
H200_ONLY = {"reactron", "molecular_transformer", "graph2smiles", "mecht5",
             "mechllama", "afm"}
#: amdgpuextralong caps at 21 days -- a single job comfortably covers 100 epochs.
SMALL_WALLTIME = "6-00:00:00"
#: h200extralong caps at 21 days, so one link covers 100 epochs on every model and
#: no chaining is needed.  (The 3-day h200long previously used here forced a
#: two-link chain, each link auto-resuming from the previous one's checkpoint via
#: train.py's ckpt_path=last.ckpt logic; that machinery is kept at one link
#: because a job killed for any other reason still resumes the same way.)
LARGE_WALLTIME = "20-00:00:00"
CHAIN_LINKS = 1
#: A standalone eval is one beam-search pass over the test split, so it needs
#: neither a long partition nor a training-sized reservation.  Measured H200 test
#: phases of the base runs span 15 min (reactron) to 3 h (reactron_faithful).  The
#: h200 queue does not move, so these go to the abundant 1-day A100 partition; the
#: walltime carries ~4x headroom over the slowest measured pass because the A100 is
#: the slower card here (markedly so for the torch.compile'd reactron).
EVAL_PART = "amdgpu"
EVAL_WALLTIME = "23:00:00"

#: The (decoder, ranking) protocols an eval sweep covers.  Sampling is scored
#: under both ranking rules from the same generator, which is what separates "how
#: candidates are made" from "how they are ordered".  Beam is never scored by
#: frequency: it searches *for* the highest-scoring candidates, so ranking the
#: result by how often they arrived would measure nothing the search did not
#: already do.  It is scored by ``marginal`` as well as by ``score``, which
#: re-orders the very same beam by the summed length-penalised probability of
#: every trajectory that reached each product instead of by the best single one.
PROTOCOLS = (
    ("beam", "score"),
    ("sample", "score"),
    ("sample", "frequency"),
    ("beam", "marginal"),
)
SAMPLING_ONLY = {"flower", "flower_discrete"}
#: Models with no per-candidate score, which can only ever rank by frequency.
FREQUENCY_ONLY = {"flower"}

CPUS = 16
#: Host RAM per job.  The demand is set by the DataLoader -- 16 forked workers
#: prefetching dense (B, N, N) matrices over the shared 7.2 GB featurisation blob
#: -- not by the model, whose weights and optimizer live on the GPU: measured peak
#: RSS is 124.1 GB at afm nano and 124.9 GB at mini, four times the width.
#: Every run therefore sat right on the 125 GB previously requested, crossing it or
#: not depending on whether the bucket sampler happened to serve a run of batches
#: of very large molecules; mini was OOM-killed at epoch 57 and nano was not.
#:
#: How far over 125 GB mini actually went cannot be read off, because the kernel
#: capped it there.  The bucket sampler holds batches to a token budget, so B*N is
#: roughly fixed and a batch's O(B*N^2) matrix bytes grow only linearly in N: about
#: 14 MB at the widest molecules against 5 MB at the median, and 32 batches are in
#: flight across the workers.  The overshoot is therefore on the order of a gigabyte,
#: not tens, so 133 GB -- 9 GB above the highest peak observed to complete -- is
#: raised only as far as clearing the kill needs.
MEM = "133000"
MAX_EPOCHS = 100

#: The one-line reservation a GPU job adds to :data:`HEADER`; a CPU-only job
#: (cache prep, plotting) passes an empty string in its place.
GPU = "#SBATCH --gres=gpu:1"

#: Job preamble shared by every script this repository submits.  ``job`` names both
#: the queue entry and its log file, ``logs`` is the directory that log lands in --
#: so a study can keep its own logs apart from the sweep's -- and ``extra`` carries
#: whichever optional directives the job has, built by :func:`directives`.
HEADER = """#!/bin/bash
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={walltime}
#SBATCH --job-name={job}
#SBATCH --output={logs}/{job}_%j.out
{extra}set -e
cd {root}
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic
export PYTHONPATH=.
export PYTORCH_ALLOC_CONF=expandable_segments:True
"""


def directives(*lines: str) -> str:
    """Join a job's optional ``#SBATCH`` lines into the ``extra`` slot of :data:`HEADER`.

    Empty entries are dropped rather than written out as blank lines.  SLURM reads
    directives only up to the first line that is not a comment, so a blank line
    standing in for an absent directive would silence every directive after it.

    Parameters
    ----------
    *lines : str
        Directive lines, each either a full ``#SBATCH ...`` line or empty.

    Returns
    -------
    str
        The lines that are present, each newline-terminated.
    """
    return "".join(f"{line}\n" for line in lines if line)


def partition_for(model: str, size: str) -> tuple[str, str]:
    """The training partition and walltime a run of this model and size belongs on.

    Parameters
    ----------
    model, size : str
        Sweep coordinates, as keyed by :data:`SIZES`.

    Returns
    -------
    tuple of str
        Partition name and its walltime.
    """
    small = size in SMALL_SIZES and model not in H200_ONLY
    return (SMALL_PART, SMALL_WALLTIME) if small else (LARGE_PART, LARGE_WALLTIME)


def sbatch(job_script: str) -> str:
    """Submit ``job_script`` via stdin and return the job id."""
    result = subprocess.run(["sbatch", "--parsable"], input=job_script, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"sbatch failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


#: CLI flag re-running only the evaluation of already-trained runs (e.g. after a
#: metric is added to utils.compute_metrics), reusing the same size overrides so
#: the instantiated architecture matches the checkpoint.
EVAL_ONLY_FLAG = "--eval-only"


def _jobs(args: list[str]) -> list[tuple[str, str]]:
    """Expand CLI args into ``(model, size)`` jobs.

    An arg is either a model name (all its sizes) or ``model:size`` (one size),
    the latter for resubmitting an individual failed run.  No args = every job.
    """
    if not args:
        return [(m, s) for m in SIZES for s in SIZES[m]]
    jobs = []
    for arg in args:
        if ":" in arg:
            model, size = arg.split(":", 1)
            jobs.append((model, size))
        else:
            jobs.extend((arg, s) for s in SIZES[arg])
    return jobs


def _decode_jobs(jobs: list[tuple[str, str]], eval_only: bool) -> list[tuple[str, str, str, str]]:
    """Expand ``(model, size)`` jobs with the decoder each one has to be scored under.

    A standalone eval gets one job per decoder rather than both in sequence: an
    eval is a full test-split sweep plus a rollout, so the slowest model would run
    past the partition's wall-clock cap if it had to do both.  A training job runs
    the training and then evaluates once under the model's configured decoder.

    Parameters
    ----------
    jobs : list of (model, size)
        Expanded jobs from :func:`_jobs`.
    eval_only : bool
        Whether this is a standalone evaluation sweep.

    Returns
    -------
    list of (model, size, decode)
        One entry per SLURM job to submit.
    """
    if not eval_only:
        return [
            (model, size, "sample" if model in SAMPLING_ONLY else "beam",
             "frequency" if model in FREQUENCY_ONLY else "score")
            for model, size in jobs
        ]
    return [
        (model, size, decode, ranking)
        for model, size in jobs
        for decode, ranking in PROTOCOLS
        if not (decode == "beam" and model in SAMPLING_ONLY)
        and not (ranking != "frequency" and model in FREQUENCY_ONLY)
    ]


def main() -> None:
    root = Path(__file__).parent.parent
    args = sys.argv[1:]
    eval_only = EVAL_ONLY_FLAG in args
    for model, size, decode, ranking in _decode_jobs(
        _jobs([a for a in args if a != EVAL_ONLY_FLAG]), eval_only
    ):
        overrides = SIZES[model][size]
        name = f"{model}_{size}"
        partition, walltime = partition_for(model, size)
        # An eval pass is a single test-split sweep, so it needs neither the training
        # chain nor its multi-day reservation on a long partition.
        n_links = 1 if eval_only else CHAIN_LINKS if partition == LARGE_PART else 1
        partition = EVAL_PART if eval_only else partition
        walltime = EVAL_WALLTIME if eval_only else walltime
        ov = " ".join(overrides)
        train = "" if eval_only else (
            f"echo '=== Training {name} ==='\n"
            f"python train.py model={model} model_name={name} +model.max_epochs={MAX_EPOCHS} {ov}\n"
        )
        body = (
            f"{train}"
            f"echo '=== Evaluating {name} ({decode}/{ranking}) ==='\n"
            f"python eval.py model={model} model_name={name} model.decode={decode} "
            f"model.ranking={ranking} {ov}\n"
            f"echo '=== Done {name} ({decode}/{ranking}) ==='\n"
        )
        prev_id = ""
        for link in range(n_links):
            dependency = f"#SBATCH --dependency=afterany:{prev_id}" if prev_id else ""
            script = HEADER.format(
                partition=partition, cpus=CPUS, mem=MEM, walltime=walltime,
                job=f"{name}_{decode}_{ranking}", logs="outputs/logs",
                extra=directives(GPU, dependency), root=root,
            ) + body
            job_id = sbatch(script)
            after = f" after {prev_id}" if prev_id else ""
            print(f"Submitted {name} ({decode}/{ranking}) link {link + 1}/{n_links} "
                  f"as job {job_id} on {partition}{after}")
            prev_id = job_id


if __name__ == "__main__":
    main()
