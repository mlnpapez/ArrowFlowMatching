#!/usr/bin/env python3
"""Everything that ties this repository to one particular SLURM cluster.

Every job the repository submits is written here, so running on another cluster
means editing the settings at the top of this file and nothing else.  No install
location appears anywhere: a job inherits the ``PATH`` of the shell it was
submitted from, finds ``conda`` (and ``pdflatex``, for the plotting jobs) there,
and activates :data:`ENV` itself.

Run as a script, it submits any shell script as a short CPU job inside that
environment::

    python scripts/slurm.py scripts/replot.sh
"""
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings of this cluster
# ---------------------------------------------------------------------------

#: Conda environment every job runs in, as created from ``environment.yml``.
ENV = "basic"

#: Where each kind of job goes, as ``(partition, walltime)``.  A training run of
#: 100 epochs needs days, so both training queues sit on partitions with a 21-day
#: limit; an evaluation is a single pass over the test split and fits in a day.
#: The heavier models only fit on the 141 GB H200, the lighter ones train on the
#: 40 GB A100, which is also where every evaluation goes.
TRAIN_A100 = ("amdgpuextralong", "6-00:00:00")
TRAIN_H200 = ("h200extralong", "20-00:00:00")
EVAL = ("amdgpu", "23:00:00")
#: The full RDKit featurisation of the training split takes hours of CPU time.
PREP = ("amdlong", "2-00:00:00")
#: Plotting is a few LaTeX compiles.
PLOT = ("amdfast", "1:00:00")

# ---------------------------------------------------------------------------
# Job construction
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
#: Cores per GPU job, which is also the DataLoader's worker count.
CPUS = 16
#: Cores for a CPU job that does not load data.
FEW_CPUS = 4
#: The reservation a GPU job adds to :data:`HEADER`.
GPU = "#SBATCH --gres=gpu:1"
#: Where job logs land unless a study keeps its own.
LOGS = "outputs/logs"

#: Job preamble.  ``job`` names both the queue entry and its log file, and
#: ``extra`` carries whichever optional directives the job has, built by
#: :func:`directives`.  ``--export=ALL`` is what hands the submitting shell's
#: ``PATH`` to the job, whatever the cluster's default is.
HEADER = """#!/bin/bash
#SBATCH --partition={partition}
#SBATCH --time={walltime}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --job-name={job}
#SBATCH --output={logs}/{job}_%j.out
#SBATCH --export=ALL
{extra}set -e
cd {root}
eval "$(conda shell.bash hook)"
conda activate {env}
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


def sbatch(job_script: str) -> str:
    """Submit ``job_script`` via stdin and return the job id."""
    result = subprocess.run(["sbatch", "--parsable"], input=job_script, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"sbatch failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def submit(
    job: str, queue: tuple[str, str], mem: str, body: str, gres: str = "",
    after: str = "", kind: str = "afterok", cpus: int = CPUS, logs: str = LOGS,
) -> str:
    """Wrap ``body`` in :data:`HEADER` and submit it.

    Parameters
    ----------
    job : str
        Queue entry name, which also names the log file.
    queue : tuple of str
        ``(partition, walltime)``, one of the settings above.
    mem : str
        Host memory in MB.
    body : str
        Shell commands run inside the environment, from the repository root.
    gres : str
        :data:`GPU` for a GPU job, empty for a CPU one.
    after : str
        Job id this one waits on, several colon-separated, or empty for none.
    kind : str
        Dependency type: ``afterok`` where the job is meaningless without its
        input, ``afterany`` where it should run on whatever did finish.
    cpus : int
        Cores reserved.
    logs : str
        Log directory relative to the repository root, created if missing.

    Returns
    -------
    str
        The submitted job's id.
    """
    (ROOT / logs).mkdir(parents=True, exist_ok=True)
    partition, walltime = queue
    dependency = f"#SBATCH --dependency={kind}:{after}" if after else ""
    script = HEADER.format(
        partition=partition, walltime=walltime, cpus=cpus, mem=mem, job=job,
        logs=logs, extra=directives(gres, dependency), root=ROOT, env=ENV,
    ) + body
    return sbatch(script)


def main() -> None:
    script = Path(sys.argv[1])
    job = submit(script.stem, PLOT, "16000", f"bash {script}\n", cpus=FEW_CPUS)
    print(f"Submitted {script} as job {job} on {PLOT[0]}, log in {LOGS}/")


if __name__ == "__main__":
    main()
