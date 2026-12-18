"""Everything the experiment scripts share.

The folder holds one ``experiment_*.py`` file per experiment and this module.
It collects, in order,

* the settings of the SLURM cluster and the job submission (:func:`submit`);
* the width ladder of every model (:data:`SIZES`) and the visual identity of the
  models in every figure (:data:`MODEL_STYLE`);
* the LaTeX helpers that compile a figure or a table with its caption;
* the harness every experiment runs under (:func:`experiment`), with its three
  regimes: submit, run and report only;
* model loading and the traced roll-outs of Arrow Flow Matching;
* the chemistry the interpretability experiments share: reference moves, the
  chemist arrow form, and the PMechDB arrow codes;
* a TikZ renderer of molecules and arrow-pushing trajectories, in the style of
  the appendix of ``paper/main.tex``.

Running on another cluster means editing the settings at the top and nothing
else.  No install location appears anywhere: a job inherits the ``PATH`` of the
shell it was submitted from, finds ``conda`` and ``pdflatex`` there, and
activates :data:`ENV` itself.
"""
from __future__ import annotations

import ast
import math
import os
import pickle
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra import compose, initialize
from pylatex import Document, NoEscape
from rdkit import Chem, RDLogger
from scipy.stats import rankdata
from rdkit.Chem import rdDepictor
from torch.utils.data import DataLoader

import models  # noqa: F401  registers all model classes
from utils import _flags, composition
from chem import (
    ELEM_LIST, atom_types_and_be, canonical_match_smiles, extract_changes, mol_from_mapped_smiles,
    electro_path_to_changes, product_mapped_smiles_from_be, round_be_matrix,
)
from data import FeaturizedDataset, _cache_path, load_steps, read_steps
from models.afm import (
    BOND_TO_LONE, COLLIGATION, DECODERS, HOMOLYSIS, LONE_TO_BOND, NUM_MOVES, CollateAFM,
    _beam_step, _real, apply_move, decompose, in_sector, local_table, odd_moves, pair_moves, scatter_moves,
)
from models.flower import _SAMPLE_BUDGET
from models.recon import reconstruct
from models.utils import CollateElectro, CollateReactronFaithful

RDLogger.DisableLog("rdApp.*")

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
#: Models trained data-parallel on the GPUs of one node, and how many.  Their
#: config sets the epochs, batch and rate, so that a run fits the fast queue.
MULTI_GPU = {"afm": 4}
TRAIN_MULTI = ("amdgpufast", "4:00:00")
#: Jobs of a multi-GPU training chain, each resuming from ``last.ckpt``.
MULTI_LINKS = 2
#: The full RDKit featurisation of the training split takes hours of CPU time.
PREP = ("amdlong", "2-00:00:00")
#: Plotting is a few LaTeX compiles.
PLOT = ("amdfast", "1:00:00")
#: An analysis experiment: minutes of GPU or hours of CPU on a test subset.
ANALYSIS_GPU = ("amdgpufast", "4:00:00")
ANALYSIS_CPU = ("amdfast", "4:00:00")
#: Jobs whose wall-clock times are compared with each other, all on one GPU type, the H200.
TIMED = ("h200fast", "4:00:00")
#: The pathway searches, whose times are compared with each other, all on the V100.
SEARCH = ("gpu", "12:00:00")

ROOT = Path(__file__).resolve().parent.parent
#: Where the paper's generated tables and figures go, each a bare body the paper inputs.
PAPER_FIGS = ROOT.parent / "paper" / "figs"
#: Cores per GPU job, which is also the DataLoader's worker count.
CPUS = 16
#: Cores for a CPU job that does not load data.
FEW_CPUS = 4
#: The reservation a GPU job adds to :data:`HEADER`.
GPU = "#SBATCH --gres=gpu:1"
#: Where job logs land unless a study keeps its own.
LOGS = "outputs/logs"
#: Host memory of an analysis job, in MB.
ANALYSIS_MEM = "128000"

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


def queued() -> set[str]:
    """Names of this user's jobs that are pending or running."""
    result = subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True)
    return set(result.stdout.split())


def submit_multi_gpu(job: str, command: str, devices: int, after: str = "", logs: str = LOGS,
                     links: int = MULTI_LINKS, queue: tuple[str, str] = TRAIN_MULTI) -> str:
    """Submit a data-parallel training chain and return the id of its last link.

    One process per GPU is launched by ``srun``, without CPU binding, which a job
    submitted from inside another job step would otherwise inherit and fail to
    satisfy.  Every link resumes from ``last.ckpt``.

    Parameters
    ----------
    job : str
        Queue entry name of every link.
    command : str
        The ``train.py`` command line.
    devices : int
        GPUs of the node.
    after : str
        Job id the first link waits on, or empty for none.
    logs : str
        Log directory relative to the repository root.
    links : int
        Jobs of the chain; one suffices for a run that fits a single walltime.
    queue : tuple of str
        ``(partition, walltime)`` of every link.

    Returns
    -------
    str
        The job id of the last link.
    """
    gres = f"#SBATCH --gres=gpu:{devices}\n#SBATCH --ntasks-per-node={devices}"
    for link in range(links):
        after = submit(job, queue, str(devices * int(MEM)), f"srun --cpu-bind=none {command}\n", gres=gres,
                       after=after, kind="afterany", logs=logs)
        print(f"Submitted {job} on {devices} GPUs, link {link + 1}/{links}, as job {after}")
    return after


# ---------------------------------------------------------------------------
# The width ladder
# ---------------------------------------------------------------------------

#: Per-model, per-size Hydra overrides (width knobs), pinned from the parameter
#: scan of ``python -m scripts.experiment_2 --param-scan`` to span ~1-6M (nano) .. ~20M
#: (base).  Every model's ``base`` is scaled to ~20M for an equal-budget
#: comparison; the weight-shared electro/reactron_faithful (tiny at their faithful
#: default width) are widened to match.  The x-axis uses the measured
#: ``num_params`` per run, so the exact counts need not align across models --
#: only span a comparable range.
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

#: Host RAM per training or evaluation job.  The demand is set by the DataLoader
#: -- 16 forked workers prefetching dense (B, N, N) matrices over the shared
#: 7.2 GB featurisation blob -- not by the model, whose weights and optimizer live
#: on the GPU: measured peak RSS is 124.1 GB at afm nano and 124.9 GB at mini,
#: four times the width.  Every run therefore sat right on the 125 GB previously
#: requested; mini was OOM-killed at epoch 57 and nano was not.  The bucket
#: sampler holds batches to a token budget, so the overshoot is on the order of a
#: gigabyte, and 133 GB clears it.
MEM = "133000"
MAX_EPOCHS = 100
#: CLI flag re-running only the evaluation of already-trained runs, reusing the
#: same size overrides so the instantiated architecture matches the checkpoint.
EVAL_ONLY_FLAG = "--eval-only"
#: CLI flag that redraws an experiment's figures and tables from what is on disk.
REPORT_ONLY_FLAG = "--report-only"

# ---------------------------------------------------------------------------
# Visual identity of the models
# ---------------------------------------------------------------------------

#: Canonical models (sorted), the order legends and bar groups are laid out in.
MODELS = sorted(SIZES)
#: Size suffixes, smallest to largest.
SIZE_NAMES = list(SIZES[MODELS[0]])
#: Width every analysis experiment reads its checkpoints at.
ANALYSIS_SIZE = "nano"

#: Categorical palette: ColorBrewer Dark2 (8 hues, published order) plus two.
#:
#: The ninth is a light blue, which is the hue Dark2 leaves open -- its `#7570b3`
#: is a purple-blue, not a true one.  It was picked by search rather than by eye:
#: every *dark* blue tried (`#1f78b4`, `#386cb0`, ...) collides with that
#: purple-blue at dE 6-9, whereas `#74b7ef` is the deepest blue that still clears
#: the dE 15 floor against all eight (19.3 normal vision, 15.8 under colour-vision
#: deficiency), and its lightness sits inside Dark2's own L 0.578-0.775 envelope.
#:
#: The tenth is a crimson, taking the one hue family the other nine leave unused.
#: Its nearest neighbour is Dark2's orange at dE 38.9, comfortably above the
#: 31.6 all-pairs floor of the nine it joins -- and, more to the point, it is far
#: from the purple-blue of `flower_discrete`, which is the model a reader most
#: often has to tell `afm` apart from.
#:
#: Dark2's weak point is internal and no addition can fix it: its gold `#e6ab02`
#: and brown `#a6761d` are only dE 9.9 apart (1.7 under CVD), which sets the
#: palette's floor at nine slots.  Those two are therefore assigned to mecht5 and
#: reactron -- models far apart in every metric and never read against each other
#: -- while the three flow models, the group most often compared, get orange,
#: purple-blue and crimson.  Marker shapes and bar patterns carry identity
#: wherever colour cannot.
MODEL_STYLE: dict[str, tuple[tuple[int, int, int], str, str]] = {
    # model                  colour (RGB)      marker          bar pattern
    "electro":              ((27, 158, 119),  "*",             ""),
    "flower":               ((217, 95, 2),    "square*",       "north east lines"),
    "flower_discrete":      ((117, 112, 179), "halfcircle*",   "crosshatch"),
    "afm":                  ((178, 24, 43),   "halfdiamond*",  "bricks"),
    "graph2smiles":         ((231, 41, 138),  "triangle*",     "dots"),
    "mechllama":            ((102, 166, 30),  "diamond*",      "horizontal lines"),
    "mecht5":               ((230, 171, 2),   "pentagon*",     "vertical lines"),
    "molecular_transformer": ((116, 183, 239), "oplus*",       "grid"),
    "reactron":             ((166, 118, 29),  "otimes*",       "north west lines"),
    "reactron_faithful":    ((102, 102, 102), "star",          "crosshatch dots"),
}

#: The three channels, in the canonical model order, for the figures that index
#: them positionally (a pgfplots colour is declared once per index).
MODEL_COLORS = [MODEL_STYLE[m][0] for m in MODELS]
MODEL_MARKS = [MODEL_STYLE[m][1] for m in MODELS]
MODEL_PATTERNS = [MODEL_STYLE[m][2] for m in MODELS]

#: How each model is named in prose and in the paper's tables, as against the
#: run-directory key used everywhere else.
DISPLAY_NAMES = {
    "molecular_transformer": "Molecular Transformer",
    "graph2smiles": "Graph2SMILES",
    "mecht5": "MechT5",
    "mechllama": "MechLLaMa",
    "electro": "ELECTRO",
    "reactron": "Reactron",
    "reactron_faithful": "Reactron (faithful)",
    "flower": "Continuous FlowER",
    "flower_discrete": "Discrete FlowER",
    "afm": "Arrow Flow Matching",
}

#: Suffix of a key of Arrow Flow Matching, and of its run directory, for a run trained along a fresh random
#: admissible order of the moves of every step in every batch (:class:`models.afm.CollateAFM`).
ORDER = "_order"
#: The flag that points an analysis experiment at the random-order run of Arrow Flow Matching.
ORDER_FLAG = "--order"
#: Suffix of a key of Arrow Flow Matching, and of its run directory, for a run whose chain takes the unit changes
#: of one matrix entry (:data:`models.afm.INCREMENTS`), the ablation of ``experiment_16``.  A move is three
#: such events, so the roll-out budget is three times the 40 moves of ``configs/model/afm.yaml``.
INCREMENT = "_increments"
INCREMENT_OVERRIDES = ("model.alphabet=increments", "model.max_moves=120")
#: Suffix of the output folder of an analysis experiment, :data:`ORDER` under :data:`ORDER_FLAG`.
VARIANT = ORDER * (ORDER_FLAG in sys.argv)
#: The key of Arrow Flow Matching an analysis experiment reads.
AFM = "afm" + VARIANT
#: Suffix of a key whose model keeps only the candidates that pass the checks of the paper's metrics, drawing up
#: to :data:`FILTER_DRAWS` chains per step until ten pass, the filter-and-resample baseline of the FlowER models.
FILTER = "_filtered"
FILTERED_MODELS = ("flower", "flower_discrete")
FILTER_DRAWS = 30

#: The models whose own process can be read as curly arrows, and how each is read:
#: Arrow Flow Matching's move sequence, ELECTRO's electron path, and the chain of
#: states of each FlowER model.  Their fine-tuned runs (``experiment_4``)
#: are read the same way (:data:`NATIVE_RUNS`).
NATIVE_SOURCES = {
    "electro": "ELECTRO",
    "flower": "Continuous FlowER",
    "flower_discrete": "Discrete FlowER",
    AFM: "Arrow Flow Matching",
}

#: The models of the paper's headline table, in its row order: five baselines
#: first, then ELECTRO and the three flow models, the models whose process can be
#: read as curly arrows, which is the grouping the table rules off.
#: ``reactron_faithful`` is in the sweep but not in the table -- it is the
#: published Reactron at its published width, kept as a reference point for the
#: retuned ``reactron`` rather than as a competitor at the equal budget.
TABLE_MODELS = (
    "molecular_transformer", "graph2smiles", "mecht5", "mechllama", "reactron",
    "electro", "flower", "flower_discrete", "afm",
)
#: Index the table draws its horizontal rule before, separating the baselines from
#: the models whose process can be read as curly arrows.
TABLE_RULE = TABLE_MODELS.index("electro")
#: The models whose candidates keep the reactant's atom map, so that their
#: products can be compared with the reactant atom by atom.  The Molecular
#: Transformer and Graph2SMILES emit map-free SMILES and are left out.
MAPPED_MODELS = tuple(m for m in TABLE_MODELS if m not in ("molecular_transformer", "graph2smiles"))

#: Why a model is missing from a protocol column or a regime figure, shown in the
#: legend so an empty slot reads as a property of the model rather than as a run
#: that failed.
GAPS = {
    "flower": "no beam, no score",
    "flower_discrete": "no beam",
}


def color(model: str) -> str:
    """The pgfplots colour name a model is drawn in."""
    return f"modelcolor{MODELS.index(model)}"


def mark(model: str) -> str:
    """The pgfplots marker a model is drawn with."""
    return MODEL_STYLE[model][1]


def pattern(model: str) -> str:
    """Pattern overlay for a model's bars, or nothing for the solid slot."""
    name = MODEL_STYLE[model][2]
    return rf", postaction={{pattern={name}, pattern color=white}}" if name else ""


def full_legend(label: Callable[[str], str]) -> str:
    r"""LaTeX declaring one legend entry per model, in the canonical colour order.

    Building a legend from the series a panel happens to plot makes it silently
    incomplete *and* silently wrong.  Incomplete, because a model that cannot fill
    this protocol drops out of the key even though it appears in other panels.
    Wrong, because pgfplots binds ``\addlegendentry`` to the axis' plots in order:
    entries emitted after the data attach to the *data* plots first and only then
    to the images meant for them, so on a panel holding eight of ten models every
    label from the second on names the wrong colour.

    Both are fixed the same way -- declare every model from :data:`MODELS` with a
    bare legend image, and emit the whole block *before* any data plot, so the
    only legend-eligible plots at that point are the ten images and the labels
    land on them one for one.

    Parameters
    ----------
    label : callable
        Model name -> the text to show; the two figures name their series
        differently (one carries the size suffix, the other does not).

    Returns
    -------
    str
        The ``\addlegendimage``/``\addlegendentry`` block, images first.
    """
    return "".join(
        f"\\addlegendimage{{color=modelcolor{i}, mark={MODEL_MARKS[i]}, "
        f"mark size=1.6pt, thick}}"
        f"\\addlegendentry{{{label(model)}}}"
        for i, model in enumerate(MODELS)
    )


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

#: The paper's colours (``paper/main.tex``), used by every figure and table.
PAPER_COLORS = {
    "ink": "2B2B2B", "elec": "7570B3", "pairc": "E7298A", "okc": "1B9E77",
    "nogo": "D95F02", "muted": "666666", "wash": "F1F0F6", "eqc": "A6761D",
}

#: The molecule styles of the paper's appendix, verbatim, so that a generated
#: trajectory is drawn exactly as the hand-drawn ones are.
PAPER_TIKZ = r"""
\tikzset{
  atom/.style={circle,draw=ink!70,thick,fill=ink!5,minimum size=6.4mm,inner sep=0pt,font=\scriptsize},
  Catom/.style={atom,fill=ink!8},
  Oatom/.style={atom,fill=nogo!13},
  Natom/.style={atom,fill=pairc!15},
  Xatom/.style={atom,fill=okc!16},
  Hatom/.style={atom,minimum size=5.2mm,fill=white,font=\tiny},
  el/.style={circle,fill=elec,inner sep=1.4pt},
  bnd/.style={line width=0.9pt,ink!75},
  pairarrow/.style={-{Stealth[length=4.4pt]},line width=1.1pt,nogo},
  hook/.style={-{Stealth[length=4.2pt,left]},line width=0.9pt,pairc},
  mv/.style={-{Stealth[length=4.5pt]},ink!65,line width=0.9pt},
  pcap/.style={font=\scriptsize\bfseries,text=ink,inner sep=1pt},
}
\newcommand{\lp}[3]{\foreach \ang in {#2} {\node[el] at ($(#1)+({\ang+9}:#3)$) {};
  \node[el] at ($(#1)+({\ang-9}:#3)$) {};}}
"""

#: Colours of the first, second and third best entry of a table column, matching
#: the paper's ``okc`` / ``elec`` / ``nogo``.
PLACE_COLORS = ("okc", "elec", "nogo")
#: The caption sentence of a table whose columns colour their first three places.
PLACES_NOTE = r" The first three places of each column are coloured as in the paper's table."


def document(tikz: bool = True) -> Document:
    """A standalone document with the packages, colours and styles every output uses.

    Parameters
    ----------
    tikz : bool
        Whether to load pgfplots, the TikZ libraries and the molecule styles.

    Returns
    -------
    Document
        The document, empty.
    """
    doc = Document(documentclass="standalone", document_options=["preview", "border=4mm"],
                   geometry_options={"margin": "0.5cm"})
    for package in ("amsmath", "amssymb", "booktabs", "calc", "graphicx", "xcolor", "multirow"):
        doc.packages.append(NoEscape(rf"\usepackage{{{package}}}"))
    for name, rgb in PAPER_COLORS.items():
        doc.packages.append(NoEscape(rf"\definecolor{{{name}}}{{HTML}}{{{rgb}}}"))
    for i, (r, g, b) in enumerate(MODEL_COLORS):
        doc.packages.append(NoEscape(rf"\definecolor{{modelcolor{i}}}{{RGB}}{{{r},{g},{b}}}"))
    doc.packages.append(NoEscape(r"\newlength{\blockwidth}"))
    if tikz:
        doc.packages.append(NoEscape(r"\usepackage{pgfplots}"))
        doc.packages.append(NoEscape(r"\pgfplotsset{compat=1.18}"))
        doc.packages.append(NoEscape(r"\usepgfplotslibrary{groupplots,colormaps,fillbetween}"))
        doc.packages.append(NoEscape(
            r"\usetikzlibrary{patterns,arrows.meta,calc,backgrounds,positioning,shapes.misc}"
        ))
        doc.packages.append(NoEscape(PAPER_TIKZ))
    return doc


def compile_pdf(doc: Document, path: Path) -> None:
    """Write ``path.tex`` and compile it to ``path.pdf``, keeping the source.

    Parameters
    ----------
    doc : Document
        The filled document.
    path : Path
        Output path without extension.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(path), clean_tex=False, compiler="pdflatex")
    print(f"Saved {path}.pdf")


def captioned(body: str, caption: str, width: str) -> str:
    """Set a figure or table body above its caption, the block as wide as the body needs.

    The body is set once in a box and measured, and the block takes the larger of
    its width and ``width``, so that nothing runs past the edge of the page.  The
    caption carries the whole description; there is no separate title.

    Parameters
    ----------
    body : str
        A ``tikzpicture`` or a ``tabular``.
    caption : str
        What the reader should see in the body, set below it.
    width : str
        LaTeX length, the narrowest the block may be.

    Returns
    -------
    str
        LaTeX of the block.
    """
    return (
        rf"\sbox0{{{body}}}\setlength{{\blockwidth}}{{\maxof{{\wd0}}{{{width}}}}}"
        r"\begin{minipage}{\blockwidth}\centering\usebox0\par\medskip"
        rf"\begin{{minipage}}{{\blockwidth}}\footnotesize {caption}\end{{minipage}}"
        r"\end{minipage}"
    )


def save_figure(path: Path, body: str, caption: str, width: str = "12cm") -> None:
    """Compile one captioned figure or table to ``path.pdf``.

    The body is set at its natural size, never scaled, so that every molecule
    drawing shares one scale for atoms, bonds, arrows and fonts.

    Parameters
    ----------
    path : Path
        Output path without extension.
    body, caption, width
        As for :func:`captioned`.
    """
    doc = document()
    doc.append(NoEscape(captioned(body, caption, width)))
    compile_pdf(doc, path)


def save_body(path: Path, body: str) -> None:
    """Write a figure body alone to ``path.tex``, for the paper to input under its own caption."""
    path.with_name(path.name + ".tex").write_text(body + "%\n")
    print(f"Saved {path}.tex")


#: Axis options that print each segment of a horizontal stacked bar inside its right end.
STACKED_LABELS = (r"nodes near coords, point meta=explicit symbolic, "
                  r"every node near coord/.append style={font=\tiny, text=white, anchor=east, xshift=-1pt}")


def stacked(value: float, label: str, smallest: float = 3.0) -> str:
    """One coordinate of a horizontal stacked bar, labelled with its value when wide enough."""
    return f"({value:.3f},{label}) [{value:.1f}]" if value >= smallest else f"({value:.3f},{label}) []"


def places(values: list[float], higher: bool = True, precision: int = 3) -> list[int]:
    """Rank each entry of a column among the distinct printed values, ties sharing a place."""
    ranked = sorted({round(v, precision) for v in values}, reverse=higher)
    return [ranked.index(round(v, precision)) for v in values]


def colored(text: str, place: int) -> str:
    """Colour a table entry by its place, as the paper's table does."""
    styled = [rf"{{\color{{{name}}}\boldmath {text}}}" for name in PLACE_COLORS] + [text]
    return styled[min(place, len(PLACE_COLORS))]


def ranked_cells(cells: list[list], ranked: list[bool], higher: bool = True,
                 show: Callable[[tuple], str] = lambda s: interval(s)) -> list[list[str]]:
    """Table cells with the first three places of every column coloured as in the paper's table.

    Parameters
    ----------
    cells : list of list
        One list per row.  A tuple ``(mean, low, high)`` is a ranked value, set
        by ``show``; a string (a count, a dash) is set as it is.
    ranked : list of bool
        Which rows compete for the places; a ceiling or a reference row does not.
    higher : bool
        Whether a higher mean is better.
    show : callable
        How a ranked value is printed.

    Returns
    -------
    list of list of str
        The cells, row by row.
    """
    out = [[c if isinstance(c, str) else show(c) for c in row] for row in cells]
    for j in range(len(cells[0])):
        rows = [r for r, row in enumerate(cells) if ranked[r] and not isinstance(row[j], str)]
        for r, place in zip(rows, places([cells[r][j][0] for r in rows], higher)):
            out[r][j] = colored(out[r][j], place)
    return out


# ---------------------------------------------------------------------------
# The experiment harness
# ---------------------------------------------------------------------------

#: The flag a submitted job runs its experiment's computation under.
RUN_FLAG = "--run"
#: The flag naming a job the submitted experiment waits on, such as the dump.
AFTER_FLAG = "--after"


def output_dir(name: str) -> Path:
    """The folder every figure, table and result of experiment ``name`` goes to."""
    path = ROOT / "outputs" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_results(name: str, results, filename: str = "results.pkl") -> None:
    """Pickle an experiment's computed results into its output folder."""
    with open(output_dir(name) / filename, "wb") as f:
        pickle.dump(results, f)


def load_results(name: str, filename: str = "results.pkl"):
    """Read back what :func:`save_results` stored."""
    with open(output_dir(name) / filename, "rb") as f:
        return pickle.load(f)


def experiment(
    name: str,
    compute: Callable[[], object],
    report: Callable[[object], None],
    queue: tuple[str, str],
    gres: str = "",
    after: str = "",
    cpus: int = CPUS,
) -> None:
    """Run one analysis experiment under the regime its command line names.

    Without a flag the experiment is submitted as one SLURM job, which reruns
    ``python -m scripts.<name>`` under ``--run``.  Scripts are always run as
    modules from the repository root, so that ``utils`` names the repository's
    metrics module and ``scripts.utils`` this one.  Under ``--run`` it computes its results, stores
    them in ``outputs/<name>/`` and draws its figures and tables.  Under
    ``--report-only`` it only redraws them from the stored results.  ``--after
    JOBID`` makes the submitted job wait until that job has succeeded.
    ``--order`` reads the random-order run of Arrow Flow Matching and keeps the
    results in ``outputs/<name>_order/``.

    Parameters
    ----------
    name : str
        Experiment name: the script's module name, its output folder and its job name.
    compute : callable
        Computes the results, which are pickled.
    report : callable
        Draws the figures and tables from the results.
    queue : tuple of str
        ``(partition, walltime)`` of the job.
    gres : str
        :data:`GPU` for a GPU job.
    after : str
        Job id the submitted job waits on.
    cpus : int
        Cores reserved for the job.
    """
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    after = sys.argv[sys.argv.index(AFTER_FLAG) + 1] if AFTER_FLAG in sys.argv else after
    out = name + VARIANT
    if flag == REPORT_ONLY_FLAG:
        report(load_results(out))
        return
    if flag == RUN_FLAG:
        results = compute()
        save_results(out, results)
        report(results)
        return
    job = submit(out, queue, ANALYSIS_MEM, f"python -m scripts.{name} {RUN_FLAG} {ORDER_FLAG * bool(VARIANT)}\n",
                 gres=gres, after=after, cpus=cpus)
    print(f"Submitted {out} as job {job} on {queue[0]}, log in {LOGS}/")


def pmap(fn: Callable, items: list, chunksize: int = 64) -> list:
    """Map a picklable function over ``items`` on every allocated core."""
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        return pool.map(fn, items, chunksize=chunksize)


def bootstrap(values: list[float], draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``values`` with its 95% percentile-bootstrap interval.

    Parameters
    ----------
    values : list of float
        Per-step measurements.
    draws : int
        Bootstrap resamples.
    seed : int
        Seed of the resampling.

    Returns
    -------
    tuple of float
        ``(mean, low, high)``.
    """
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), (draws, len(array)))].mean(1)
    return float(array.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------------------
# Featurisation caches
# ---------------------------------------------------------------------------

DATA_ROOT = "data/flower_new_dataset"
#: The collates whose featurisation is expensive enough to be worth pre-building.
COLLATES = (CollateAFM, CollateReactronFaithful, CollateElectro)


def prep_caches(wanted: set[str]) -> None:
    """Pre-build the featurisation caches and train-filter masks.

    Building the caches once, before any GPU job starts, avoids the concurrent
    cache-build race when several jobs start together, and keeps the hours-long,
    CPU-bound RDKit work off the GPU partitions.

    Parameters
    ----------
    wanted : set of str
        Collate class names to build; empty builds every one in :data:`COLLATES`.
    """
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    for collate_cls in COLLATES:
        tag = collate_cls.__name__
        if wanted and tag not in wanted:
            continue
        collate = collate_cls(eval_mode=False)
        for split, key in (("val", ()), ("train", (None, None, 0))):
            steps = load_steps(os.path.join(DATA_ROOT, f"{split}.txt"))
            path = _cache_path(DATA_ROOT, split, tag, (tag, *key))
            trainable = collate_cls.trainable if split == "train" else None
            print(f"building {tag} {split} cache ({len(steps)} steps) -> {path}", flush=True)
            ds = FeaturizedDataset(steps, collate.featurize, path, workers, trainable)
            print(f"  done: {len(ds)} usable records", flush=True)


# ---------------------------------------------------------------------------
# Models and the shared test subset
# ---------------------------------------------------------------------------

#: Size of the random part of the analysis subset of the test split.  Every
#: tagged test step (PMechDB and RMechDB sources) is added on top of it, so that
#: the source-specific analyses see all of them.
SUBSET_RANDOM = 20000
#: Where the networks run: a GPU when the job has one, else every core of a CPU
#: node.  The evaluation runs in bfloat16 autocast on the GPU (see ``eval.py``),
#: which :func:`autocast` repeats there; on a CPU the networks run in float32.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#: Candidates per step, the budget of the main comparison.
BUDGET = 10
#: Source tags of the steps FlowER took from the curated databases.
SOURCE_TAGS = ("PM", "PC", "RS", "RC")
#: The two parts of the chemist-arrow set, as ``(name, tags)``.
CHEMIST_GROUPS = (("polar steps, arrows drawn in PMechDB", ("PM",)),
                  ("radical steps, half-arrows drawn in RMechDB", ("RS", "RC")))


def random_part(step: tuple[str, str, str]) -> bool:
    """Whether a step of the analysis subset belongs to its random part.

    The subset adds every tagged step to a random sample of the test split, so the
    tagged steps are over-represented there (about 11% against 1.1% of the split).
    Statistics meant to describe the test split are therefore taken over the
    random part only, and the tagged steps are analysed on their own.
    """
    return step[2] not in SOURCE_TAGS


def analysis_subset() -> list[tuple[str, str, str]]:
    """The seeded subset of the test split every interpretability experiment reads.

    Returns
    -------
    list of (reactant, product, tag)
        The steps, in file order.
    """
    steps = read_steps(os.path.join(DATA_ROOT, "test.txt"))
    chosen = set(random.Random(0).sample(range(len(steps)), SUBSET_RANDOM))
    return [s for i, s in enumerate(steps) if i in chosen or s[2] in SOURCE_TAGS]


#: The protocol the paper's headline table decodes every model under: candidates
#: sampled from the model and ranked by how often each product arrived.  It is the
#: one protocol all nine models can fill.
PAPER_PROTOCOL = ("model.decode=sample", "model.ranking=frequency")


#: Suffix of a model key, and of its run directory, for a run fine-tuned on
#: curated training steps (``scripts.experiment_4``), followed by the name
#: of the run.
FINETUNED = "_finetuned"
#: Untagged training steps replayed with the curated steps of a replay run, so that
#: the model keeps seeing its original task while it is fine-tuned.
REPLAY = 20000
#: The fine-tuning runs, by name: the source tags fine-tuned on, the curated
#: PMechDB steps alone or the curated steps of PMechDB and RMechDB together, and
#: how many untagged training steps are replayed with them.
FINETUNE_SETS = {"polar": ("[PM]", 0), "polar_replay": ("[PM]", REPLAY),
                 "curated": ("[PM,RS,RC]", 0), "curated_replay": ("[PM,RS,RC]", REPLAY)}
#: What the table rows call each fine-tuning run.
FINETUNE_LABELS = {"polar": "fine-tuned on polar steps", "polar_replay": "fine-tuned on polar steps, with replay",
                   "curated": "fine-tuned on polar and radical steps",
                   "curated_replay": "fine-tuned on polar and radical steps, with replay"}
#: The seeds the interpretability table is averaged over: each repeats the
#: fine-tuning, the decoding and the sampling of mechanisms, from the one trained
#: checkpoint of every model.
ARROW_SEEDS = (0, 1, 2)
#: The models fine-tuned: the four whose own process can be read as arrows.
FINETUNE_MODELS = ("electro", "flower", "flower_discrete", "afm")


def finetuned(model: str, variant: str) -> str:
    """The key of ``model`` fine-tuned as the run ``variant`` of :data:`FINETUNE_SETS`."""
    return f"{model}{FINETUNED}_{variant}"


def base_model(name: str) -> str:
    """The model key a possibly fine-tuned or seeded key starts from."""
    return split_seed(name)[0].split(FINETUNED)[0]


#: Suffix of a key repeated with another seed, followed by the seed.  A seeded
#: fine-tuned key, or a key of a run trained with that seed, names that run, decoded
#: with it; any other seeded key decodes its one checkpoint with that seed.
SEEDED = "_s"


def seeded(key: str, seed: int) -> str:
    """The key of ``key`` repeated with ``seed``; seed 0 is the key itself."""
    return f"{key}{SEEDED}{seed}" if seed else key


def split_seed(key: str) -> tuple[str, int]:
    """A key without its seed, and the seed."""
    unseeded, seed = re.fullmatch(rf"(.*?)(?:{SEEDED}(\d+))?", key).groups()
    return unseeded, int(seed or 0)


#: Every native source followed by its fine-tuned runs, the key of each run and
#: its row label.  Every row of an interpretability table is one of these.
NATIVE_RUNS = {
    key: label for model, name in NATIVE_SOURCES.items()
    for key, label in [(model, name)] + [(finetuned(model, v), f"{name}, {FINETUNE_LABELS[v]}") for v in FINETUNE_SETS]
}


def table_label(key: str) -> str:
    """The row label of a run in a table that sets each model's fine-tuned runs under it."""
    return NATIVE_RUNS[key] if key in NATIVE_SOURCES else r"\quad " + NATIVE_RUNS[key].split(", ", 1)[1]


def group_rule(keys: list[str], k: int) -> str:
    """The rule after row ``k`` of such a table, drawn where the next model begins."""
    return r" \midrule" if k + 1 < len(keys) and keys[k + 1] in NATIVE_SOURCES else ""


def family(key: str) -> str:
    """The model of :data:`SIZES` a key of a run, possibly suffixed, starts with."""
    return max((m for m in SIZES if key.startswith(m)), key=len)


def variant(key: str) -> str:
    """The variant of a key's model, empty for the model as trained and decoded in the paper."""
    return " + filter + resample" * key.endswith(FILTER) + " random orders" * (ORDER in key) + " increments" * (INCREMENT in key)


def row_label(key: str) -> str:
    """The label of a key in a table: its model, or an indented variant of the model in the row above it."""
    return rf"\quad{variant(key)}" if variant(key) else DISPLAY_NAMES[family(key)]


def legend_name(key: str) -> str:
    """The name of a key in a legend, its model followed by its variant."""
    return DISPLAY_NAMES[family(key)] + variant(key).replace(" random", ", random")


#: The line pattern of each variant of a model in a plot, solid for the model itself.
VARIANT_LINES = {FILTER: "dashed", ORDER: "densely dotted"}


def line(key: str) -> str:
    """The pgfplots style of a key's line: its model's colour and marker, the pattern of its variant."""
    pattern = next((v for k, v in VARIANT_LINES.items() if k in key), "solid")
    return f"color={color(family(key))}, mark={mark(family(key))}, {pattern}"


def run_name(key: str, size: str = ANALYSIS_SIZE) -> str:
    """The run directory of a key: its model, the width, and the rest of the key."""
    base = family(key)
    return f"{base}_{size}{key[len(base):]}"


def model_overrides(key: str, size: str = ANALYSIS_SIZE) -> str:
    """The Hydra overrides that build the network of a key: its model, its width and, for a key of :data:`ORDER` or
    :data:`INCREMENT`, its bridge or its alphabet."""
    base = family(key)
    return " ".join((f"model={base}", *SIZES[base][size], *("model.collate_fn.random_order=true",) * (ORDER in key),
                     *INCREMENT_OVERRIDES * (INCREMENT in key)))


def load_model(model: str, size: str = ANALYSIS_SIZE, trained: bool = True, overrides: tuple[str, ...] = ()):
    """Build a model at its sweep width and load its best checkpoint onto the GPU.

    Parameters
    ----------
    model : str
        Model key of :data:`SIZES`, or such a key with a run suffix appended, such
        as :data:`FINETUNED` for its fine-tuned run, and possibly a seed
        (:func:`seeded`), which also seeds the sampler.
    size : str
        Width on the ladder.
    trained : bool
        Whether to load the checkpoint's weights; without them the network keeps
        its seeded random initialisation, the control of a probing experiment.
    overrides : tuple of str
        Further Hydra overrides, such as :data:`PAPER_PROTOCOL`.

    Returns
    -------
    tuple
        ``(network, collate, cfg)``: the network in eval mode, the evaluation
        collate of its config, and the composed config.  A key ending in
        :data:`FILTER` loads its model with the filter of :data:`FILTER_DRAWS` chains.
    """
    overrides = (*overrides, *(f"model.filter_draws={FILTER_DRAWS}",) * model.endswith(FILTER),
                 *INCREMENT_OVERRIDES * (INCREMENT in model))
    model = model.removesuffix(FILTER)
    unseeded, seed = split_seed(model)
    base = family(model)
    # A seeded key has a run of its own where one was trained, such as a fine-tuned run or a run of the
    # move-signature split; a seeded model as trained on all data reuses its one checkpoint.
    own = run_name(model, size)
    run = own if FINETUNED in model or (ROOT / "outputs" / "runs" / own).exists() else f"{base}_{size}{unseeded[len(base):]}"
    with initialize(config_path="../configs", version_base=None):
        cfg = compose(
            config_name="default_eval",
            overrides=[f"model={base}", f"model_name={run}", *SIZES[base][size], *overrides],
        )
    torch.manual_seed(0)
    network = hydra.utils.instantiate(cfg.model)
    checkpoint = torch.load(ROOT / "outputs" / "runs" / run / "checkpoints" / "best.ckpt",
                            map_location="cpu", weights_only=False)
    network.on_load_checkpoint(checkpoint)
    network.load_state_dict(checkpoint["state_dict"] if trained else network.state_dict())
    torch.manual_seed(seed)
    collate = hydra.utils.instantiate(cfg.model.collate_fn, eval_mode=True)
    return network.eval().to(DEVICE), collate, cfg


def autocast():
    """The precision context the networks run under on :data:`DEVICE`."""
    return torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda")


def batches(steps: list, collate, size: int):
    """Featurise ``steps`` in length-sorted batches on the DataLoader workers.

    Parameters
    ----------
    steps : list of (reactant, product, tag)
        Steps to batch.
    collate : callable
        Evaluation collate of the model.
    size : int
        Steps per batch.

    Yields
    ------
    tuple
        ``(indices, batch)``: positions into ``steps`` and the batch on :data:`DEVICE`.
    """
    order = sorted(range(len(steps)), key=lambda i: len(steps[i][0]))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    loader = DataLoader(
        [[steps[i] for i in g] for g in groups], batch_size=None, collate_fn=collate,
        num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")),
    )
    for group, batch in zip(groups, loader):
        yield group, {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in batch.items()}


def result_record(result, reactant: str) -> dict:
    """The prediction record of one step from a model's ranked map-free result.

    Parameters
    ----------
    result : models.base.StepResult
        What :meth:`predict` returns for the step.
    reactant : str
        The step's reactant, against which the candidates are checked.

    Returns
    -------
    dict
        ``ranked`` (canonical products, best first), ``mapped`` (None, as the
        products carry no atom map), ``scores``, ``valid`` (the fraction of
        candidates that parse as molecules) and ``conserved`` (the fractions
        that keep the reactant's valence electrons, heavy atoms and protons, as
        :func:`utils.compute_metrics` counts them).
    """
    source = composition(reactant)
    flags = np.array([_flags(source, composition(a) if a else None) for a in result.attempts], dtype=float)
    return {
        "ranked": [s for s, _ in result.ranked], "mapped": None,
        "scores": [float(v) for _, v in result.ranked],
        "valid": float(flags[:, 0].mean()),
        "conserved": tuple(float(v) for v in flags[:, 1:].mean(0)),
    }


def load_dump(model: str) -> list[dict]:
    """The prediction dump of one model on the analysis subset (``dump``)."""
    return load_results("dump", f"{model}.pkl")


def load_truth() -> dict:
    """The ground truth of the analysis subset, computed once and cached with the dump.

    Returns
    -------
    dict
        ``steps`` (the subset), ``product`` (canonical recorded product of each
        step), ``branches`` (every canonical product the test split records for
        the step's reactant) and ``reference`` (the move decomposition of each
        step, None where the training bridge cannot write it).
    """
    path = output_dir("dump") / "truth.pkl"
    if path.exists():
        return load_results("dump", "truth.pkl")
    steps = analysis_subset()
    wanted = {r for r, _, _ in steps}
    recorded: dict[str, set] = {}
    for r, p, _ in (s for s in read_steps(os.path.join(DATA_ROOT, "test.txt")) if s[0] in wanted):
        recorded.setdefault(r, set()).add(p)
    unique = sorted({p for ps in recorded.values() for p in ps})
    canon = dict(zip(unique, pmap(canonical_match_smiles, unique)))
    truth = {
        "steps": steps,
        "product": [canon[p] for _, p, _ in steps],
        "branches": [frozenset(canon[p] for p in recorded[r]) for r, _, _ in steps],
        "reference": pmap(reference_moves, [(r, p) for r, p, _ in steps]),
    }
    save_results("dump", truth, "truth.pkl")
    return truth


def reference_moves(pair: tuple[str, str]) -> list[tuple] | None:
    """The alphabet's decomposition of a mapped step, as the training bridge computes it."""
    ids, rbe, pbe = step_matrices(*pair)
    return decompose(ids.astype(np.int64), rbe, pbe)


def top1_mapped(record: dict) -> str:
    """The atom-mapped top-1 candidate of a dump record, or empty when there is none."""
    return record["mapped"][0] if record["mapped"] else ""


def change_moves(before: np.ndarray, after: np.ndarray) -> list[tuple] | None:
    """The moves of a change between two states, read as curly arrows.

    The change is factorised exactly as the training bridge factorises a step
    (:func:`models.afm.odd_moves` for a change of odd parity, which reads it by
    half-arrows as the RMechDB curators draw them, and
    :func:`models.afm.pair_moves` otherwise).  The state after the change need
    not pass Arrow Flow Matching's table, and the moves are not ordered, since
    the arrows of one change are concerted.  Only conservation of electrons is
    asked.

    Returns
    -------
    list of (kind, i, j) or None
        The moves, empty when nothing changes, or None when the change conserves
        no electron count or admits no factorisation.
    """
    if electrons(before) != electrons(after):
        return None
    changes = extract_changes(before, after)
    if changes.is_empty():
        return []
    odd = any(d % 2 for _, d in changes.lone)
    return odd_moves(before, after, changes) if odd else pair_moves(before, after)


def _native_task(task: tuple) -> Counter | None:
    """Native arrows of one step for one model, for the process pool; see :func:`native_arrows`."""
    kind, reactant, payload, candidate = task
    _, rbe, _ = step_matrices(reactant, reactant)
    if kind == "electro":
        matrices = step_matrices(reactant, candidate) if candidate else None
        return None if matrices is None else path_arrows(payload, rbe, matrices[2])
    states = payload if kind == "flower_discrete" else np.stack([round_be_matrix(x) for x in payload.astype(float)])
    return internal_arrows(np.rint(states), rbe)


def native_arrows(name: str, records: list[dict], steps: list, index: list[int]) -> list[Counter | None]:
    """The arrows a model's own process gives for its top-1 candidate on the given steps.

    Arrow Flow Matching is read from its trajectory, ELECTRO from its electron
    path (:func:`path_arrows`), and each FlowER model from the chain of states
    behind its top-1 candidate (:func:`internal_arrows`).  A step has no arrows
    (None) when the process gives none: no candidate, a trajectory the model's
    fallback replaced, a path or a chain update that does not conserve electrons,
    or a chain the dump did not keep.

    Parameters
    ----------
    name : str
        A key of :data:`NATIVE_RUNS`.
    records : list of dict
        The model's dump.
    steps : list
        The analysis subset.
    index : list of int
        Steps to read.
    """
    model = family(name)
    if model == "afm":
        return [chemist_form(records[i]["trace"][0]["moves"]) if records[i]["ranked"]
                and not records[i]["trace"][0]["fallback"] else None for i in index]
    payload = [records[i]["paths"][0] if model == "electro" else records[i]["states"] for i in index]
    usable = [bool(records[i]["ranked"]) and p is not None for i, p in zip(index, payload)]
    tasks = [(model, steps[i][0], p, top1_mapped(records[i])) for i, p, u in zip(index, payload, usable) if u]
    native = iter(pmap(_native_task, tasks, chunksize=4))
    return [next(native) if u else None for u in usable]


def native_sources(truth: dict, index: list[int], names: list[str]) -> tuple[dict, dict]:
    """Native sources of arrows on the given steps, and whether each model's top-1 is right.

    Parameters
    ----------
    truth : dict
        The analysis subset and its answers.
    index : list of int
        Steps to read.
    names : list of str
        Keys of :data:`NATIVE_RUNS`, possibly seeded.

    Returns
    -------
    arrows, correct : dict
        Per key, one arrow multiset (or None) and one boolean per step.
    """
    arrows, correct = {}, {}
    for name in names:
        records = load_dump(name)
        arrows[name] = native_arrows(name, records, truth["steps"], index)
        correct[name] = [bool(records[i]["ranked"]) and records[i]["ranked"][0] == truth["product"][i] for i in index]
    return arrows, correct


def interval(stat: tuple[float, float, float], digits: int = 3) -> str:
    """A mean with its 95% interval, as a table cell."""
    return rf"{stat[0]:.{digits}f} {{\scriptsize [{stat[1]:.2f}, {stat[2]:.2f}]}}"


def delta_units(reactant_be: np.ndarray, product_be: np.ndarray, classes: np.ndarray) -> Counter:
    """The net change of a step as a multiset of signed unit changes over symmetry classes.

    Every entry that changes by ``d`` contributes ``|d|`` copies of its two atom
    classes and the sign of ``d``.  Unlike an arrow set, this multiset involves no
    choice of factorisation, so agreement on it is free of any drawing convention.
    """
    changes = extract_changes(reactant_be, product_be)
    units = Counter()
    for i, j, d in changes.bonds:
        units[(*sorted((int(classes[i]), int(classes[j]))), int(np.sign(d)))] += abs(d) // 2
    for i, d in changes.lone:
        units[(int(classes[i]), int(classes[i]), int(np.sign(d)))] += abs(d)
    return units


def why_inexpressible(pair: tuple[str, str]) -> str:
    """Why the training bridge cannot write a step, as one short reason.

    The reasons follow the order in which :func:`models.afm.decompose` tests: the
    product must be a state the stop gate accepts, the change must factor into
    moves (half-arrows and pair arrows for a step of odd parity, pair arrows
    otherwise), and some order of the moves must keep every prefix admissible.
    """
    ids, rbe, pbe = step_matrices(*pair)
    changes = extract_changes(rbe, pbe)
    odd = any(d % 2 for _, d in changes.lone)
    moves = odd_moves(rbe, pbe, changes) if odd else pair_moves(rbe, pbe)
    order = (
        (not in_sector(pbe, ids.astype(np.int64)), "product outside the table"),
        (odd and moves is None, "radical step with no factorisation into moves"),
        (moves is None, "no factorisation into arrows"),
        (decompose(ids.astype(np.int64), rbe, pbe) is None, "no admissible order of the moves"),
    )
    return next((reason for test, reason in order if test), "expressible")


# ---------------------------------------------------------------------------
# Traced roll-outs of Arrow Flow Matching
# ---------------------------------------------------------------------------

def decode_class(index: int, n: int) -> tuple[int, int, int] | None:
    """The move ``(kind, i, j)`` a flat head class stands for, or None for stop."""
    if index >= NUM_MOVES * n * n:
        return None
    kind, rest = divmod(index, n * n)
    return kind, rest // n, rest % n


def _entropy(log_probs: torch.Tensor) -> torch.Tensor:
    """Entropy of each row of a masked log-softmax, in nats."""
    return -(log_probs.exp() * log_probs.masked_fill(~torch.isfinite(log_probs), 0.0)).sum(1)


@torch.no_grad()
def afm_trace(model, batch: dict, width: int, forced: int = 0) -> list[list[dict]]:
    """Beam search of Arrow Flow Matching that keeps every hypothesis' trajectory.

    The search is :meth:`models.afm.ArrowFlowMatching._rollout`, step for step,
    with one addition: at every position it records the chosen class, the row it
    was expanded from, the entropy and the three most probable classes of the
    masked head, and whether stopping was admissible.  Back-tracking the parents
    then gives each final hypothesis its moves and the head's state before each
    decision.

    The candidates are advanced by the model's own decoder, beam search or
    independent sampling, as :attr:`hparams.decode` says.  At every decision it
    also records how the head's mass and entropy fall on the reaction centre, the
    atoms whose row differs between ``batch["src"]`` and ``batch["tgt"]``: the
    probability of the moves that touch the centre, and the share of the entropy
    those moves carry.

    With ``forced > 0`` the width must be one, and the first decision is replaced
    by the move ranked ``forced`` among the admissible moves (stop excluded, the
    best move being rank 0).  The rest is decoded greedily.

    Parameters
    ----------
    model : ArrowFlowMatching
        The network.
    batch : dict
        Collated on-device batch.
    width : int
        Beam width.
    forced : int
        Rank of the forced first move, or 0 for none.

    Returns
    -------
    list of list of dict
        Per step, one record per hypothesis in generation order, with keys
        ``state`` (final matrix), ``score``, ``moves``, ``entropy``, ``top`` (per
        decision, three ``(move or None, probability)`` pairs), ``stop`` (per
        decision, the probability of stopping), ``centre_mass`` and
        ``centre_entropy`` (per decision), and ``stopped``.
    """
    source = model._source(batch)
    centre = centre_mask(batch)
    lengths = batch["lengths"]
    b, n, _ = source.shape
    chunk = max(1, _SAMPLE_BUDGET // (width * n * n))
    out: list[list[dict]] = []
    for start in range(0, b, chunk):
        stop_row = min(start + chunk, b)
        out.extend(_trace_chunk(
            model, batch["atom_ids"][start:stop_row], lengths[start:stop_row],
            source[start:stop_row], centre[start:stop_row], width, forced,
        ))
    return out


def centre_mask(batch: dict) -> torch.Tensor:
    """``(B, N)`` True on the atoms whose row of the matrix the recorded step changes."""
    lengths = batch["lengths"]
    n = batch["src"].shape[1]
    node = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
    pair = node[:, :, None] & node[:, None, :]
    return ((batch["src"] != batch["tgt"]) & pair).any(-1)


def _centre_share(log_probs: torch.Tensor, centre: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Probability of the moves that touch the centre, and the share of the entropy they carry."""
    touch = (centre[:, :, None] | centre[:, None, :]).unsqueeze(1).expand(-1, NUM_MOVES, n, n).reshape(len(centre), -1)
    touch = torch.cat([touch, torch.zeros_like(touch[:, :1])], dim=1)
    probs = log_probs.exp()
    terms = -(probs * log_probs.masked_fill(~torch.isfinite(log_probs), 0.0))
    return (probs * touch).sum(1), (terms * touch).sum(1) / terms.sum(1).clamp(min=1e-12)


def _trace_chunk(model, atom_ids, lengths, source, centre, width, forced):
    """One chunk of :func:`afm_trace`; see there."""
    advance = DECODERS[model.hparams.decode]
    rows = atom_ids.shape[0] * width
    n = source.shape[-1]
    atom_ids = atom_ids.repeat_interleave(width, dim=0)
    lengths_r = lengths.repeat_interleave(width, dim=0)
    source = source.repeat_interleave(width, dim=0)
    centre = centre.repeat_interleave(width, dim=0)
    atom_emb = model.encoder.embed_atoms(atom_ids)
    state, settled = source.clone(), source.clone()
    score = torch.full((rows,), -math.inf if advance is _beam_step else 0.0, device=source.device)
    score[::width] = 0.0
    done = torch.zeros(rows, dtype=torch.bool, device=source.device)
    real = torch.isfinite(score)
    step = torch.zeros(rows, device=source.device)
    records = []
    for position in range(model.max_moves):
        log_probs = model._score(atom_ids, lengths_r, _real(lengths_r, n), state, source, step, atom_emb=atom_emb)
        if forced and position == 0:
            pick = log_probs[:, :-1].topk(forced + 1, dim=1).indices[:, forced]
            keep = torch.full_like(log_probs, -math.inf)
            keep.scatter_(1, pick[:, None], 0.0)
            log_probs = keep
        stoppable = log_probs[:, -1] > -math.inf
        top = log_probs.topk(3, dim=1)
        entropy = _entropy(log_probs)
        mass, share = _centre_share(log_probs, centre, n)
        settled = torch.where(stoppable[:, None, None], state, settled)
        choice, score, parent = advance(log_probs, score, done, width)
        state, settled, done, step = (t[parent] for t in (state, settled, done, step))
        real = torch.isfinite(score)
        kind, rest = choice // (n * n), choice % (n * n)
        live = real & ~(done | (choice == NUM_MOVES * n * n))
        scatter_moves(state, kind, rest // n, rest % n, live)
        step = step + live.float()
        records.append(tuple(t.cpu().numpy() for t in (
            parent, choice, live, entropy, top.indices, top.values.exp(), log_probs[:, -1].exp(), stoppable,
            mass, share,
        )))
        done = ~live
        if bool(done.all()):
            break
    final = torch.where((done & real)[:, None, None], state, settled).cpu().numpy()
    values = score.float().cpu().numpy()
    stopped = (done & real).cpu().numpy()
    lengths_np = lengths.cpu().numpy()
    out = []
    for molecule in range(rows // width):
        size = int(lengths_np[molecule])
        hypotheses = []
        for slot in range(molecule * width, (molecule + 1) * width):
            hypotheses.append(_backtrack(records, slot, n, size, final[slot], values[slot], stopped[slot]))
        out.append(hypotheses)
    return out


def _backtrack(records, slot, n, size, final, score, stopped) -> dict:
    """Follow one final beam slot back to the root; see :func:`afm_trace`."""
    path = []
    for parent, choice, live, entropy, top_idx, top_p, stop_p, stoppable, mass, share in reversed(records):
        origin = parent[slot]
        path.append((choice[slot], live[slot], entropy[origin], top_idx[origin], top_p[origin],
                     stop_p[origin], stoppable[origin], mass[origin], share[origin]))
        slot = origin
    path.reverse()
    decisions = path[: next((k + 1 for k, p in enumerate(path) if not p[1]), len(path))]
    moves = [decode_class(int(c), n) for c, live, *_ in decisions if live]
    if not stopped:
        last = max((k for k, p in enumerate(decisions) if p[6]), default=0)
        moves, decisions = moves[:last], decisions[: last + 1]
    return {
        "state": final[:size, :size].astype(np.int8),
        "score": float(score),
        "moves": [tuple(int(v) for v in m) for m in moves],
        "entropy": [float(p[2]) for p in decisions],
        "top": [[(decode_class(int(c), n), float(q)) for c, q in zip(p[3], p[4])] for p in decisions],
        "stop": [float(p[5]) for p in decisions],
        "centre_mass": [float(p[7]) for p in decisions],
        "centre_entropy": [float(p[8]) for p in decisions],
        "stopped": bool(stopped),
    }


@torch.no_grad()
def chain_uncertainty(model, batch: dict, paths: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Entropy of Discrete FlowER's entry heads along given chains, and its share on the centre.

    The heads are recomputed at the states the chains actually visited, so the
    numbers describe the chain that produced a candidate and not a fresh draw.  At
    Euler step ``i`` the network sees state ``x_i`` at time ``i / S``.

    Parameters
    ----------
    model : DiscreteFlowER
        The network.
    batch : dict
        Collated on-device batch, one chain per step.
    paths : torch.Tensor
        ``(B, S + 1, N, N)`` states of :meth:`DiscreteFlowER.sample_chains`.

    Returns
    -------
    entropy, share : np.ndarray
        ``(B, S)`` summed entry entropies in nats, and the share of each carried
        by the entries that touch the reaction centre.
    """
    source, node_mask, pair_mask, off_mask = model._integer_matrices(batch)
    centre = centre_mask(batch)
    touch = centre[:, :, None] | centre[:, None, :]
    b, n, _ = source.shape
    steps = model.flow_steps
    entropy, share = [], []
    for i in range(steps):
        t = torch.full((b,), i / steps, device=source.device)
        bond_logits, lone_logits = model.encoder(batch["atom_ids"], batch["lengths"], paths[:, i].long(), source, t)
        bond_h = _entropy(bond_logits.float().log_softmax(1).permute(0, 2, 3, 1).reshape(-1, bond_logits.shape[1])).view(b, n, n)
        lone_h = _entropy(lone_logits.float().log_softmax(1).permute(0, 2, 1).reshape(-1, lone_logits.shape[1])).view(b, n)
        total = 0.5 * (bond_h * off_mask).sum((1, 2)) + (lone_h * node_mask).sum(1)
        on_centre = 0.5 * (bond_h * off_mask * touch).sum((1, 2)) + (lone_h * node_mask * centre).sum(1)
        entropy.append(total.cpu().numpy())
        share.append((on_centre / total.clamp(min=1e-12)).cpu().numpy())
    return np.stack(entropy, 1), np.stack(share, 1)


# ---------------------------------------------------------------------------
# The probability a model gives a candidate
# ---------------------------------------------------------------------------

#: Equal-width bins of the expected calibration error.
CALIBRATION_BINS = 10


def decomposable(pair: tuple[str, str]) -> bool:
    """Whether the change from a reactant to a mapped candidate splits into moves."""
    ids, rbe, pbe = step_matrices(*pair)
    return decompose(ids.astype(np.int64), rbe, pbe) is not None


@torch.no_grad()
def trajectories(network, collate, pairs: list[tuple], size: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The reference moves of each ``(reactant, mapped product, tag)`` and the log-probability of every decision.

    Arrow Flow Matching scores the moves of the product's decomposition, in the
    order it is trained on, and then the stop.  A product whose change does not
    split into moves has no trajectory, an empty one with log-probability
    ``-inf``.

    Returns
    -------
    tuple of list
        Per pair, the ``(M, 3)`` moves and the ``(M + 1,)`` log-probabilities.
    """
    usable = pmap(decomposable, [p[:2] for p in pairs], 64)
    moves = [np.zeros((0, 3), dtype=int)] * len(pairs)
    logp = [np.array([-np.inf])] * len(pairs)
    rows = [i for i, u in enumerate(usable) if u]
    with autocast():
        for group, batch in batches([pairs[i] for i in rows], collate, size):
            decisions = network.reference_log_probs(batch).cpu().numpy()
            for k, g in enumerate(group):
                count = int(batch["move_count"][k])
                moves[rows[g]] = batch["moves"][k, :count].cpu().numpy()
                logp[rows[g]] = decisions[k, :count + 1]
    return moves, logp


@torch.no_grad()
def denoised(network, batch: dict, paths: list[list[torch.Tensor]], ends: list[torch.Tensor]) -> list[tuple]:
    """How the last head of each chain of Discrete FlowER scores some end matrices of its step.

    Parameters
    ----------
    network : DiscreteFlowER
        The model that drew the chains.
    batch : dict
        Collated on-device batch.
    paths : list of list of torch.Tensor
        Per step and chain, the states of :meth:`models.flower_discrete.DiscreteFlowER.sample_chains`.
    ends : list of torch.Tensor
        Per step, ``(J, N, N)`` end matrices padded to the batch.

    Returns
    -------
    list of tuple
        Per step, the ``(chains, J)`` log-probability each chain's last head gives
        each end matrix, and the ``(J, N, N)`` log of the probability of each of its
        entries averaged over the chains, lone electrons on the diagonal.
    """
    source, node_mask, _, off_mask = network._integer_matrices(batch)
    b, n, _ = source.shape
    out = []
    for s in range(b):
        # A filtered step keeps its passing chains, so the number of chains is read per step, and a step
        # whose chains all fail gives every end matrix probability zero.
        chains = len(paths[s])
        if not chains:
            out.append((np.full((1, len(ends[s])), -np.inf), np.full((len(ends[s]), n, n), -np.inf)))
            continue
        t = torch.full((chains,), 1.0 - 1.0 / network.flow_steps, device=source.device)
        before = torch.stack([p[-2] for p in paths[s]]).long()
        rows = torch.full((chains,), s, device=source.device)
        bond, lone = network.encoder(batch["atom_ids"][rows], batch["lengths"][rows], before, source[rows], t)
        bond, lone = bond.float().log_softmax(1), lone.float().log_softmax(1)
        end = ends[s].long()
        # The diagonal holds lone electrons, which the bond head has no class for.
        on_bond = bond[:, None].expand(-1, len(end), -1, -1, -1).gather(
            2, end.masked_fill(~off_mask[s], 0)[None, :, None].expand(chains, -1, -1, -1, -1)).squeeze(2)
        diag = torch.diagonal(end, dim1=-2, dim2=-1)
        on_lone = lone[:, None].expand(-1, len(end), -1, -1).gather(
            2, diag[None, :, None].expand(chains, -1, -1, -1)).squeeze(2)
        entries = on_bond.masked_fill(~off_mask[s], 0.0) + torch.diag_embed(on_lone * node_mask[s])
        joint = 0.5 * (on_bond * off_mask[s]).sum((2, 3)) + (on_lone * node_mask[s]).sum(2)
        mean = entries.logsumexp(0) - math.log(chains)
        out.append((joint.cpu().numpy(), mean.cpu().numpy()))
    return out


def auroc(score: np.ndarray, right: np.ndarray) -> float:
    """The probability that a right alternative outscores a wrong one, ties counting half."""
    r = rankdata(score)
    n1, n0 = right.sum(), (~right).sum()
    return float((r[right].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(confidence: np.ndarray, right: np.ndarray) -> float:
    """Expected calibration error over :data:`CALIBRATION_BINS` equal bins of the confidence."""
    bins = np.minimum((confidence * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    return float(sum(abs(confidence[bins == b].mean() - right[bins == b].mean()) * (bins == b).mean()
                     for b in np.unique(bins)))


def top_chain(candidates: list[tuple[str, object]], top: str) -> int:
    """Index of the chain that produced the top-1 product, the best-scored one among ties."""
    matching = [k for k, (mapped, _) in enumerate(candidates) if mapped and canonical_match_smiles(mapped) == top]
    return max(matching, key=lambda k: candidates[k][1].logp)


def path_arrows(path: list[int], reactant_be: np.ndarray, product_be: np.ndarray) -> Counter | None:
    """The chemist arrows ELECTRO's electron path draws, or None when they do not give its product.

    ELECTRO's decoder (:func:`chem.electro_path_to_changes`) reads edge ``k`` of the
    path ``(a_0, ..., a_L)`` as a removed bond when ``k`` is odd and an added bond
    when even, a first edge from an atom to itself as taking that atom's lone
    pair, and gives the two ends of the chain the lone-pair changes that conserve
    electrons.  One end therefore loses a lone pair (the donor) and the other
    gains one (the acceptor).  Walking the bond edges from the donor, the first
    added bond is the donor's lone pair forming it, each removed bond followed by
    an added bond at a shared atom is one bond migration, and a last removed bond
    collapses onto the acceptor.  The arrows are kept only when they turn the
    reactant into the product ELECTRO decoded from the same path.
    """
    changes = electro_path_to_changes(path, reactant_be)
    donors = [a for a, d in changes.lone if d < 0]
    edges = [(a, b, (k + 1) % 2 == 0) for k, (a, b) in enumerate(zip(path[:-1], path[1:])) if a != b]
    if len(donors) != 1 or not edges:
        return None
    walk = edges if donors[0] in edges[0][:2] and (edges[0][2] or path[0] == path[1]) else [
        (b, a, added) for a, b, added in reversed(edges)]
    arrows, k = Counter(), 0
    if walk[0][2]:
        arrows[(LB, donors[0], walk[0][0] + walk[0][1] - donors[0])] += 1
        k = 1
    while k < len(walk):
        a, b, _ = walk[k]
        if k + 1 < len(walk):
            c, d, _ = walk[k + 1]
            shared = ({a, b} & {c, d}).pop()
            arrows[(BB, a + b - shared, shared, c + d - shared)] += 1
            k += 2
        else:
            arrows[(BA, a, b)] += 1
            k += 1
    return arrows if np.array_equal(apply_arrows(reactant_be, arrows), product_be) else None


def electro_candidates(model, batch: dict, width: int, start_mask: torch.Tensor):
    """ELECTRO's candidates as :meth:`Electro.mapped_candidates` returns them, with their paths.

    Returns
    -------
    candidates : list of list of (str, Score)
        Per step, the reconstructed candidates in generation order.
    paths : list of list of list of int
        The electron path of every candidate, in the same order.
    """
    searched = model.search_paths(batch, width, start_mask)
    decoded = [model._decode_paths(paths, rbe, width) for paths, rbe in zip(searched, batch["reactant_be"])]
    candidates = reconstruct(batch["reactant_mols"], [m for m, _ in decoded], [s for _, s in decoded],
                             product_mapped_smiles_from_be)
    return candidates, [[p for p, _ in paths[:width]] or [[]] for paths in searched]


def internal_arrows(states: np.ndarray, reactant_be: np.ndarray) -> Counter | None:
    """The arrows of an entrywise chain, read off the differences of its successive states.

    Each Euler update of Discrete FlowER or Continuous FlowER (rounded to integers)
    is read by :func:`change_moves`, and the moves of all updates are pooled
    before being written as chemist arrows.  The chain has an arrow account only
    when every update conserves electrons and factorises.

    Parameters
    ----------
    states : np.ndarray
        ``(S + 1, N, N)`` integer states, the last one the endpoint.
    reactant_be : np.ndarray
        The reactant, the state every chain starts from.

    Returns
    -------
    Counter or None
        The pooled arrows, or None when some update has no arrow reading.
    """
    frames = [reactant_be] + [s.astype(float) for s in states[1:]]
    moves = [change_moves(a, b) for a, b in zip(frames[:-1], frames[1:])]
    return None if any(m is None for m in moves) else chemist_form([y for m in moves for y in m])


# ---------------------------------------------------------------------------
# Steps as matrices, moves and arrows
# ---------------------------------------------------------------------------

#: Kinds of a chemist arrow.  ``LB``: a lone pair on ``i`` forms a bond to ``j``.
#: ``BA``: the bond ``i-b`` collapses onto ``b``.  ``BB``: the pair of the bond
#: ``i-b`` shifts to the bond ``b-k``, which is what a chemist draws as one arrow
#: and the alphabet as a bond-to-lone move onto ``b`` followed by a lone-to-bond
#: move from ``b``.  ``HO`` and ``CO`` are the half-arrow pairs of homolysis and
#: colligation.
LB, BA, BB, HO, CO = "lb", "ba", "bb", "ho", "co"
#: The move names as the paper sets them.
MOVE_NAMES = (
    r"\textsc{lone}$\to$\textsc{bond}", r"\textsc{bond}$\to$\textsc{lone}",
    r"\textsc{homolysis}", r"\textsc{colligation}",
)


def step_matrices(reactant: str, product: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The element indices and the two bond--electron matrices of a mapped step.

    Parameters
    ----------
    reactant, product : str
        Atom-mapped SMILES over the same map.

    Returns
    -------
    tuple of np.ndarray or None
        ``(atom_ids, reactant_be, product_be)``, or None when the product does not
        carry the reactant's atoms.
    """
    ids, rbe = atom_types_and_be(mol_from_mapped_smiles(reactant))
    pids, pbe = atom_types_and_be(mol_from_mapped_smiles(product))
    same = len(ids) == len(pids) and bool((ids == pids).all())
    return (ids, rbe, pbe) if same else None


def electrons(matrix: np.ndarray) -> int:
    """Valence electrons a bond--electron matrix carries: the diagonal plus two per bonding pair."""
    return int(round(matrix.sum()))


def prefix_states(reactant_be: np.ndarray, moves: list[tuple]) -> list[np.ndarray]:
    """Every state a move sequence passes through, the reactant first."""
    states = [reactant_be.copy()]
    for move in moves:
        states.append(states[-1].copy())
        apply_move(states[-1], *move)
    return states


def chemist_form(moves: list[tuple]) -> Counter:
    """Merge a move multiset into the arrows a chemist draws.

    A bond-to-lone move onto atom ``b`` and a lone-to-bond move from ``b`` are
    one bond migration in a chemist's drawing, and become one ``BB`` arrow.  The
    arrows of one elementary step are concerted, so the result is a multiset.

    Parameters
    ----------
    moves : list of (kind, i, j)
        Moves of the alphabet.

    Returns
    -------
    Counter
        Arrows as ``(kind, atoms...)`` tuples.
    """
    breaks = sorted((i, j) for k, i, j in moves if k == BOND_TO_LONE)
    forms = sorted((i, j) for k, i, j in moves if k == LONE_TO_BOND)
    arrows = Counter()
    for i, b in breaks:
        partner = next((p for p, (s, t) in enumerate(forms) if s == b and t != i), None)
        arrows[(BA, i, b) if partner is None else (BB, i, b, forms.pop(partner)[1])] += 1
    arrows.update((LB, i, j) for i, j in forms)
    arrows.update((HO, min(i, j), max(i, j)) for k, i, j in moves if k == HOMOLYSIS)
    arrows.update((CO, min(i, j), max(i, j)) for k, i, j in moves if k == COLLIGATION)
    return arrows


#: Moves each arrow kind expands to, as functions of its atoms.
_EXPANSION = {
    LB: lambda i, j: [(LONE_TO_BOND, i, j)],
    BA: lambda i, b: [(BOND_TO_LONE, i, b)],
    BB: lambda i, b, k: [(BOND_TO_LONE, i, b), (LONE_TO_BOND, b, k)],
    HO: lambda i, j: [(HOMOLYSIS, i, j)],
    CO: lambda i, j: [(COLLIGATION, i, j)],
}


def expand(arrows: Counter) -> Counter:
    """The move multiset a set of chemist arrows stands for in the alphabet."""
    moves = Counter()
    for arrow, count in arrows.items():
        for move in _EXPANSION[arrow[0]](*arrow[1:]):
            moves[move] += count
    return moves


def apply_arrows(reactant_be: np.ndarray, arrows: Counter) -> np.ndarray:
    """The matrix a concerted set of arrows turns the reactant into."""
    out = reactant_be.copy()
    for move, count in expand(arrows).items():
        for _ in range(count):
            apply_move(out, *move)
    return out


def f1(predicted: Counter, reference: Counter) -> float:
    """Harmonic mean of multiset precision and recall; one when both are empty."""
    overlap = sum((predicted & reference).values())
    total = sum(predicted.values()) + sum(reference.values())
    return 1.0 if total == 0 else 2.0 * overlap / total


def symmetry_classes(reactant: str) -> np.ndarray:
    """Per matrix index, the class of atoms the reactant cannot tell apart.

    Two atoms in one class are exchanged by a symmetry of the molecule, such as the
    three hydrogens of a methyl group, so an arrow drawn to one of them and an
    arrow drawn to another describe the same chemistry.  The classes are RDKit's
    canonical ranks without tie breaking, computed with the atom maps removed.
    """
    mol = Chem.MolFromSmiles(reactant, _PARSER)
    maps = [a.GetAtomMapNum() - 1 for a in mol.GetAtoms()]
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    ranks = np.zeros(len(maps), dtype=int)
    ranks[maps] = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    return ranks


def up_to_symmetry(arrows: Counter, classes: np.ndarray) -> Counter:
    """The arrows with every atom replaced by its symmetry class.

    The two atoms of a homolysis or a colligation are unordered, so they are
    sorted after the replacement.
    """
    out = Counter()
    for (kind, *atoms), count in arrows.items():
        mapped = [int(classes[a]) for a in atoms]
        out[(kind, *(sorted(mapped) if kind in (HO, CO) else mapped))] += count
    return out


def changed_atoms(reactant_be: np.ndarray, product_be: np.ndarray) -> frozenset[int]:
    """Atoms whose row of the matrix differs between the two states."""
    return frozenset(np.nonzero(np.abs(product_be - reactant_be).sum(1) > 0)[0].tolist())


# ---------------------------------------------------------------------------
# Curated arrow codes: PMechDB and RMechDB
# ---------------------------------------------------------------------------

_PARSER = Chem.SmilesParserParams()
_PARSER.removeHs = False


def reaction_key(reactants: str, products: str) -> str:
    """Canonical reaction SMILES without atom maps and without unchanged molecules.

    A molecule that appears unchanged on both sides, such as the third body
    ``[Ar]`` of RMechDB or a counter-ion FlowER carries along, takes no part in
    the step, and the databases differ in whether they write it.  Removing it on
    both sides lets the same step find itself in each database.

    Parameters
    ----------
    reactants, products : str
        SMILES of the two sides, atom-mapped or not.

    Returns
    -------
    str
        The key the databases are joined on.
    """
    left = Counter(canonical_match_smiles(f) for f in reactants.split("."))
    right = Counter(canonical_match_smiles(f) for f in products.split("."))
    common = left & right
    return ".".join(sorted((left - common).elements())) + ">>" + ".".join(sorted((right - common).elements()))


def _pmechdb_variants(item, index: dict[int, int]) -> list[tuple]:
    """Every reading of one PMechDB arrow as a chemist arrow over FlowER indices.

    The code writes an arrow as ``(source, sink)``, a source being an atom (its
    lone pair) or a bond, a sink an atom or a bond.  A bond drawn to an atom
    outside it forms a new bond to that atom, and the code does not say which end
    of the source bond keeps the pair, so that item is read both ways.
    """
    source, sink = item
    if isinstance(source, int):
        target = sink if isinstance(sink, int) else sink[0] + sink[1] - source
        return [(LB, index[source], index[target])]
    a, b = (index[x] for x in source)
    if isinstance(sink, int):
        c = index[sink]
        return [(BA, a + b - c, c)] if c in (a, b) else [(BB, a, b, c), (BB, b, a, c)]
    c, d = (index[x] for x in sink)
    shared = ({a, b} & {c, d}).pop()
    return [(BB, a + b - shared, shared, c + d - shared)]


def pmechdb_readings(code: str, index: dict[int, int]) -> list[Counter]:
    """Every reading of a PMechDB arrow code, such as ``(3, 1);((1, 2), 2)``, as chemist arrows."""
    readings = [[]]
    for item in (ast.literal_eval(part) for part in code.split(";")):
        readings = [r + [v] for r in readings for v in _pmechdb_variants(item, index)]
    return [Counter(r) for r in readings]


def rmechdb_readings(code: str, index: dict[int, int]) -> list[Counter]:
    """The reading of an RMechDB half-arrow code, such as ``10,11-10;10,11-11``, as moves.

    Each half-arrow moves one electron, from an atom or a bond to an atom or a
    bond.  Two half-arrows leaving one bond are a homolysis of it, and two
    arriving at one bond are a colligation into it, which is how the alphabet
    writes every radical step.  A bond left or reached by an odd number of
    half-arrows has no such reading, and the empty reading is returned for it,
    which the check against the product then rejects.  A malformed code (a few
    entries of the database carry an empty or a doubled half-arrow) has no
    reading at all.
    """
    halves = [part.split("-") for part in code.split(";") if part]
    if any(len(h) != 2 or not all(h) for h in halves):
        return []
    sources, sinks = Counter(), Counter()
    for half in halves:
        source, sink = (tuple(sorted(index[int(x)] for x in side.split(","))) for side in half)
        sources[source] += len(source) == 2
        sinks[sink] += len(sink) == 2
    even = all(v % 2 == 0 for v in (sources + sinks).values())
    arrows = Counter({(HO, *bond): v // 2 for bond, v in sources.items() if v}) + Counter(
        {(CO, *bond): v // 2 for bond, v in sinks.items() if v})
    return [arrows] if even else [Counter()]


def curated_arrows(
    entry: tuple[str, str, str], reactant: str, reactant_be: np.ndarray, product_be: np.ndarray,
    max_matches: int = 500,
) -> Counter | None:
    """Transfer the curator's arrows of a PMechDB or RMechDB step onto the matching FlowER step.

    The database reactant carries map numbers on the atoms its arrows name.  Its
    molecules that carry a map are matched into the explicit-hydrogen FlowER
    reactant by substructure search, and every match and every reading of the
    code is tried.  A reading is kept when its arrows, applied to the FlowER
    reactant, give the FlowER product exactly, or else give the same net change
    once every atom is replaced by its symmetry class in the reactant
    (:func:`delta_units`).  The second case arises because FlowER's atom map was
    made by a different mapper than the curator's, and where a reactant holds
    equivalent atoms, such as two copies of one molecule, the two maps may pick
    different copies of the same atom.

    Parameters
    ----------
    entry : tuple of str
        ``(database, mapped reactants, arrow code)``, the database being
        ``"pmechdb"`` or ``"rmechdb"``.
    reactant : str
        The FlowER mapped reactant.
    reactant_be, product_be : np.ndarray
        The FlowER matrices of the step.
    max_matches : int
        Cap on the substructure matches tried.

    Returns
    -------
    tuple
        ``(arrows, reason)``: the arrows over FlowER indices and ``"kept"``, or
        None and why the entry was dropped.  An entry is dropped when its SMILES
        does not parse (a few RMechDB entries carry valences RDKit rejects), when
        its code names an atom its SMILES does not map, when its molecules do not
        occur in the FlowER reactant, or when no match and no reading of the code
        turns the FlowER reactant into the FlowER product.
    """
    database, smiles, code = entry
    fragments = [f for f in smiles.split(".") if ":" in f]
    query = Chem.MolFromSmiles(".".join(fragments), _PARSER)
    if query is None:
        return None, "database SMILES does not parse"
    target = Chem.MolFromSmiles(reactant, _PARSER)
    read = {"pmechdb": pmechdb_readings, "rmechdb": rmechdb_readings}[database]
    mapped = [(a.GetIdx(), a.GetAtomMapNum()) for a in query.GetAtoms() if a.GetAtomMapNum()]
    if not {int(x) for x in re.findall(r"\d+", code)} <= {m for _, m in mapped}:
        return None, "code names an unmapped atom"
    matches = target.GetSubstructMatches(query, uniquify=False, maxMatches=max_matches)
    readings = [arrows for match in matches
                for arrows in read(code, {m: target.GetAtomWithIdx(match[q]).GetAtomMapNum() - 1 for q, m in mapped})
                if arrows]
    exact = [a for a in readings if np.array_equal(apply_arrows(reactant_be, a), product_be)]
    classes = symmetry_classes(reactant)
    wanted = delta_units(reactant_be, product_be, classes)
    symmetric = [a for a in readings if not exact and delta_units(reactant_be, apply_arrows(reactant_be, a), classes) == wanted]
    kept = exact + symmetric
    return ((kept[0], "kept") if kept else
            (None, "no substructure match" if not matches else "no reading gives the FlowER product"))


# ---------------------------------------------------------------------------
# Drawing molecules and trajectories
# ---------------------------------------------------------------------------

#: Node style of each element, as the paper's appendix colours them.
ATOM_STYLES = {"C": "Catom", "O": "Oatom", "N": "Natom", "H": "Hatom",
               "F": "Xatom", "Cl": "Xatom", "Br": "Xatom", "I": "Xatom"}
_TABLE = Chem.GetPeriodicTable()
#: Centimetres per unit of RDKit's depiction, whose bonds are 1.5 units long.
DRAW_SCALE = 0.82
#: Distance of a lone-pair dot from its atom's centre.
LP_RADIUS = 0.50
#: Radius in cm of a heavy atom's circle and of a hydrogen's, as :data:`PAPER_TIKZ` draws them.
ATOM_RADIUS = (0.32, 0.26)
#: Bends tried for an arrow, in degrees, the gentler first.
ARROW_BENDS = (35, -35, 50, -50, 20, -20, 65, -65, 80, -80)
#: Room in cm an arrow keeps outside every atom circle when it can.
ARROW_CLEARANCE = 0.12
#: How far in cm a row of drawn states reaches below its origin, the captions included.
ROW_DEPTH = 1.1


def formal_charge(symbol: str, matrix: np.ndarray, i: int) -> int:
    """Formal charge of atom ``i``: valence minus lone electrons minus bonding pairs."""
    return int(round(_TABLE.GetNOuterElecs(symbol) - matrix[i, i] - (matrix[i].sum() - matrix[i, i])))


def atom_label(symbol: str, i: int, charge: int) -> str:
    """Node text of an atom: its element, its map number and its charge."""
    sign = "+" if charge > 0 else "-"
    sup = "" if charge == 0 else (sign if abs(charge) == 1 else f"{abs(charge)}{sign}")
    return f"{symbol}$_{{{i + 1}}}^{{{sup}}}$"


class Scene:
    """The part of a molecule a drawing shows, laid out once for every state.

    The atoms shown are the reaction centre (every atom whose matrix row changes
    in any state, and any atom named in ``focus``) and its neighbours in any
    state.  Bonds to atoms beyond them are drawn as short grey stubs.  The layout
    is RDKit's depiction of the union of the bonds of all states, so that an atom
    keeps its place while its bonds change, and a bond that forms joins atoms
    already drawn near each other.

    Parameters
    ----------
    atom_ids : np.ndarray
        Element indices.
    states : list of np.ndarray
        Matrices of the states that will be drawn.
    focus : set of int
        Further atoms to show.
    max_atoms : int
        Cap on the atoms shown; hydrogens of the outer shell go first.
    """

    def __init__(self, atom_ids: np.ndarray, states: list[np.ndarray], focus: set[int] = frozenset(),
                 max_atoms: int = 20):
        self.symbols = [ELEM_LIST[int(z)] for z in atom_ids]
        union = np.any([s - np.diag(np.diagonal(s)) > 0 for s in states], axis=0)
        core = set(focus) | {i for s in states[1:] for i in changed_atoms(states[0], s)}
        shell = {j for i in core for j in np.nonzero(union[i])[0].tolist()} - core
        heavy = sorted(j for j in shell if self.symbols[j] != "H")
        light = sorted(j for j in shell if self.symbols[j] == "H")
        self.atoms = sorted(core) + (heavy + light)[: max(0, max_atoms - len(core))]
        shown = set(self.atoms)
        self.bonds = [(i, j) for i in self.atoms for j in self.atoms if i < j and union[i, j]]
        stubs = [(i, j) for i in self.atoms for j in np.nonzero(union[i])[0].tolist() if j not in shown]
        mol = Chem.RWMol()
        slot = {i: mol.AddAtom(Chem.Atom(self.symbols[i])) for i in self.atoms}
        for i, j in self.bonds:
            mol.AddBond(slot[i], slot[j], Chem.BondType.SINGLE)
        ends = []
        for i, _ in stubs:
            ends.append(mol.AddAtom(Chem.Atom(0)))
            mol.AddBond(slot[i], ends[-1], Chem.BondType.SINGLE)
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
        rdDepictor.Compute2DCoords(mol)
        xy = mol.GetConformer().GetPositions()[:, :2] * DRAW_SCALE
        xy -= xy.min(0)
        self.width, self.height = (float(v) for v in xy.max(0))
        self.pos = {i: tuple(float(v) for v in xy[slot[i]]) for i in self.atoms}
        self.stubs = [(i, tuple(float(v) for v in xy[slot[i]] + 0.45 * (xy[e] - xy[slot[i]])))
                      for (i, _), e in zip(stubs, ends)]
        #: Offset and lone-pair directions of every state drawn, by node prefix,
        #: which the arrows drawn on that state are routed around.
        self.origin: dict[str, np.ndarray] = {}
        self.pairs: dict[str, dict[int, list[float]]] = {}

    def _free_angles(self, i: int, matrix: np.ndarray, count: int) -> list[float]:
        """Directions around atom ``i`` furthest from its bonds, for its lone pairs."""
        x, y = self.pos[i]
        taken = [math.degrees(math.atan2(self.pos[j][1] - y, self.pos[j][0] - x))
                 for j in self.atoms if j != i and matrix[i, j] > 0]
        taken += [math.degrees(math.atan2(sy - y, sx - x)) for a, (sx, sy) in self.stubs if a == i]
        chosen = []
        for _ in range(count):
            best = max(range(0, 360, 15), key=lambda ang: min(
                [180.0] + [abs((ang - t + 180) % 360 - 180) for t in taken + chosen]))
            chosen.append(float(best))
        return chosen

    def draw(self, name: str, matrix: np.ndarray, previous: np.ndarray | None = None,
             shift: tuple[float, float] = (0.0, 0.0)) -> str:
        """TikZ of one state, its changes against ``previous`` drawn in the paper's orange.

        Parameters
        ----------
        name : str
            Prefix of the node names, ``name-i`` for atom ``i``.
        matrix : np.ndarray
            The state.
        previous : np.ndarray, optional
            The state before, against which changed bonds and atoms are marked.
        shift : tuple of float
            Offset of the drawing.

        Returns
        -------
        str
            TikZ commands.
        """
        before = matrix if previous is None else previous
        dx, dy = shift
        self.origin[name] = np.array(shift)
        self.pairs[name] = {}
        lines = [rf"\coordinate ({name}-{i}) at ({x + dx:.3f},{y + dy:.3f});" for i, (x, y) in self.pos.items()]
        for i, (sx, sy) in self.stubs:
            lines.append(rf"\draw[bnd,muted!45] ({name}-{i}) -- ({sx + dx:.3f},{sy + dy:.3f});")
        for i, j in self.bonds:
            order, was = int(round(matrix[i, j])), int(round(before[i, j]))
            tint = ",nogo" if order != was else ""
            style = {1: "bnd", 2: "bnd,double,double distance=1.4pt", 3: "bnd,double,double distance=2.4pt"}
            if order == 0 and was > 0:
                lines.append(rf"\draw[nogo!70,densely dotted,line width=0.9pt] ({name}-{i}) -- ({name}-{j});")
            if order > 0:
                lines.append(rf"\draw[{style[min(order, 3)]}{tint}] ({name}-{i}) -- ({name}-{j});")
            if order == 3:
                lines.append(rf"\draw[bnd{tint}] ({name}-{i}) -- ({name}-{j});")
        for i in self.atoms:
            symbol = self.symbols[i]
            moved = not np.array_equal(matrix[i], before[i])
            style = ATOM_STYLES.get(symbol, "atom") + (",draw=nogo" if moved else "")
            label = atom_label(symbol, i, formal_charge(symbol, matrix, i))
            lines.append(rf"\node[{style}] ({name}-{i}a) at ({name}-{i}) {{{label}}};")
            lone = int(round(matrix[i, i]))
            angles = self._free_angles(i, matrix, lone // 2 + lone % 2)
            self.pairs[name][i] = angles[: lone // 2]
            if lone // 2:
                lines.append(rf"\lp{{{name}-{i}}}{{{','.join(f'{a:.0f}' for a in angles[: lone // 2])}}}{{{LP_RADIUS}}}")
            if lone % 2:
                lines.append(rf"\node[el] at ($({name}-{i})+({angles[-1]:.0f}:{LP_RADIUS})$) {{}};")
        return "\n".join(lines)

    def _clearance(self, name: str, curve: tuple) -> float:
        """How far a curve stays outside every atom circle of a drawn state, in cm."""
        points = np.array([_bezier(*curve, t) for t in np.linspace(0.12, 0.88, 20)])
        centres = np.array([self.pos[i] for i in self.atoms]) + self.origin[name]
        radii = np.array([ATOM_RADIUS[self.symbols[i] == "H"] for i in self.atoms])
        return float((np.linalg.norm(points[:, None] - centres[None], axis=-1) - radii).min())

    def _route(self, name: str, start: np.ndarray, end: np.ndarray) -> tuple[tuple, float]:
        """The curve from ``start`` to ``end``, bent as little as keeps it off the atoms."""
        curves = [(start, *_bend_controls(start, end, bend), end) for bend in ARROW_BENDS]
        clear = [self._clearance(name, curve) for curve in curves]
        best = next((k for k, c in enumerate(clear) if c >= ARROW_CLEARANCE), int(np.argmax(clear)))
        return curves[best], clear[best]

    def arrow(self, name: str, arrow: tuple, style: str = "pairarrow", label: str = "") -> str:
        """TikZ of one chemist arrow drawn on the state ``name``, routed around the atoms.

        A lone-pair arrow leaves one of its atom's lone pairs and points at the
        atom it bonds to, a bond arrow leaves the middle of its bond, and a
        migration ends at the middle of the bond it forms.  Homolysis and
        colligation are drawn as two half-arrows.  Every end point has a mirror
        variant, and every curve is bent to one side or the other by a few angles;
        the variant and the bends that keep the arrow farthest outside the atom
        circles are drawn, the least bent first among those that clear them.

        Parameters
        ----------
        name : str
            Node prefix of the state, as given to :meth:`draw`.
        arrow : tuple
            A chemist arrow, see :data:`LB`.
        style : str
            TikZ style of the arrow.
        label : str
            Text set at the middle of the arrow, such as a probability.

        Returns
        -------
        str
            TikZ commands.
        """
        kind, *atoms = arrow
        p = {a: np.array(self.pos[a]) + self.origin[name] for a in atoms}
        hook = style.replace("pairarrow", "hook")
        mid = lambda a, b: (p[a] + p[b]) / 2
        near = lambda a, b, frac, angle: p[a] + frac * _rotate(p[b] - p[a], angle)
        pair = lambda i, j: [p[i] + LP_RADIUS * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
                             for a in self.pairs[name].get(i, [])] or [near(i, j, 0.36, s) for s in (35, -35)]
        variants = {
            LB: lambda i, j: [[(style, s, near(j, i, 0.40, e))] for s in pair(i, j) for e in (-30, 30)],
            BA: lambda i, b: [[(style, mid(i, b), near(b, i, 0.42, s))] for s in (150, -150)],
            BB: lambda i, b, k: [[(style, mid(i, b), mid(b, k))]],
            HO: lambda i, j: [[(hook, mid(i, j), near(i, j, 0.40, s)), (hook, mid(i, j), near(j, i, 0.40, -s))]
                              for s in (40, -40)],
            CO: lambda i, j: [[(hook, near(i, j, 0.40, s), mid(i, j)), (hook, near(j, i, 0.40, -s), mid(i, j))]
                              for s in (40, -40)],
        }[kind](*atoms)
        routed = [[(s, *self._route(name, a, b)) for s, a, b in segments] for segments in variants]
        score = [min(c for _, _, c in segments) for segments in routed]
        chosen = routed[next((k for k, c in enumerate(score) if c >= ARROW_CLEARANCE), int(np.argmax(score)))]
        lines = [rf"\draw[{s}] ({a[0]:.3f},{a[1]:.3f}) .. controls ({b[0]:.3f},{b[1]:.3f}) and "
                 rf"({c[0]:.3f},{c[1]:.3f}) .. ({d[0]:.3f},{d[1]:.3f});" for s, (a, b, c, d), _ in chosen]
        middle = _bezier(*chosen[0][1], 0.5)
        text = (rf"\node[font=\tiny,fill=white,inner sep=0.6pt] at ({middle[0]:.3f},{middle[1]:.3f}) {{{label}}};"
                if label else "")
        return "\n".join(lines) + text


def _rotate(v: np.ndarray, angle: float) -> np.ndarray:
    """``v`` turned by ``angle`` degrees counter-clockwise."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _bend_controls(start: np.ndarray, end: np.ndarray, bend: float) -> tuple[np.ndarray, np.ndarray]:
    """The control points TikZ's ``bend left=bend`` gives a curve from ``start`` to ``end``."""
    reach = 0.3915 * (end - start)
    return start + _rotate(reach, bend), end - _rotate(reach, -bend)


def _bezier(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, t: float) -> np.ndarray:
    """The point at parameter ``t`` of the cubic Bezier curve with control points ``a`` to ``d``."""
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d


def atom_name(symbols: list[str], i: int) -> str:
    """An atom as the paper names it in text, element with map number."""
    return rf"\mathrm{{{symbols[i]}}}_{{{i + 1}}}"


def move_label(symbols: list[str], move: tuple) -> str:
    """The label of a move arrow: its type over its two atoms."""
    kind, i, j = move
    return rf"{MOVE_NAMES[kind]}\\$({atom_name(symbols, i)},{atom_name(symbols, j)})$"


def trajectory_tikz(scene: Scene, states: list[np.ndarray], moves: list[tuple], captions: list[str],
                    gap: float = 2.4, prefix: str = "s") -> tuple[str, float]:
    """TikZ of a move sequence in one row, one state per panel, the moves as labelled arrows.

    Every panel is drawn at the one scale of :data:`DRAW_SCALE`.

    Parameters
    ----------
    scene : Scene
        Layout shared by the states.
    states : list of np.ndarray
        The states, the reactant first.
    moves : list of (kind, i, j)
        The move between each consecutive pair of states.
    captions : list of str
        Text under each state.
    gap : float
        Horizontal room between panels, where the move arrows go.
    prefix : str
        Node prefix of the states.

    Returns
    -------
    tuple
        The TikZ commands, which reach ``scene.height`` above the origin and
        :data:`ROW_DEPTH` below it, and how wide they are.
    """
    step, middle = scene.width + gap, scene.height / 2
    lines = []
    for k, state in enumerate(states):
        x = k * step
        lines.append(scene.draw(f"{prefix}{k}", state, states[k - 1] if k else None, (x, 0.0)))
        lines.append(rf"\node[font=\scriptsize,anchor=north] at ({x + scene.width / 2:.3f},-0.7) {{{captions[k]}}};")
        lines += [rf"\draw[mv] ({x - gap + 0.35:.3f},{middle:.3f}) -- ({x - 0.35:.3f},{middle:.3f});",
                  rf"\node[font=\tiny,anchor=south,align=center] at ({x - gap / 2:.3f},{middle + 0.1:.3f}) "
                  rf"{{{move_label(scene.symbols, moves[k - 1])}}};"] if k else []
    return "\n".join(lines), len(states) * step - gap


def stacked_rows(rows: list[tuple[str, str, float]], spacing: float = 0.6) -> str:
    """A ``tikzpicture`` of drawn rows, one above the next, each labelled at its left.

    Parameters
    ----------
    rows : list of (str, str, float)
        The label of each row, its TikZ commands, which reach :data:`ROW_DEPTH`
        below the origin, and how high they reach above it.
    spacing : float
        Vertical room between consecutive rows.
    """
    blocks, cursor = [], 0.0
    for label, tikz, height in rows:
        y = cursor - height
        blocks.append(rf"\begin{{scope}}[shift={{(0,{y:.3f})}}]"
                      rf"\node[pcap,anchor=east] at (-0.5,{height / 2:.3f}) {{{label}}};" + tikz + r"\end{scope}")
        cursor = y - ROW_DEPTH - spacing
    return r"\begin{tikzpicture}[font=\small]" + "".join(blocks) + r"\end{tikzpicture}"


def save_drawing(path: Path, picture: str, caption: str) -> None:
    """Compile a captioned drawing to ``path.pdf`` and write its TikZ beside it and into the paper.

    The paper inputs the drawing under its own caption, so the same TikZ goes to
    :data:`PAPER_FIGS`.  A drawing of a variant of Arrow Flow Matching
    (:data:`VARIANT`) stays in the experiment's folder, since the paper draws the
    model of its table.

    Parameters
    ----------
    path : Path
        Output path without extension, inside the experiment's folder.
    picture : str
        The ``tikzpicture``.
    caption : str
        What the reader should see in it, set below the compiled drawing.
    """
    path.with_suffix(".tikz").write_text(picture + "\n")
    if not VARIANT:
        (PAPER_FIGS / f"{path.name}.tikz").write_text(picture + "\n")
        print(f"Saved {PAPER_FIGS / path.name}.tikz")
    save_figure(path, picture, caption)


# ---------------------------------------------------------------------------
# Tables of the rebuttal
# ---------------------------------------------------------------------------

def markdown(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table with one header row, every cell given as text."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


def save_markdown(name: str, filename: str, text: str) -> None:
    """Write the Markdown tables of experiment ``name`` into its output folder."""
    (output_dir(name) / filename).write_text(text)


def candidate_flags(task: tuple[str, list[str]]) -> list[tuple[bool, bool, bool, bool]]:
    """Validity and electron, heavy-atom and proton conservation of a step's candidates.

    The flags are those of the paper's metrics (:func:`utils.compute_metrics`), each
    candidate checked against the step's reactant, and an empty candidate fails all four.

    Parameters
    ----------
    task : tuple
        ``(reactant, candidates)``: the reactant SMILES and the candidate SMILES,
        atom-mapped or not.
    """
    reactant, candidates = task
    source = composition(reactant)
    return [_flags(source, composition(c) if c else None) for c in candidates]


#: The largest shell of hydrogen and of the second period, in electrons.
SHELL = {"H": 2, "B": 8, "C": 8, "N": 8, "O": 8, "F": 8}


#: The module each model calls once per state it evaluates, the encoder of the flow and graph models and the output
#: layer of the decoder of the sequence models, which runs once per generated token.
STEP_MODULES = {"molecular_transformer": "decoder.out", "graph2smiles": "decoder.out", "mecht5": "model.lm_head",
                "mechllama": "model.lm_head"}


def count_rows(network, model: str) -> list[int]:
    """A counter of the states a model evaluates and of its calls.

    A forward pre-hook on the module of :data:`STEP_MODULES` that the model calls
    once per state, the encoder by default, adds the rows of every call, so the
    count is the number of network evaluations whatever the sampler.  The calls
    are the rounds the sampler runs one after another.

    Parameters
    ----------
    network : torch.nn.Module
        The loaded model.
    model : str
        Its key, whose family selects the module.

    Returns
    -------
    list of int
        ``[rows, calls]``, updated in place by the hook.
    """
    counter = [0, 0]

    def hook(module, args):
        counter[0] += args[0].shape[0]
        counter[1] += 1

    network.get_submodule(STEP_MODULES.get(family(model), "encoder")).register_forward_pre_hook(hook)
    return counter


def lewis_table() -> np.ndarray:
    """The table of local states restricted to those whose shell the Lewis rules allow.

    A local state of ``d`` lone-pair electrons and ``b`` bonding pairs fills a shell
    of ``d + 2b`` electrons, which :data:`SHELL` caps for hydrogen and the second
    period.
    """
    table = local_table().copy()
    shell = np.arange(table.shape[1])[:, None] + 2 * np.arange(table.shape[2])[None, :]
    for z, symbol in enumerate(ELEM_LIST):
        table[z] &= shell <= SHELL.get(symbol, shell.max())
    return table
