<p align="center">
  <img src="assets/graphical_abstract.svg" width="100%" alt="Arrow Flow Matching. One E2 elimination drawn as four curly arrows and as the bond-electron matrix they move. The electron count stays at 18 along the whole trajectory, and the chain may stop only at a valid molecule.">
</p>

# Arrow Flow Matching

This repository trains and evaluates models that predict the elementary steps of a chemical reaction mechanism. The central model, **Arrow Flow Matching** (`afm`), writes a step as a short chain of electron-pair moves, which are the curly arrows a chemist would draw. Each move changes three entries of the bond–electron matrix, and those changes always cancel in electrons. Conservation of electrons, heavy atoms and protons therefore follows from the algebra of the moves, and the model does not have to learn it. Stopping is allowed only when every atom sits in an enumerated table of valid local states, so every candidate the model emits is a valid molecule.

Eight baselines are trained and scored the same way, so the comparison is like for like.

| key | model |
|---|---|
| `molecular_transformer` | Molecular Transformer |
| `graph2smiles` | Graph2SMILES |
| `mecht5` | MechT5 |
| `mechllama` | MechLLaMa |
| `electro` | ELECTRO |
| `reactron` | Reactron |
| `reactron_faithful` | Reactron at its published width (size sweep only) |
| `flower` | Continuous FlowER |
| `flower_discrete` | Discrete FlowER |
| `afm` | **Arrow Flow Matching** |

## Contents

```
train.py, eval.py          Hydra entry points. One model, one run, one protocol.
data.py                    Dataset loading, bucketed batching and the on-disk featurisation cache.
chem.py                    Bond-electron matrices, RDKit reconstruction and validity checks.
utils.py                   Metrics, the composite score, pathway roll-out, seeding.
models/                    One file per model. afm.py holds Arrow Flow Matching.
models/local_table.npy     The table of valid per-atom states that gates the stop move (built on first use).
configs/                   Hydra configs. model/common.yaml holds the shared optimiser settings.
scripts/submit_table.py   The repeated-runs study behind the headline table (see below).
scripts/plot_table.py     Renders that study as outputs/table.pdf.
scripts/submit_sizes.py    The five-width sweep of every model.
scripts/plot_*.py          Figures of the sweep. scripts/replot.sh redraws all of them.
scripts/prep_caches.py     Builds the featurisation caches once, before any GPU job starts.
scripts/param_scan.py      Parameter counts used to pin the width ladder.
environment.yml            The pinned software environment.
```

## Environment

All results were produced with the versions pinned in `environment.yml`. The main ones are Python 3.12, PyTorch 2.10.0 built for CUDA 12.8, Lightning 2.6.0, Hydra 1.3.2 and RDKit 2024.3.5.

```bash
conda env create -f environment.yml
conda activate mechreact
export PYTHONPATH=.            # the scripts import each other as scripts.*
```

The figures and the table are compiled with `pdflatex`. They need the `pgfplots`, `booktabs`, `xcolor` and `standalone` packages, all of which ship with a standard TeX Live.

The job scripts on our cluster load the environment with

```bash
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic
```

On another machine, change these two lines in `HEADER` in `scripts/submit_sizes.py`. Every submitted job uses that one preamble.

### Reproducibility

* Every run is seeded through `seed=` (see `utils.set_seed`). The training seed fixes the initial weights and the batch order. The evaluation seed fixes the sampled candidates and the subsample of 3000 pathways that the roll-out metric is measured on.
* Training uses bf16 mixed precision on one GPU, and so does evaluation. The roll-out runs inside the same autocast, so step and pathway accuracy are measured at the same precision.
* GPU kernels are not bitwise deterministic. Two runs with the same seed agree closely but not exactly, which is one reason the headline table is reported over repeated runs.
* Never run training or evaluation on a login node. Use a compute node or submit through SLURM.

## Data

The models are trained on the mechanistic dataset released with FlowER

> J. F. Joung, M. H. Fong, N. Casetti, J. P. Liles, N. S. Dassanayake, C. W. Coley. *Electron flow matching for generative reaction mechanism prediction.* Nature 645(8079):115–123, 2025. [doi:10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9), preprint [arXiv:2502.12979](https://arxiv.org/abs/2502.12979).

Place its three splits here.

```
data/flower_new_dataset/train.txt     1,933,750 steps
data/flower_new_dataset/val.txt          21,723 steps
data/flower_new_dataset/test.txt        218,997 steps
```

Each line is an atom-mapped `reactants>>products` step followed by `|` and a pathway tag. The first time a model sees a split, the RDKit featurisation is written to `data/flower_new_dataset/cache/`. For the training split this takes several hours and several gigabytes per collate, and every later run reuses it. `scripts/prep_caches.py` builds all caches in one CPU job, so that jobs starting at the same time do not build the same file in parallel. `scripts/submit_table.py` submits this job for you.

## Quick start

A single run on a GPU node.

```bash
srun -p amdgpufast --cpus-per-task=16 --mem=128000 --gres=gpu:1 --mpi=none --pty bash

python train.py model=afm model_name=afm_try +model.max_epochs=1 \
    model.emb_dim=128 model.enc_filter_size=512
python eval.py  model=afm model_name=afm_try model.decode=sample model.ranking=frequency \
    model.emb_dim=128 model.enc_filter_size=512
```

`train.py` writes `outputs/runs/<model_name>/checkpoints/{best,last}.ckpt`. An interrupted run resumes from `last.ckpt` when it is started again. `eval.py` writes `outputs/runs/<model_name>/metrics_<decode>_<ranking>.json`. The evaluation must be given the same width overrides as the training run, so that it builds the same architecture as the checkpoint.

## The headline table over repeated runs

The comparison table in the paper uses one run per model at the smallest width, `nano`. `scripts/submit_table.py` repeats that comparison with **5 training seeds × 5 evaluation seeds = 25 measurements per model**. It uses the same nine models, the same `nano` widths from `scripts/submit_sizes.py`, the same 100 epochs and the same protocol (sampling, ranked by frequency). Each table entry is the mean over the 25 measurements, with the sample standard deviation printed next to it.

One command submits everything. Run it from the repository root, and no checkpoint needs to exist beforehand.

```bash
export PYTHONPATH=.
python scripts/submit_table.py
```

The dependency chain is

```
table_prep (CPU)                      builds or reuses the featurisation caches
 └─ <model>_nano_s{0..4}_train (GPU)   45 jobs, afterok on prep
     └─ <model>_nano_s{0..4}_eval      45 jobs, afterok on their own training job,
                                        each running evaluation seeds 0..4 in turn
         └─ table_plot (CPU)          afterany on all 45 evaluation jobs
                                        writes outputs/table.pdf
```

That is 92 jobs in total. For scale, one earlier Arrow Flow Matching run at `nano` took about 16 minutes per training epoch on an A100, and 26 hours for the whole job. One evaluation pass took about 1 h 45 min on an A100, so the five passes for one checkpoint take about 9 hours. The partitions are chosen by `partition_for` in `scripts/submit_sizes.py`, so each model trains on the same GPU type as in the size sweep.

Useful variations:

```bash
python scripts/submit_table.py afm flower_discrete   # only some models
python scripts/submit_table.py afm:3                 # one training seed, then its five evaluations
python scripts/submit_table.py :3                    # training seed 3 of every model, then their five evaluations
python scripts/submit_table.py afm:3 --eval-only     # the five evaluations of an existing checkpoint
python scripts/plot_table.py                          # redraw from whatever has finished
squeue -u $USER -o "%.12i %.40j %.10T %.20E"           # jobs and their dependencies
```

The plotting job runs even when some jobs have failed. The *reps* column then shows how many measurements each row rests on, which should be 25 everywhere for a complete study. Check the logs in `outputs/table/logs/` and resubmit only what failed.

* If a **training** job died (walltime, preemption, out of memory), submit `model:seed`. It resumes from its `last.ckpt` and then runs the five evaluations. To start that seed from scratch instead, delete `outputs/table/runs/<model>_nano_s<seed>/` first.
* If only an **evaluation** job died, submit `model:seed --eval-only`. The checkpoint is not touched.

Each resubmission ends with its own plotting job. If other jobs are still running at that point, run `python scripts/plot_table.py` once they are done.

Where the study writes:

```
outputs/table/runs/<model>_nano_s<t>/checkpoints/     one checkpoint per training seed
outputs/table/runs/<model>_nano_s<t>_e<e>/            metrics of one evaluation seed
outputs/table/logs/                                   every job's log
outputs/table.pdf, outputs/table.tex                 the table
```

Nothing under `outputs/runs/` (the size sweep) is read or overwritten.

## The size sweep and its figures

Every model is also trained at five widths (`nano < micro < mini < small < base`, about 1.2 M to 21 M parameters) and scored under four protocols.

```bash
python scripts/submit_sizes.py                 # train and evaluate everything
python scripts/submit_sizes.py afm:mini        # one model at one width
python scripts/submit_sizes.py afm --eval-only # rescore existing checkpoints under all protocols
sbatch scripts/replot.sh                       # redraw every figure in outputs/
```

The protocols are beam search ranked by score, beam search ranked by marginal probability, sampling ranked by score, and sampling ranked by frequency. The beam results are also scored against the branch-aware ground truth. Continuous FlowER cannot do beam search or rank by score, and Discrete FlowER cannot do beam search, so those panels are empty for them.

| figure | contents |
|---|---|
| `outputs/model_comparison_<size>.pdf` | Top-k curves and validity and conservation bars for every model at one width, one column per protocol |
| `outputs/params_vs_metrics_<regime>.pdf` | Every metric against the measured parameter count, one regime per file |
| `outputs/table.pdf` | The headline table over repeated runs |

## Metrics

* **top-k** is step accuracy. A step counts as correct when the recorded product is among the first k ranked candidates. The data sometimes records different products for the same reactant, so no deterministic model can exceed 0.8840 at k = 1.
* **path@1** is the recursive roll-out. The model is fed its own top prediction until the pathway ends, on a seeded subsample of 3000 test pathways.
* **valid.**, **elec.**, **atom**, **prot.** give the fraction of candidates that parse as molecules and conserve valence electrons, heavy atoms and protons. Each is averaged over every candidate in the budget, with every step weighted equally.
* **score** is the geometric mean of top-1, path@1, validity and the mean of the three conservation checks. It is low whenever any one of these is low.
