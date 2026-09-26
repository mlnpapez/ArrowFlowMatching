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
configs/                   Hydra configs. model/common.yaml holds the shared optimiser settings.
scripts/utils.py           Cluster settings, the width ladder, model styles, LaTeX helpers, and everything the experiments share.
scripts/experiment_table.py  The repeated-runs study behind the headline table, and the table.
scripts/experiment_sizes.py  The five-width sweep of every model, and its figures.
scripts/experiment_*.py    One analysis experiment each (dump, chemist arrows, fine-tuning, I1 to I7, G4, G8), see below.
environment.yml            The pinned software environment, named basic.
```

## Setup

You need a Linux machine with SLURM, NVIDIA GPUs with a driver for CUDA 12.8 (driver 570 or newer), conda, and a TeX Live installation. The steps below are done once.

**1. Get the code.**

```bash
git clone https://github.com/mlnpapez/ArrowFlowMatching.git
cd ArrowFlowMatching
```

**2. Make conda and pdflatex available in your shell.** On our cluster both come as modules. Elsewhere, install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) and TeX Live, or load your cluster's equivalents.

```bash
module load Anaconda3/2024.02-1 texlive/20210324-GCC-10.3.0
```

The plots need the TeX packages `pgfplots`, `booktabs`, `xcolor` and `standalone`, which a standard TeX Live includes.

**3. Create the environment.** This installs the exact versions every result was produced with (Python 3.12, PyTorch 2.10.0 for CUDA 12.8, Lightning 2.6.0, Hydra 1.3.2, RDKit 2024.3.5, and the rest of `environment.yml`). It downloads a few gigabytes.

```bash
conda env create -f environment.yml      # creates the environment "basic"
```

If you already have an environment called `basic`, remove it first with `conda env remove -n basic`, or run `conda env update -n basic -f environment.yml`.

**4. Add the data.** The models are trained on the mechanistic dataset released with FlowER

> J. F. Joung, M. H. Fong, N. Casetti, J. P. Liles, N. S. Dassanayake, C. W. Coley. *Electron flow matching for generative reaction mechanism prediction.* Nature 645(8079):115–123, 2025. [doi:10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9), preprint [arXiv:2502.12979](https://arxiv.org/abs/2502.12979).

Put its three splits here, under exactly these names.

```
data/flower_new_dataset/train.txt     1,933,750 steps
data/flower_new_dataset/val.txt          21,723 steps
data/flower_new_dataset/test.txt        218,997 steps
```

Each line is an atom-mapped `reactants>>products` step followed by `|` and a pathway tag.

**5. Tell the scripts about your cluster.** Every job this repository submits is generated in `scripts/utils.py`, and the settings at its top are the only cluster-specific values in the code. Open it and replace the partition names and walltimes with the ones your cluster offers.

```python
ENV = "basic"
TRAIN_A100 = ("amdgpuextralong", "6-00:00:00")   # training of the lighter models, needs days
TRAIN_H200 = ("h200extralong", "20-00:00:00")    # training of the heavier models, needs a GPU with ~140 GB
EVAL = ("amdgpu", "23:00:00")                    # evaluation, one GPU for up to a day
PREP = ("amdlong", "2-00:00:00")                 # CPU, building the featurisation caches
PLOT = ("amdfast", "1:00:00")                    # CPU, compiling the figures and the table
```

`sinfo -o "%P %l"` lists the partitions of your cluster and their time limits. Nothing else in the code refers to a path, a partition or an install location. The repository can live in any directory.

## Running

**Before submitting anything**, open a shell in the repository root and run

```bash
module load Anaconda3/2024.02-1 texlive/20210324-GCC-10.3.0   # or your equivalents from step 2
conda activate basic
export PYTHONPATH=.
```

That is all a job needs. Each job inherits this shell's `PATH`, activates `basic` by itself, and moves to the repository root, so it does not matter which directory you submit from. Job logs go to `outputs/logs/`, or to `outputs/experiment_table/logs/` for the headline table, and these folders are created on submission.

Do not run training, evaluation or plotting on a login node. Either submit them as below or open an interactive compute node first.

```bash
srun -p <cpu partition> --cpus-per-task=16 --mem=128000 --pty bash                              # CPU
srun -p <gpu partition> --cpus-per-task=16 --mem=128000 --gres=gpu:1 --mpi=none --pty bash      # GPU
```

### A first run

To check the installation, train Arrow Flow Matching for one epoch and evaluate it on an interactive GPU node, after the three lines above.

```bash
python train.py model=afm model_name=afm_try +model.max_epochs=1 \
    model.emb_dim=128 model.enc_filter_size=512
python eval.py model=afm model_name=afm_try model.decode=sample model.ranking=frequency \
    model.emb_dim=128 model.enc_filter_size=512
```

`train.py` writes `outputs/runs/<model_name>/checkpoints/{best,last}.ckpt`. An interrupted run resumes from `last.ckpt` when it is started again. `eval.py` writes `outputs/runs/<model_name>/metrics_<decode>_<ranking>.json`. It must be given the same width overrides as the training run, so that it builds the same architecture as the checkpoint.

The first run on a split also writes its RDKit featurisation to `data/flower_new_dataset/cache/`. For the training split this takes several hours and several gigabytes, and every later run reuses the file. The submission scripts below build all caches in one CPU job before any GPU job starts, so you can skip this first run if you prefer.

## The headline table over repeated runs

The comparison table in the paper uses one run per model at the smallest width, `nano`. `scripts/experiment_table.py` repeats that comparison with **5 training seeds × 5 evaluation seeds = 25 measurements per model**. It uses the same nine models, the same `nano` widths from `scripts/utils.py`, the same 100 epochs and the same protocol (sampling, ranked by frequency). Each table entry is the mean over the 25 measurements, with the sample standard deviation printed next to it.

One command submits everything, from a shell prepared as in [Running](#running). No checkpoint needs to exist beforehand.

```bash
python -m scripts.experiment_table
```

The dependency chain is

```
table_prep (CPU)                        builds or reuses the featurisation caches
 └─ <model>_nano_s{0..4}_train (GPU)    45 jobs, afterok on prep
     └─ <model>_nano_s{0..4}_eval (GPU) 45 jobs, afterok on their own training job,
                                         each running evaluation seeds 0..4 in turn
         └─ table_plot (CPU)            afterany on all 45 evaluation jobs,
                                         writes outputs/experiment_table/table.pdf
```

That is 92 jobs in total. For scale, one earlier Arrow Flow Matching run at `nano` took about 16 minutes per training epoch on an A100, and 26 hours for the whole job. One evaluation pass took about 1 h 45 min on an A100, so the five passes for one checkpoint take about 9 hours. Each model trains on the same queue as in the size sweep (`train_queue` in `scripts/experiment_sizes.py`).

Useful variations:

```bash
python -m scripts.experiment_table afm flower_discrete   # only some models
python -m scripts.experiment_table afm:3                 # one training seed, then its five evaluations
python -m scripts.experiment_table :3                    # training seed 3 of every model, then their five evaluations
python -m scripts.experiment_table afm:3 --eval-only     # the five evaluations of an existing checkpoint
python -m scripts.experiment_table --report-only       # redraw from whatever has finished (on a compute node)
squeue -u $USER -o "%.12i %.40j %.10T %.20E"         # jobs and their dependencies
```

The plotting job runs even when some jobs have failed. The *reps* column then shows how many measurements each row rests on, which should be 25 everywhere for a complete study. Check the logs in `outputs/experiment_table/logs/` and resubmit only what failed.

* If a **training** job died (walltime, preemption, out of memory), submit `model:seed`. It resumes from its `last.ckpt` and then runs the five evaluations. To start that seed from scratch instead, delete `outputs/experiment_table/runs/<model>_nano_s<seed>/` first.
* If only an **evaluation** job died, submit `model:seed --eval-only`. The checkpoint is not touched.

Each resubmission ends with its own plotting job. If other jobs are still running at that point, run `python -m scripts.experiment_table --report-only` once they are done.

Where the study writes:

```
outputs/experiment_table/runs/<model>_nano_s<t>/checkpoints/    one checkpoint per training seed
outputs/experiment_table/runs/<model>_nano_s<t>_e<e>/           metrics of one evaluation seed
outputs/experiment_table/logs/                                  every job's log
outputs/experiment_table/table.{pdf,tex}                        the table
```

Nothing under `outputs/runs/` (the size sweep) is read or overwritten.

## The size sweep and its figures

Every model is also trained at five widths (`nano < micro < mini < small < base`, about 1.2 M to 21 M parameters) and scored under four protocols.

```bash
python -m scripts.experiment_sizes                  # train and evaluate everything
python -m scripts.experiment_sizes afm:mini         # one model at one width
python -m scripts.experiment_sizes afm --eval-only  # rescore existing checkpoints under all protocols
python -m scripts.experiment_sizes --report-only    # redraw every figure (on a compute node)
python -m scripts.experiment_sizes --param-scan     # parameter count of every rung
```

The protocols are beam search ranked by score, beam search ranked by marginal probability, sampling ranked by score, and sampling ranked by frequency. The beam results are also scored against the branch-aware ground truth. Continuous FlowER cannot do beam search or rank by score, and Discrete FlowER cannot do beam search, so those panels are empty for them.

| figure | contents |
|---|---|
| `outputs/experiment_sizes/model_comparison_<size>.pdf` | Top-k curves and validity and conservation bars for every model at one width, one column per protocol |
| `outputs/experiment_sizes/params_vs_metrics_<regime>.pdf` | Every metric against the measured parameter count, one regime per file |
| `outputs/experiment_table/table.pdf` | The headline table over repeated runs |

## The interpretability experiments

`scripts/experiment_i1.py` to `scripts/experiment_i7.py` are the experiments I1 to I7 of the interpretability theme. Each reads the `nano` checkpoints in `outputs/runs/` and writes its figures, tables and pickled results to `outputs/experiment_<name>/`. Three shared inputs come first.

* `scripts/experiment_dump.py` predicts a fixed test subset with all nine models under the protocol of the paper's table (ten samples ranked by frequency): 20,000 random test steps and every step FlowER took from PMechDB and RMechDB. For Arrow Flow Matching it keeps every sampled trajectory with the entropy and the top moves of the head before each move. Its report checks the subset accuracy against the full-split metrics.
* `scripts/experiment_chemist_arrows.py` joins the FlowER `PM`, `RS` and `RC` steps with the arrow codes of the manually curated PMechDB steps in `data/pmechdb_elem/` (from the HuggingFace copy [`SchwallerGroup/pmechdb_elem`](https://huggingface.co/datasets/SchwallerGroup/pmechdb_elem)) and of RMechDB in `data/rmechdb_data/`. A step is kept only when the curator's arrows give the FlowER product's net change.
* `scripts/experiment_finetune.py` fine-tunes the three flow models on the curated `PM` training steps with one recipe, dumps the fine-tuned runs like the others, and tabulates their accuracy before and after. The chemist-arrow experiment I1 shows the fine-tuned runs as rows of their own.

Every experiment script runs in three regimes. Scripts are run as modules, so that `utils` names the repository's metrics module and `scripts.utils` the shared experiment code.

```bash
python -m scripts.experiment_dump                    # nine GPU jobs, then the report
python -m scripts.experiment_chemist_arrows          # one CPU job
python -m scripts.experiment_finetune                # three fine-tunings, their dumps, then the table
python -m scripts.experiment_i4 --after <dump job>   # submit, waiting on a job
python -m scripts.experiment_i4 --run                # compute and report (inside a job)
python -m scripts.experiment_i4 --report-only        # redraw from the stored results
```

| experiment | question | where it goes | GPU |
|---|---|---|---|
| I1 | Do the models' own mechanisms give the arrows a chemist draws? | main text (table), appendix (figure) | no |
| I2 | What does the model do when its first arrow is edited? | appendix | yes |
| I3 | Where along a trajectory is the model unsure? | appendix | no |
| I4 | Do the models' own arrows start at donors and end at acceptors? | not in the paper | no |
| I5 | Does Arrow Flow Matching stop when the reference path stops? | not in the paper | no |
| I6 | What kind of mistake does each model make? | not in the paper | no |
| I7 | The blinded material of a reading study with chemists | not in the paper | no |

I1 to I5 and I7 use only models whose own process can be read as curly arrows: Arrow Flow Matching (its moves), ELECTRO (its electron path) and Discrete and Continuous FlowER (their chain of states).

## Generalisation: the move-signature split (G8) and data efficiency (G4)

`scripts/experiment_g8.py` tests whether a model predicts steps whose combination of arrows never occurs in training. The move signature of a step is the multiset of its moves, each written as its type and the elements of its two atoms. A tenth of the signatures is held out in each decade of training frequency, and every training and validation step with a held-out signature is removed. A signature is held out only if each of its moves still occurs in a kept training signature, so the held-out steps are new combinations of known arrows. Each model retrained on the split is then fine-tuned on 1, 10 and 100 training steps of each held-out signature. `scripts/experiment_g4.py` trains the same models on 1% and 10% of the training split.

```bash
python -m scripts.experiment_g8                  # every missing stage of G8, for every model and seed
python -m scripts.experiment_g4                  # every missing stage of G4, for every model and seed
python -m scripts.experiment_g4 --report-only    # the paper's table and figure, and the G4 outputs (on a compute node)
python -m scripts.experiment_g8 --report-only    # the G8 outputs (on a compute node)
```

Both commands submit only the stages whose outputs are missing, so they can be run again after a failure. The splits are pairs of masks, `outputs/experiment_g8/split.npz` and `outputs/experiment_g4/train_<share>.npz`, that `train.py` reads through `+data.split=`, so the trainings reuse the featurisation caches of the full split. The four models whose process reads as curly arrows (ELECTRO, Continuous FlowER, Discrete FlowER and Arrow Flow Matching) are trained with three seeds. Discrete FlowER and Arrow Flow Matching share the recipe of `configs/model/afm.yaml` and differ only in the head. The runs go to `outputs/runs/<model>_nano_g8[_s<seed>][_k<examples>]/` and `outputs/runs/<model>_nano_g4_<share>[_s<seed>]/`. Every prediction records top-1, validity and the three conservation checks on a seen and a held-out part of the test split.

| output | contents |
|---|---|
| `paper/figs/shift_table.tex`, `paper/figs/shift.pdf` | The paper's table and figure of the generalisation question, averaged over the seeds |
| `paper/figs/g8_split.pdf`, `paper/figs/g8_split_table.tex` | Why the split is meaningful: signatures per frequency decade, moves per step, distance to training, reactant similarity, counts |
| `paper/figs/g8_table.tex` | Top-1, retention, validity and conservation of the full-data and the retrained models |
| `paper/figs/g8_fewshot.pdf` | Top-1 after fine-tuning on 1, 10 and 100 examples per held-out signature |
| `paper/figs/g4_table.tex` | Top-1, validity and conservation against the share of the training split |
| `outputs/experiment_g8/diagnosis_table.pdf` | What the flow models predict on held-out steps, and the likelihood Arrow Flow Matching gives the reference |

## Metrics

* **top-k** is step accuracy. A step counts as correct when the recorded product is among the first k ranked candidates. The data sometimes records different products for the same reactant, so no deterministic model can exceed 0.8840 at k = 1.
* **path@1** is the recursive roll-out. The model is fed its own top prediction until the pathway ends, on a seeded subsample of 3000 test pathways.
* **valid.**, **elec.**, **atom**, **prot.** give the fraction of candidates that parse as molecules and conserve valence electrons, heavy atoms and protons. Each is averaged over every candidate in the budget, with every step weighted equally.
* **score** is the geometric mean of top-1, path@1, validity and the mean of the three conservation checks. It is low whenever any one of these is low.

## Reproducibility

* Every run is seeded through `seed=` (see `utils.set_seed`). The training seed fixes the initial weights and the batch order. The evaluation seed fixes the sampled candidates and the subsample of 3000 pathways that the roll-out metric is measured on.
* Training and evaluation both use bf16 mixed precision on one GPU. The roll-out runs inside the same autocast, so step and pathway accuracy are measured at the same precision.
* GPU kernels are not bitwise deterministic. Two runs with the same seed agree closely but not exactly, which is one reason the headline table is reported over repeated runs.
