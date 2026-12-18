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
scripts/dump.py            Shared input: the predictions every analysis experiment reads.
scripts/chemist_arrows.py  Shared input: the test steps whose arrows a chemist drew.
scripts/extra_runs.py      Shared input: the random-order and short-step checkpoints the tables need.
scripts/experiment_N.py    One experiment per figure or table of the paper, numbered in the order the paper
                           presents them; the table below maps each to what it writes.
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

That is all a job needs. Each job inherits this shell's `PATH`, activates `basic` by itself, and moves to the repository root, so it does not matter which directory you submit from. Job logs go to `outputs/logs/`, or to `outputs/experiment_1/logs/` for the headline table, and these folders are created on submission.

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

The comparison table in the paper uses one run per model at the smallest width, `nano`. `scripts/experiment_1.py` repeats that comparison with **5 training seeds × 5 evaluation seeds = 25 measurements per model**. It uses the same nine models, the same `nano` widths from `scripts/utils.py`, the same 100 epochs and the same protocol (sampling, ranked by frequency). Each table entry is the mean over the 25 measurements, with the sample standard deviation printed next to it.

One command submits everything, from a shell prepared as in [Running](#running). No checkpoint needs to exist beforehand.

```bash
python -m scripts.experiment_1
```

The dependency chain is

```
table_prep (CPU)                        builds or reuses the featurisation caches
 └─ <model>_nano_s{0..4}_train (GPU)    45 jobs, afterok on prep
     └─ <model>_nano_s{0..4}_eval (GPU) 45 jobs, afterok on their own training job,
                                         each running evaluation seeds 0..4 in turn
         └─ table_plot (CPU)            afterany on all 45 evaluation jobs,
                                         writes outputs/experiment_1/table.pdf
```

That is 92 jobs in total. For scale, one earlier Arrow Flow Matching run at `nano` took about 16 minutes per training epoch on an A100, and 26 hours for the whole job. One evaluation pass took about 1 h 45 min on an A100, so the five passes for one checkpoint take about 9 hours. Each model trains on the same queue as in the size sweep (`train_queue` in `scripts/experiment_2.py`).

Useful variations:

```bash
python -m scripts.experiment_1 afm flower_discrete   # only some models
python -m scripts.experiment_1 afm:3                 # one training seed, then its five evaluations
python -m scripts.experiment_1 :3                    # training seed 3 of every model, then their five evaluations
python -m scripts.experiment_1 afm:3 --eval-only     # the five evaluations of an existing checkpoint
python -m scripts.experiment_1 --report-only       # redraw from whatever has finished (on a compute node)
squeue -u $USER -o "%.12i %.40j %.10T %.20E"         # jobs and their dependencies
```

The plotting job runs even when some jobs have failed. The *reps* column then shows how many measurements each row rests on, which should be 25 everywhere for a complete study. Check the logs in `outputs/experiment_1/logs/` and resubmit only what failed.

* If a **training** job died (walltime, preemption, out of memory), submit `model:seed`. It resumes from its `last.ckpt` and then runs the five evaluations. To start that seed from scratch instead, delete `outputs/experiment_1/runs/<model>_nano_s<seed>/` first.
* If only an **evaluation** job died, submit `model:seed --eval-only`. The checkpoint is not touched.

Each resubmission ends with its own plotting job. If other jobs are still running at that point, run `python -m scripts.experiment_1 --report-only` once they are done.

Where the study writes:

```
outputs/experiment_1/runs/<model>_nano_s<t>/checkpoints/    one checkpoint per training seed
outputs/experiment_1/runs/<model>_nano_s<t>_e<e>/           metrics of one evaluation seed
outputs/experiment_1/logs/                                  every job's log
outputs/experiment_1/table.{pdf,tex}                        the table
```

Nothing under `outputs/runs/` (the size sweep) is read or overwritten.

## The size sweep and its figures

Every model is also trained at five widths (`nano < micro < mini < small < base`, about 1.2 M to 21 M parameters) and scored under four protocols.

```bash
python -m scripts.experiment_2                  # train and evaluate everything
python -m scripts.experiment_2 afm:mini         # one model at one width
python -m scripts.experiment_2 afm --eval-only  # rescore existing checkpoints under all protocols
python -m scripts.experiment_2 --report-only    # redraw every figure (on a compute node)
python -m scripts.experiment_2 --param-scan     # parameter count of every rung
```

The protocols are beam search ranked by score, beam search ranked by marginal probability, sampling ranked by score, and sampling ranked by frequency. The beam results are also scored against the branch-aware ground truth. Continuous FlowER cannot do beam search or rank by score, and Discrete FlowER cannot do beam search, so those panels are empty for them.

| figure | contents |
|---|---|
| `outputs/experiment_2/model_comparison_<size>.pdf` | Top-k curves and validity and conservation bars for every model at one width, one column per protocol |
| `outputs/experiment_2/params_vs_metrics_<regime>.pdf` | Every metric against the measured parameter count, one regime per file |
| `outputs/experiment_1/table.pdf` | The headline table over repeated runs |

## Every figure and table of the paper, and the script that writes it

`scripts/` holds one script per experiment, numbered in the order the paper presents the results, and three shared inputs that several experiments read. Each script's docstring names what it writes, by the number the paper gives it. The numbers below are those of `paper/main.pdf`, so they have to be checked against the PDF whenever a table or figure is added to the paper.

| paper | output file | script |
|---|---|---|
| Table 2, the nine models at the smallest width | `outputs/experiment_1/table.pdf` | `experiment_1`, its two cost columns from `experiment_9` |
| Table 3, the mechanism read as curly arrows | `outputs/experiment_3/arrow_seeds.pdf`, its decomposed rows in `outputs/experiment_3/decomposed.md` | `experiment_3` |
| Table 4, the three shifts | `paper/figs/shift_table.tex` | `experiment_6` |
| Table 5, uses of the mechanism | collected from the tables below | `experiment_10`, `experiment_11`, `experiment_12`, `experiment_13` |
| Table 14, the recursive pathway search | `outputs/experiment_13/tables.md` | `experiment_13` |
| Table 15, counts of the move-signature split | `paper/figs/g8_split_table.tex` | `experiment_5` |
| Table 16, the models retrained on that split | `paper/figs/g8_table.tex` | `experiment_5` |
| Table 17, arrows along the flow of electrons | `outputs/experiment_3/flow.md` | `experiment_3` |
| Table 18, accuracy before and after fine-tuning | `outputs/experiment_4/finetune_accuracy.pdf` | `experiment_4` |
| Table 19, the filter in distribution | `outputs/experiment_9/tables.md` | `experiment_9` |
| Table 20, equal evaluations per step | `outputs/experiment_9/tables.md` | `experiment_9` |
| Table 21, one recorded arrow fixed | `outputs/experiment_10/tables.md` | `experiment_10` |
| Table 22, forced arrows to a new product | `outputs/experiment_10/tables.md` | `experiment_10` |
| Table 23, alternative products and the doubtful arrow | `outputs/experiment_11/tables.md` | `experiment_11` |
| Table 24, an unseen combination of arrows | `outputs/experiment_12/tables.md` | `experiment_12` |
| Table 25, one order against random orders | `outputs/experiment_9/tables.md` | `experiment_9` |
| Table 26, the intermediate states | `outputs/experiment_14/tables.md` | `experiment_14` |
| Table 27, validity under a second checker | `outputs/experiment_15/tables.md` | `experiment_15` |
| Table 28, every candidate on the test split | `outputs/experiment_15/tables.md` | `experiment_15` |
| Table 29, the composite score under other definitions | `outputs/experiment_15/tables.md` | `experiment_15` |
| Table 30, chains by the probability of their endpoint | `outputs/experiment_9/tables.md` | `experiment_9` |
| Table 31 and Table 32, the unit-increment alphabet | `outputs/experiment_16/tables.md` | `experiment_16` |
| Table 33, Table 2 with its spread | `outputs/experiment_1/table.pdf` | `experiment_1` |
| Table 34, a share of the training split | `paper/figs/g4_table.tex` | `experiment_6` |
| Table 35, the filter under the shifts | `outputs/experiment_9/tables.md` | `experiment_9`, its longer steps from `extra_runs` |
| Figure 15, the shifts drawn | `paper/figs/shift.tex` | `experiment_6` |
| Figure 16, the move-signature split | `paper/figs/g8_split.tex` | `experiment_5` |
| Figure 17, two steps beside the chemist's arrows | `paper/figs/chemist_trajectories.tikz` | `experiment_3` |
| Figure 18, the comparison at the smallest width | `paper/figs/col3.tex` | `experiment_2`, laid out by `paper/figs/build_figs.sh` |
| Figure 19, the width sweep | `paper/figs/pvm_sample_frequency.tex` | `experiment_2`, laid out by `paper/figs/build_figs.sh` |
| Figures 20 to 23, the other four regimes | `paper/figs/col{1,2,4,5}.tex` | `experiment_2`, laid out by `paper/figs/build_figs.sh` |
| Figures 24 to 27, the sweep under those regimes | `paper/figs/pvm_*.tex` | `experiment_2`, laid out by `paper/figs/build_figs.sh` |
| Figure 28, fine-tuning on k examples | `paper/figs/g8_fewshot.tex` | `experiment_5` |
| Figure 29, where an edited mechanism ends | `paper/figs/counterfactual_outcomes.tex` | `experiment_7` |
| Figure 30, one edited mechanism drawn | `paper/figs/counterfactual_examples.tikz` | `experiment_7` |
| Figure 31, uncertainty along the chain | `paper/figs/move_entropy.tex` | `experiment_8` |
| Figure 32, one uncertain first arrow drawn | `paper/figs/uncertain_arrow.tikz` | `experiment_8` |
| The counts quoted in the appendix: moves per step, the untrained roll-out under either table, the stale aromatic flags | `outputs/experiment_14/measure_table.pdf` | `experiment_14` |

Every other figure and table of the paper is drawn by hand in `paper/main.tex` and needs no script. A table written to `tables.md` is read into the paper's hand-set tabular; a table or figure written to `paper/figs/` is `\input` by the paper and appears there as soon as the script has run.

### The shared inputs

Three scripts produce what several experiments read. Run them first.

* `scripts/dump.py` predicts a fixed test subset with all nine models under the protocol of Table 2 (ten samples ranked by frequency): 20,000 random test steps and every step FlowER took from PMechDB and RMechDB. For Arrow Flow Matching it keeps every sampled trajectory with the entropy and the top moves of the head before each move. Its report checks the subset accuracy against the full-split metrics.
* `scripts/chemist_arrows.py` joins the FlowER `PM`, `RS` and `RC` steps with the arrow codes of the manually curated PMechDB steps in `data/pmechdb_elem/` (from the HuggingFace copy [`SchwallerGroup/pmechdb_elem`](https://huggingface.co/datasets/SchwallerGroup/pmechdb_elem)) and of RMechDB in `data/rmechdb_data/`. A step is kept only when the curator's arrows give the FlowER product's net change.
* `scripts/extra_runs.py` trains the checkpoints no single experiment owns: Arrow Flow Matching along random admissible orders, one run per seed, which every *random orders* row reads, and the pair retrained on the steps with at most five moves, which Table 35 scores on longer steps.

```bash
python -m scripts.dump                    # nine GPU jobs, then the report
python -m scripts.chemist_arrows          # one CPU job
python -m scripts.extra_runs              # the extra trainings, then their scoring jobs
```

### Running an experiment

An experiment script submits the jobs whose results are missing, so it can be run again after a failure, and it never recomputes what is on disk. Scripts are run as modules from the repository root, so that `utils` names the repository's metrics module and `scripts.utils` the shared experiment code.

```bash
python -m scripts.experiment_3                       # every missing stage
python -m scripts.experiment_3 --run arrows          # one stage, inside a job
python -m scripts.experiment_3 --after <job id>      # submit, waiting on a job
python -m scripts.experiment_3 --report-only         # redraw from the stored results (on a compute node)
python -m scripts.experiment_3 --order               # read Arrow Flow Matching trained along random orders
```

`--order` points an experiment at the random-order runs of `extra_runs` and writes to `outputs/<experiment>_order/`, which is where the *random orders* rows of the paper's tables come from. Experiments 1, 2, 5, 6 and 9 take model names and stages of their own instead, and their docstrings list them.

### The generalisation experiments

`scripts/experiment_5.py` tests whether a model predicts steps whose combination of arrows never occurs in training. The move signature of a step is the multiset of its moves, each written as its type and the elements of its two atoms. A tenth of the signatures is held out in each decade of training frequency, and every training and validation step with a held-out signature is removed. A signature is held out only if each of its moves still occurs in a kept training signature, so the held-out steps are new combinations of known arrows. Each model retrained on the split is then fine-tuned on 1, 10 and 100 training steps of each held-out signature. `scripts/experiment_6.py` trains the same models on 1% and 10% of the training split and writes the paper's shift table and figure, which combine both experiments.

```bash
python -m scripts.experiment_5                  # every missing stage, for every model and seed
python -m scripts.experiment_6                  # the same for the data-efficiency runs
python -m scripts.experiment_6 --report-only    # the paper's table and figure (on a compute node)
python -m scripts.experiment_5 --report-only    # the split figure and the result tables
```

The splits are pairs of masks, `outputs/experiment_5/split.npz` and `outputs/experiment_6/train_<share>.npz`, that `train.py` reads through `+data.split=`, so the trainings reuse the featurisation caches of the full split. The four models whose process reads as curly arrows (ELECTRO, Continuous FlowER, Discrete FlowER and Arrow Flow Matching) are trained with three seeds. Discrete FlowER and Arrow Flow Matching share the recipe of `configs/model/afm.yaml` and differ only in the head. The runs go to `outputs/runs/<model>_nano_g8[_s<seed>][_k<examples>]/` and `outputs/runs/<model>_nano_g4_<share>[_s<seed>]/`. Every prediction records top-1, validity and the three conservation checks on a seen and a held-out part of the test split.

## Metrics

* **top-k** is step accuracy. A step counts as correct when the recorded product is among the first k ranked candidates. The data sometimes records different products for the same reactant, so no deterministic model can exceed 0.8840 at k = 1.
* **path@1** is the recursive roll-out. The model is fed its own top prediction until the pathway ends, on a seeded subsample of 3000 test pathways.
* **valid.**, **elec.**, **atom**, **prot.** give the fraction of candidates that parse as molecules and conserve valence electrons, heavy atoms and protons. Each is averaged over every candidate in the budget, with every step weighted equally.
* **score** is the geometric mean of top-1, path@1, validity and the mean of the three conservation checks. It is low whenever any one of these is low.

## Reproducibility

* Every run is seeded through `seed=` (see `utils.set_seed`). The training seed fixes the initial weights and the batch order. The evaluation seed fixes the sampled candidates and the subsample of 3000 pathways that the roll-out metric is measured on.
* Training and evaluation both use bf16 mixed precision on one GPU. The roll-out runs inside the same autocast, so step and pathway accuracy are measured at the same precision.
* GPU kernels are not bitwise deterministic. Two runs with the same seed agree closely but not exactly, which is one reason the headline table is reported over repeated runs.
* The scripts were consolidated after the paper was written: the experiments the paper does not report were deleted, the rest were renumbered in the order the paper presents them, and several were gathered into one script per group of results. The computation of every number was carried over unchanged, and each consolidated script reproduces the tables and figures of its stored results exactly. Two things moved with the scripts: an experiment's folder under `outputs/` now carries its new name, and the short-step masks that `extra_runs` builds are read from `outputs/extra_runs/split.npz`.
