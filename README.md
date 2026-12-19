<p align="center">
  <img src="assets/graphical_abstract.svg" width="100%" alt="Arrow Flow Matching. One E2 elimination drawn as four curly arrows and as the bond-electron matrix they move. The electron count stays at 18 along the whole trajectory, and the chain may stop only at a valid molecule.">
</p>

<h1 align="center">Arrow Flow Matching</h1>

<p align="center">
  <b>Reaction mechanisms predicted as curly arrows &mdash; conserving, valid and readable by construction.</b>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=4JKZDLeJC2"><img alt="Paper" src="https://img.shields.io/badge/ICLR%202027-paper-B31B1B?style=flat-square&logo=openreview&logoColor=white"></a>
  <a href="https://huggingface.co/mlnpapez"><img alt="Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-FFD21E?style=flat-square"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-0B7285?style=flat-square">
</p>

---

Arrow Flow Matching predicts **one elementary step of a reaction mechanism** and shows its
work. A step comes back as a short chain of electron-pair moves, which are the curly arrows a
chemist would draw. Each move changes three entries of the bond&ndash;electron matrix, and its
increments cancel in electrons, so conservation follows from the algebra of the moves. Stopping
is masked off unless every atom already sits in an enumerated table of valid local states.

Use it to propose the next step of a mechanism, to roll a whole pathway forward, to score a step
somebody else proposed, and to read the arrows behind any of those answers.

<table>
<tr><td width="33%" align="center"><b>100%</b><br>valid molecules</td>
<td width="33%" align="center"><b>100%</b><br>electrons, atoms, protons conserved</td>
<td width="33%" align="center"><b>0.873</b><br>top-1 step accuracy, ceiling 0.884</td></tr>
</table>

Every candidate, at every width, with nothing rounded, projected or repaired.

## Quickstart

```bash
pip install git+https://github.com/mlnpapez/ArrowFlowMatching
```

```python
from arrow_flow_matching import load_afm
from arrow_flow_matching.chem import remap_smiles

model = load_afm("mlnpapez/afm-v1-base")

# Any SMILES, in the form the model reads, with every atom mapped and every hydrogen explicit.
reactant = remap_smiles("CC(C)(C)[O-].CCBr")
```

#### `predict_smiles` &mdash; the ranked products of one step

```python
>>> product, score = model.predict_smiles([reactant], num_samples=10)[0][0]
>>> product
'[Br-:8].[C:1]([C:2](...)[O:5][H:20])([H:9])([H:10])[H:11].[C:6](=[C:7]([H:21])[H:22])([H:18])[H:19]'
```

Tert-butoxide is bulky, and the model answers with an elimination, which is what a textbook
says a bulky base should do.

#### `predict_arrows` &mdash; the same products, each with the mechanism that made it

```python
>>> model.predict_arrows([reactant], num_samples=10)[0][0]["arrows"]
[('lone_to_bond', 5, 20), ('bond_to_lone', 20, 6), ('lone_to_bond', 6, 7), ('bond_to_lone', 7, 8)]
```

Read left to right, that is a concerted E2. The alkoxide lone pair on atom 5 takes the hydrogen
on atom 20, the C&ndash;H bond to carbon 6 leaves as a lone pair, that pair closes the double bond
to carbon 7, and the bond from carbon 7 to bromine 8 leaves with the bromide. The numbers are the
atom map of the reactant you passed in.

#### `predict_pathway` &mdash; the mechanism, step after step

```python
>>> model.predict_pathway(reactant, max_steps=10)   # feeds each product back in, stops where the model does
['[Br-:8].[C:1](...)[O:5][H:20]...[C:6](=[C:7]([H:21])[H:22])([H:18])[H:19]']
```

#### `log_likelihood` &mdash; score a step somebody else proposed

```python
>>> model.log_likelihood([(reactant, product)])
[-1.2133]
```

Every method takes `decode` (`"beam"` or `"sample"`) and `ranking` (`"marginal"`, `"score"` or
`"frequency"`). The defaults are beam search ranked by summed trajectory probability, which is
the protocol these checkpoints are strongest under.

## Checkpoints

Five widths, same data, same recipe, same guarantees. Top-1 is step accuracy on the 218,997 test
steps, `path@1` the recursive roll-out over 3000 test pathways.

| model | parameters | top-1 | path@1 |
|---|---|---|---|
| [`mlnpapez/afm-v1-nano`](https://huggingface.co/mlnpapez/afm-v1-nano) | 1.3 M | 0.8709 | 0.9427 |
| [`mlnpapez/afm-v1-micro`](https://huggingface.co/mlnpapez/afm-v1-micro) | 2.9 M | **0.8729** | **0.9487** |
| [`mlnpapez/afm-v1-mini`](https://huggingface.co/mlnpapez/afm-v1-mini) | 5.0 M | **0.8730** | 0.9450 |
| [`mlnpapez/afm-v1-small`](https://huggingface.co/mlnpapez/afm-v1-small) | 11.1 M | 0.8723 | 0.9443 |
| [`mlnpapez/afm-v1-base`](https://huggingface.co/mlnpapez/afm-v1-base) | 19.7 M | 0.8708 | 0.9390 |

Accuracy is flat across the ladder, so `nano` is the one to start from. It runs comfortably on a
laptop CPU.

The code of a released model is `arrow_flow_matching`, which ships inside this repository and
installs on its own. Its `v1` subpackage owns everything that fixes what these weights mean, so a
later version is added beside it and these checkpoints keep loading.

---

# Reproducing the paper

Everything below needs the repository itself, a Linux machine with SLURM and NVIDIA GPUs, and
the FlowER dataset.

### 1. Environment

```bash
git clone https://github.com/mlnpapez/ArrowFlowMatching.git && cd ArrowFlowMatching
module load Anaconda3/2024.02-1 texlive/20210324-GCC-10.3.0   # or your own conda and TeX Live
conda env create -f environment.yml                           # creates the environment "basic"
```

`environment.yml` pins every version a result was produced with (Python 3.12, PyTorch 2.10 for
CUDA 12.8, Lightning 2.6, Hydra 1.3.2, RDKit 2024.3.5). The figures need the TeX packages
`pgfplots`, `booktabs`, `xcolor` and `standalone`.

### 2. Data

The models are trained on the mechanistic dataset released with FlowER.

> J. F. Joung, M. H. Fong, N. Casetti, J. P. Liles, N. S. Dassanayake, C. W. Coley. *Electron flow
> matching for generative reaction mechanism prediction.* Nature 645(8079):115&ndash;123, 2025.
> [doi:10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9)

Put its three splits under exactly these names. Each line is an atom-mapped `reactants>>products`
step, a `|`, and a pathway tag.

```
data/flower_new_dataset/train.txt     1,933,750 steps
data/flower_new_dataset/val.txt          21,723 steps
data/flower_new_dataset/test.txt        218,997 steps
```

### 3. Cluster

Every job is generated in `scripts/utils.py`, and the few settings at its top are the only
cluster-specific values in the code. Replace the partitions and walltimes with your own, which
`sinfo -o "%P %l"` lists.

```python
ENV = "basic"
TRAIN_A100 = ("amdgpuextralong", "6-00:00:00")   # the lighter models, days
TRAIN_H200 = ("h200extralong", "20-00:00:00")    # the heavier models, a GPU with ~140 GB
EVAL = ("amdgpu", "23:00:00")                    # evaluation, one GPU for up to a day
PREP = ("amdlong", "2-00:00:00")                 # CPU, the featurisation caches
PLOT = ("amdfast", "1:00:00")                    # CPU, the figures and the table
```

Open a shell at the repository root before submitting anything. Never train, evaluate or plot on
a login node.

```bash
module load Anaconda3/2024.02-1 texlive/20210324-GCC-10.3.0
conda activate basic
export PYTHONPATH=.
```

## Training and evaluation

One model, one run, one protocol. `train.py` writes `outputs/runs/<model_name>/checkpoints/`, and
resumes from `last.ckpt` if it is interrupted. `eval.py` writes
`outputs/runs/<model_name>/metrics_<decode>_<ranking>.json` and needs the same width overrides as
the run it scores.

```bash
python train.py model=afm model_name=afm_try +model.max_epochs=1 model.emb_dim=128 model.enc_filter_size=512
python eval.py  model=afm model_name=afm_try model.decode=beam model.ranking=marginal model.emb_dim=128 model.enc_filter_size=512
```

The first run on a split writes its RDKit featurisation to `data/flower_new_dataset/cache/`,
which takes hours for the training split and is reused by every later run. The experiment scripts
below build every cache in one CPU job first.

Nine models are trained and scored the same way, so the comparison is like for like.
`molecular_transformer`, `graph2smiles`, `mecht5`, `mechllama`, `electro`, `reactron`, `flower`,
`flower_discrete` and `afm`.

## Experiments

One script per experiment, each writing the tables and figures of the paper it is named against.
A script submits the whole chain of jobs it needs, skips every stage whose output already exists,
and ends with the job that draws its figures. So each of them is run the same way, from a
prepared shell at the repository root, and run again after a failure.

```bash
python -m scripts.experiment_1                 # submit whatever is still missing
python -m scripts.experiment_1 afm:3           # one model, one seed
python -m scripts.experiment_1 afm:3 --eval-only   # rescore an existing checkpoint
python -m scripts.experiment_3 --report-only   # redraw from the stored results (on a compute node)
squeue -u $USER -o "%.12i %.40j %.10T %.20E"   # jobs and their dependencies
```

Three shared inputs come first, then the two studies behind the headline numbers, then the
analyses.

| script | what it answers |
|---|---|
| `extra_runs` | The extra checkpoints the paper's tables need beside the width sweep |
| `dump` | The prediction dump every analysis reads, all nine models on one fixed test subset |
| `chemist_arrows` | FlowER steps paired with the arrows a curator drew, from PMechDB and RMechDB |
| `experiment_1` | The nine models at the smallest width, over 5 training x 5 evaluation seeds |
| `experiment_2` | The width sweep, every model at five budgets under four protocols |
| `experiment_3` | Do the models' own mechanisms give the arrows a chemist draws? |
| `experiment_4` | What fine-tuning on curated steps changes |
| `experiment_5` | The move-signature split, steps whose combination of arrows is new |
| `experiment_6` | Data efficiency, and the three distribution shifts together |
| `experiment_7` | What the model does when its first arrow is edited |
| `experiment_8` | Where along a trajectory the model is unsure |
| `experiment_9` | The filter, the cost of a candidate, and where the entrywise head fails |
| `experiment_10` | Steering a mechanism from one fixed arrow |
| `experiment_11` | Alternative mechanisms, every model scoring the same ones |
| `experiment_12` | Whether the probability of a step flags arrows never seen together |
| `experiment_13` | What a candidate that breaks conservation costs a pathway search |
| `experiment_14` | Measurements of the data, and the states the move bridge passes through |
| `experiment_15` | Validity under a second checker, the fallbacks, and the composite score |
| `experiment_16` | What conservation itself buys, over an alphabet that does not conserve |
| `release` | The Hub folder of each checkpoint, with its model card |

A drawing job runs even when some of the jobs before it failed, and reports how many measurements
each row of its table rests on. Check `outputs/*/logs/` and resubmit only what failed.

## Metrics

* **top-k** is step accuracy, counting a step correct when the recorded product is among the first
  k ranked candidates. The data records different products for one reactant often enough that no
  deterministic model can pass 0.8840 at k = 1.
* **path@1** feeds the model its own top prediction until the pathway ends, on a seeded subsample
  of 3000 test pathways.
* **valid.**, **elec.**, **atom** and **prot.** are the share of candidates that parse and that
  keep the reactant's valence electrons, heavy atoms and protons, averaged over every candidate in
  the budget.
* **score** is the geometric mean of top-1, path@1, validity and the mean of the three
  conservation checks, so it is low whenever any one of them is.

Every run is seeded through `seed=` and trains in bf16 on one GPU, with the roll-out inside the
same autocast. GPU kernels are not bitwise deterministic, which is one reason the headline table
is reported over repeated runs.

## Layout

```
arrow_flow_matching/   The released package: the chemistry, the ranking, and v1 of the model.
models/                One file per model; afm.py trains the package's network.
train.py, eval.py      Hydra entry points.  configs/ holds their settings.
data.py                Dataset loading, bucketed batching, the featurisation cache.
utils.py               Metrics, the composite score, pathway roll-out, seeding.
scripts/               Cluster settings, one script per experiment, and the release script.
```

## Citation

```bibtex
@inproceedings{papez2027arrow,
  title     = {Arrow Flow Matching for Reaction Mechanisms},
  author    = {Pape\v{z}, Milan and \v{S}imek, V\'{i}t\v{e}zslav and Uhl\'{i}k, Filip
               and \v{S}m\'{i}dl, V\'{a}clav and Pevn\'{y}, Tom\'{a}\v{s}},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=4JKZDLeJC2}
}
```

Released under the MIT license.
