<h1 align="center">Arrow Flow Matching</h1>

<p align="center">
  <b>Reaction mechanisms predicted as curly arrows, conserving and valid by construction.</b>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=4JKZDLeJC2"><img alt="Paper" src="https://img.shields.io/badge/ICLR%202027-paper-4F46E5?style=for-the-badge&logo=openreview&logoColor=white"></a>
  <a href="https://huggingface.co/collections/mlnpapez/arrowflowmatching-v1"><img alt="Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20models-5%20checkpoints-FFD21E?style=for-the-badge"></a>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-0D9488?style=for-the-badge">
</p>

---

Arrow Flow Matching predicts **one elementary step of a reaction mechanism** and shows its work.
A step comes back as a short chain of electron-pair moves, which are the curly arrows a chemist
would draw. Each move changes three entries of the bond&ndash;electron matrix, and its increments
cancel in electrons, so conservation follows from the algebra of the moves. A chain may stop only
once every atom carries lone pairs and bonds that an enumerated table allows, so what comes out is
a molecule.

Use it to propose the next step of a mechanism, to roll a whole pathway forward, to score a step
somebody else proposed, and to read the arrows behind any of those answers.

<p align="center">
  <img src="assets/graphical_abstract.svg" width="100%" alt="Arrow Flow Matching. One elementary step written as four curly arrows and as the four bond-electron matrices they move through, with the four-move alphabet, the identity that conserves electrons, the rule that guards stopping, and the measured guarantees.">
</p>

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

<p align="center">
  <a href="#predict_smiles"><code>predict_smiles</code></a> &nbsp;·&nbsp;
  <a href="#predict_arrows"><code>predict_arrows</code></a> &nbsp;·&nbsp;
  <a href="#predict_pathway"><code>predict_pathway</code></a> &nbsp;·&nbsp;
  <a href="#log_likelihood"><code>log_likelihood</code></a>
</p>

### `predict_smiles`

The ranked products of one step.

```python
>>> product, score = model.predict_smiles([reactant], num_samples=10)[0][0]
>>> product
'[Br-:8].[C:1]([C:2](...)[O:5][H:20])([H:9])([H:10])[H:11].[C:6](=[C:7]([H:21])[H:22])([H:18])[H:19]'
```

> Tert-butoxide is bulky, and the model answers with an elimination, which is what a textbook says
> a bulky base should do.

### `predict_arrows`

The same products, each with the mechanism that made it.

```python
>>> model.predict_arrows([reactant], num_samples=10)[0][0]["arrows"]
[('lone_to_bond', 5, 20), ('bond_to_lone', 20, 6), ('lone_to_bond', 6, 7), ('bond_to_lone', 7, 8)]
```

> Read left to right, that is a concerted E2. The alkoxide lone pair on atom 5 takes the hydrogen on
> atom 20, the C&ndash;H bond to carbon 6 leaves as a lone pair, that pair closes the double bond to
> carbon 7, and the bond from carbon 7 to bromine 8 leaves with the bromide. The numbers are the
> atom map of the reactant you passed in.

### `predict_pathway`

The mechanism, step after step.

```python
>>> model.predict_pathway(reactant, max_steps=10)   # feeds each product back in, stops where the model does
['[Br-:8].[C:1](...)[O:5][H:20]...[C:6](=[C:7]([H:21])[H:22])([H:18])[H:19]']
```

### `log_likelihood`

Score a step somebody else proposed.

```python
>>> model.log_likelihood([(reactant, product)])
[-1.2133]
```

> Every method takes `decode` (`"beam"` or `"sample"`) and `ranking` (`"marginal"`, `"score"` or
> `"frequency"`). The defaults are beam search ranked by summed trajectory probability, which is the
> protocol these checkpoints are strongest under. Beam search is deterministic, while `"sample"`
> repeats only under a seed you set in `torch`.

## What to feed it

> [!IMPORTANT]
> **Give it every atom the step needs.** The model redistributes electrons over the atoms you hand
> it and can neither add one nor remove one, so a proton source, a counterion or a solvent molecule
> that takes part has to be in the reactant. Leave the water out of a hydrolysis and the model
> cannot write the step that uses it.

Atoms carry map numbers 1..N with every hydrogen explicit, which is the form the training data uses
and the form `remap_smiles` produces from any SMILES. The arrows come back numbered in that same
map. Molecules are built from the 64 elements of `arrow_flow_matching.chem.ELEM_LIST`, and one
outside that set stops at featurisation.

The model loads on the CPU. Move it with `model.to("cuda")` for anything past a handful of
molecules, and pass a whole list at once, since one call over 64 reactants costs far less than 64
calls over one.

## Checkpoints

Five widths, same data, same recipe, same guarantees, collected in
**[ArrowFlowMatching v1](https://huggingface.co/collections/mlnpapez/arrowflowmatching-v1)**.

| model | parameters | top-1 | path@1 | valid. | cons. |
|---|---|---|---|---|---|
| [`afm-v1-nano`](https://huggingface.co/mlnpapez/afm-v1-nano) | 1.3 M | 0.8709 | 0.9423 | 1.0000 | 1.0000 |
| [`afm-v1-micro`](https://huggingface.co/mlnpapez/afm-v1-micro) | 2.9 M | **0.8729** | **0.9487** | 1.0000 | 1.0000 |
| [`afm-v1-mini`](https://huggingface.co/mlnpapez/afm-v1-mini) | 5.0 M | **0.8730** | 0.9450 | 1.0000 | 1.0000 |
| [`afm-v1-small`](https://huggingface.co/mlnpapez/afm-v1-small) | 11.1 M | 0.8723 | 0.9443 | 1.0000 | 1.0000 |
| [`afm-v1-base`](https://huggingface.co/mlnpapez/afm-v1-base) | 19.7 M | 0.8708 | 0.9390 | 1.0000 | 1.0000 |

Top-1 is step accuracy on the 218,997 test steps and `path@1` the recursive roll-out over 3000 test
pathways, both under beam search ranked by summed trajectory probability. Accuracy is flat across
the ladder, so `nano` is the one to start from. It runs comfortably on a laptop CPU.

The code of a released model is `arrow_flow_matching`, which ships inside this repository and
installs on its own. Its `v1` subpackage owns everything that fixes what these weights mean, so a
later version is added beside it and these checkpoints keep loading.

## Intended use and limits

The model proposes one elementary step of a mechanism, with the arrows that produced it, and it is
trained on a single mechanistic dataset of organic and organometallic chemistry. Conservation and
validity hold for every candidate by construction. Whether a step is the one a flask would take is
a question for the reader, so treat what comes back as a proposal for a chemist to check.

---

# Reproducing the paper

Everything below needs the repository itself, a Linux machine with SLURM and NVIDIA GPUs, and the
FlowER dataset.

<details>
<summary><b>1. Environment</b></summary>

```bash
git clone https://github.com/mlnpapez/ArrowFlowMatching.git && cd ArrowFlowMatching
module load Anaconda3/2024.02-1 texlive/20210324-GCC-10.3.0   # or your own conda and TeX Live
conda env create -f environment.yml                           # creates the environment "basic"
```

`environment.yml` pins every version a result was produced with (Python 3.12, PyTorch 2.10 for CUDA
12.8, Lightning 2.6, Hydra 1.3.2, RDKit 2024.3.5). The figures need the TeX packages `pgfplots`,
`booktabs`, `xcolor` and `standalone`.

</details>

<details>
<summary><b>2. Data</b></summary>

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

</details>

<details>
<summary><b>3. Cluster</b></summary>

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

Open a shell at the repository root before submitting anything. Never train, evaluate or plot on a
login node.

```bash
module load Anaconda3/2024.02-1 texlive/20210324-GCC-10.3.0
conda activate basic
export PYTHONPATH=.
```

</details>

## Training and evaluation

One model, one run, one protocol. `train.py` writes `outputs/runs/<model_name>/checkpoints/`, and
resumes from `last.ckpt` if it is interrupted. `eval.py` writes
`outputs/runs/<model_name>/metrics_<decode>_<ranking>.json` and needs the same width overrides as
the run it scores.

```bash
python train.py model=afm model_name=afm_try ++model.max_epochs=1 model.emb_dim=128 model.enc_filter_size=512
python eval.py  model=afm model_name=afm_try model.decode=beam model.ranking=marginal model.emb_dim=128 model.enc_filter_size=512
```

The first run on a split writes its RDKit featurisation to `data/flower_new_dataset/cache/`, which
takes hours for the training split and is reused by every later run. The experiment scripts below
build every cache in one CPU job first.

Nine models are trained and scored the same way, so the comparison is like for like.
`molecular_transformer`, `graph2smiles`, `mecht5`, `mechllama`, `electro`, `reactron`, `flower`,
`flower_discrete` and `afm`.

## Experiments

One script per experiment, each writing the tables and figures of the paper it is named against. A
script submits the whole chain of jobs it needs, skips every stage whose output already exists, and
ends with the job that draws its figures. So each of them is run the same way, from a prepared shell
at the repository root, and run again after a failure.

```bash
python -m scripts.experiment_1                     # submit whatever is still missing
python -m scripts.experiment_1 afm:3               # one model, one seed
python -m scripts.experiment_1 afm:3 --eval-only   # rescore an existing checkpoint
python -m scripts.experiment_3 --report-only       # redraw from the stored results (on a compute node)
squeue -u $USER -o "%.12i %.40j %.10T %.20E"       # jobs and their dependencies
```

Three shared inputs come first, then the two studies behind the headline numbers, then the analyses.

<details>
<summary><b>Every script, and what it answers</b></summary>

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
| `assets` | The figure at the top of this page |
| `release` | The Hub folder of each checkpoint, with its model card |

</details>

A drawing job runs even when some of the jobs before it failed, and reports how many measurements
each row of its table rests on. Check `outputs/*/logs/` and resubmit only what failed.

<details>
<summary><b>Metrics, in full</b></summary>

* **top-k** is step accuracy, counting a step correct when the recorded product is among the first k
  ranked candidates. The data records different products for one reactant often enough that no
  deterministic model can pass 0.8840 at k = 1.
* **path@1** feeds the model its own top prediction until the pathway ends, on a seeded subsample of
  3000 test pathways.
* **valid.**, **elec.**, **atom** and **prot.** are the share of candidates that parse and that keep
  the reactant's valence electrons, heavy atoms and protons, averaged over every candidate in the
  budget.
* **score** is the geometric mean of top-1, path@1, validity and the mean of the three conservation
  checks, so it is low whenever any one of them is.

Every run is seeded through `seed=` and trains in bf16 on one GPU, with the roll-out inside the same
autocast. GPU kernels are not bitwise deterministic, which is one reason the headline table is
reported over repeated runs.

</details>

<details>
<summary><b>What lives where</b></summary>

```
arrow_flow_matching/   The released package. The chemistry, the ranking, and v1 of the model.
models/                One file per model. afm.py trains the package's network.
train.py, eval.py      Hydra entry points. configs/ holds their settings.
data.py                Dataset loading, bucketed batching, the featurisation cache.
utils.py               Metrics, the composite score, pathway roll-out, seeding.
scripts/               Cluster settings, one script per experiment, the figure, the release.
assets/                The figure of this page, drawn by scripts/assets.py.
```

</details>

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

Released under the [MIT license](LICENSE). The checkpoints are trained on the mechanistic
dataset released with FlowER, whose own terms apply to anything derived from it.
