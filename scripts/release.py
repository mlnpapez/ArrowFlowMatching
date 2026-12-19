"""Turn the trained runs into the folders a Hub repository is made of.

One folder per width, each holding ``config.json``, ``model.safetensors`` and a
model card built from that run's own metrics.  The folder is what
``from_pretrained`` reads, so a release can be checked locally before anything
is uploaded.

    python -m scripts.release                  # every width, into outputs/release
    python -m scripts.release nano base        # only some
    python -m scripts.release --push           # upload, after `hf auth login`
    python -m scripts.release --push --private # upload to repositories only you can see

The script needs no GPU and reads nothing but the checkpoints and the metrics
already in ``outputs/runs``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import rdkit
import torch

from arrow_flow_matching import __version__
from scripts.utils import ROOT, SIZES, load_model

#: Where a released model lives on the Hub.  The owner and the version are the
#: one thing the upload step fixes; everything else here follows from them.
OWNER = "mlnpapez"
VERSION = "v1"
REPO = f"{OWNER}/afm-{VERSION}-{{size}}"

#: Where the folders are written.
RELEASE = ROOT / "outputs" / "release"

#: The protocols a card reports, in the order it reports them.
PROTOCOLS = (
    ("beam", "marginal", "beam search, ranked by summed trajectory probability"),
    ("beam", "score", "beam search, ranked by the best trajectory"),
    ("sample", "frequency", "sampling, ranked by how often a product is reached"),
    ("sample", "score", "sampling, ranked by the best trajectory"),
)

#: The paper's own reference, for the card.
CITATION = r"""@inproceedings{papez2027arrow,
  title     = {Arrow Flow Matching for Reaction Mechanisms},
  author    = {Pape\v{z}, Milan and \v{S}imek, V\'{i}t\v{e}zslav and Uhl\'{i}k, Filip
               and \v{S}m\'{i}dl, V\'{a}clav and Pevn\'{y}, Tom\'{a}\v{s}},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=4JKZDLeJC2}
}"""

CARD = """---
library_name: arrow-flow-matching
license: mit
pipeline_tag: other
tags:
- chemistry
- reaction-mechanism
- curly-arrows
- pytorch_model_hub_mixin
---

# Arrow Flow Matching {version} ({size}, {params})

Arrow Flow Matching predicts one elementary step of a reaction mechanism and
shows its work: the step comes back as a short chain of electron-pair moves, the
curly arrows a chemist would draw.  Every move changes three entries of the
bond--electron matrix and its increments cancel in electrons, so **valence
electrons, heavy atoms and protons are conserved by construction**, and the chain
may stop only where every atom sits in an enumerated table of valid local states,
so **every candidate parses as a molecule**.  Both hold for every candidate at
every width, and neither is learned.

## Use

```bash
pip install git+https://github.com/mlnpapez/ArrowFlowMatching
```

```python
from arrow_flow_matching import load_afm
from arrow_flow_matching.chem import remap_smiles

model = load_afm("{repo}")

# Any SMILES, in the form the model reads, with every atom mapped and every hydrogen explicit.
reactant = remap_smiles("CCBr.[OH-]")

model.predict_smiles([reactant])        # ranked products
model.predict_arrows([reactant])        # ranked products, each with its arrows
model.predict_pathway(reactant)         # the mechanism, step after step
model.log_likelihood([(reactant, product)])   # score a step you already have
```

`predict_arrows` gives the mechanism as the model drew it.  For
`remap_smiles("CC(C)(C)[O-].CCBr")` the `base` checkpoint answers with a
concerted E2, which is what a bulky base should do:

```python
[('lone_to_bond', 5, 20), ('bond_to_lone', 20, 6), ('lone_to_bond', 6, 7), ('bond_to_lone', 7, 8)]
```

the alkoxide lone pair on atom 5 taking the hydrogen on atom 20, that C--H bond
leaving as a lone pair on carbon 6, the pair closing the double bond to carbon 7,
and the bond from carbon 7 to bromine 8 leaving with the bromide.  The numbers are
atom map numbers of the reactant you passed in.

## What to feed it

**Give it every atom the step needs.**  The model redistributes electrons over the
atoms you hand it and can neither add one nor remove one, so a proton source, a
counterion or a solvent molecule that takes part has to be in the reactant.  Leave
the water out of a hydrolysis and the model cannot write the step that uses it.

Atoms carry map numbers 1..N with every hydrogen explicit, which is the form the
training data uses and the form `remap_smiles` produces from any SMILES.  The
arrows come back numbered in that same map.

The model loads on the CPU.  Move it with `model.to("cuda")` for anything past a
handful of molecules, and pass a whole list at once, since one call over 64
reactants costs far less than 64 calls over one.

Molecules are built from the 64 elements of
`arrow_flow_matching.chem.ELEM_LIST`, and one outside that set stops at
featurisation.

## Intended use and limits

This model proposes one elementary step of a mechanism, with the arrows that
produced it, and it is trained on a single mechanistic dataset of organic and
organometallic chemistry.  Conservation and validity hold for every candidate by
construction.  Whether a step is the one a flask would take is a question for the
reader, so treat what comes back as a proposal for a chemist to check.

## This checkpoint

{params} parameters, trained for {epochs} epochs on the mechanistic dataset of
FlowER.  Measured on its 218,997 test steps:

{table}

`top-1` is step accuracy, `path@1` is the recursive roll-out over 3000 test
pathways, and `valid.` and `cons.` are the share of candidates that parse and
that conserve electrons, heavy atoms and protons.  The data records different
products for the same reactant often enough that no deterministic model can pass
0.8840 at k = 1.

## The other widths

| model | parameters |
|---|---|
{ladder}

## Details

* **Input format.** Atom-mapped SMILES with every hydrogen explicit and map
  numbers 1..N, which is what the training data uses.  `remap_smiles` puts any
  SMILES into that form.
* **Sampling.** `decode="sample"` draws from the model, so two runs differ unless
  you seed `torch` yourself.  `decode="beam"` is deterministic.
* **Architecture version.** `{version}`, recorded in `config.json`.  The package
  keeps every version it has ever released, so this checkpoint keeps loading.
* **Data.** The mechanistic dataset released with FlowER (Joung et al., *Nature*
  645:115--123, 2025), 1,933,750 training steps.
* **Built with.** `arrow-flow-matching` {package}, PyTorch {torch}, RDKit {rdkit}.
  The validity table travels inside `model.safetensors`, so the stop rule does
  not depend on the RDKit a reader happens to have.
* **Paper.** [Arrow Flow Matching for Reaction Mechanisms](https://openreview.net/forum?id=4JKZDLeJC2),
  ICLR 2027.
* **Code and full results.** <https://github.com/mlnpapez/ArrowFlowMatching>

## Citation

```bibtex
{citation}
```
"""


def metrics(size: str) -> dict[tuple[str, str], dict]:
    """Every protocol's metrics for one width, keyed by ``(decode, ranking)``."""
    runs = ROOT / "outputs" / "runs" / f"afm_{size}"
    return {
        (decode, ranking): json.loads(path.read_text())
        for decode, ranking, _ in PROTOCOLS
        for path in [runs / f"metrics_{decode}_{ranking}.json"]
        if path.exists()
    }


def table(scores: dict[tuple[str, str], dict]) -> str:
    """The metrics of one width as a Markdown table, one row per protocol."""
    rows = ["| protocol | top-1 | top-5 | path@1 | valid. | cons. |", "|---|---|---|---|---|---|"]
    for decode, ranking, label in PROTOCOLS:
        found = scores.get((decode, ranking))
        conservation = [found[f"{k}_micro_meank"] for k in ("electron", "heavy_atom", "proton")]
        rows.append(
            f"| {label} | {found['step_accuracy'][0]:.4f} | {found['step_accuracy'][4]:.4f} "
            f"| {found['pathway_accuracy'][0]:.4f} | {found['validity_micro_meank']:.4f} "
            f"| {min(conservation):.4f} |"
        )
    return "\n".join(rows)


def ladder(counts: dict[str, int]) -> str:
    """The five widths as a Markdown table of links."""
    return "\n".join(
        f"| [`{REPO.format(size=size)}`](https://huggingface.co/{REPO.format(size=size)}) "
        f"| {counts[size] / 1e6:.1f} M |"
        for size in SIZES["afm"]
    )


def write(size: str, counts: dict[str, int]) -> Path:
    """Write one width's release folder and return it."""
    network, _, _ = load_model("afm", size)
    checkpoint = torch.load(ROOT / "outputs" / "runs" / f"afm_{size}" / "checkpoints" / "best.ckpt",
                            map_location="cpu", weights_only=False)
    folder = RELEASE / REPO.format(size=size).split("/")[-1]
    network.net.save_pretrained(folder)
    scores = metrics(size)
    card = CARD.format(
        size=size,
        version=VERSION,
        repo=REPO.format(size=size),
        params=f"{counts[size] / 1e6:.1f} M",
        epochs=checkpoint["epoch"] + 1,
        table=table(scores),
        ladder=ladder(counts),
        package=__version__,
        torch=torch.__version__.split("+")[0],
        rdkit=rdkit.__version__,
        citation=CITATION,
    )
    (folder / "README.md").write_text(card)
    print(f"{size:6s} {counts[size]:>9,} parameters, {len(scores)} protocols -> {folder}", flush=True)
    return folder


def push(folder: Path, size: str, private: bool) -> None:
    """Upload one release folder to its Hub repository.

    Parameters
    ----------
    folder : Path
        The folder :func:`write` produced.
    size : str
        The width, which names the repository.
    private : bool
        Whether a repository this call creates is visible to its owner alone.
        The visibility of a repository that already exists is left as it is, so
        a staged release is made public on the Hub and not from here.
    """
    from huggingface_hub import HfApi

    repo = REPO.format(size=size)
    api = HfApi()
    api.create_repo(repo, repo_type="model", exist_ok=True, private=private)
    api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model")
    print(f"       pushed to https://huggingface.co/{repo}", flush=True)


def main(args: list[str]) -> None:
    """Write, and optionally upload, the release folder of each requested width."""
    uploading = "--push" in args
    private = "--private" in args
    sizes = [a for a in args if a in SIZES["afm"]] or list(SIZES["afm"])
    # Every card carries the whole ladder, so every width's parameter count is
    # read off the metrics the evaluation already recorded.
    counts = {size: metrics(size)[PROTOCOLS[0][:2]]["num_params"] for size in SIZES["afm"]}
    for size in sizes:
        folder = write(size, counts)
        if uploading:
            push(folder, size, private)


if __name__ == "__main__":
    main(sys.argv[1:])
