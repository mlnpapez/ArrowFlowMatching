"""G8. Move-signature split: steps whose combination of arrows never occurs in training.

The *move signature* of a step is the sorted multiset of ``(move type, element
of atom i, element of atom j)`` over the moves of its decomposition
(:func:`models.afm.decompose`).  A tenth of the signatures is held out, drawn
within each decade of training frequency, so that rare and common signatures
are both present.  Every training and validation step with a held-out signature
is removed.  A signature is held out only if each of its moves still occurs in
a kept training signature.  The held-out steps are therefore new combinations of
known arrows, not new arrows.

Five models are retrained on the split.  Arrow Flow Matching and Discrete FlowER
share the network, the data and the training recipe of ``configs/model/afm.yaml``
(data-parallel on four GPUs, the same batch, rate and epochs), so they differ
only in the head.  Continuous FlowER, MechT5 and the Molecular Transformer train
with their own settings for the same number of epochs.

Every model predicts two parts of the test split under the protocol of the
paper's table: a random sample of the steps with a kept signature (the *seen*
part) and a random sample of the steps with a held-out signature (the *held-out*
part).  The nano checkpoint of the same model trained on the full training split
predicts the same steps.  It measures how hard the held-out steps are when their
signatures are seen, so that the drop of the retrained model is read against
the drop the steps cause by themselves.

Run from the repository root::

    python -m scripts.experiment_g8                  # split, trainings, predictions, report
    python -m scripts.experiment_g8 --split          # build the split and its figure (inside a job)
    python -m scripts.experiment_g8 --run afm_g8     # one checkpoint predicts both parts (inside a job)
    python -m scripts.experiment_g8 --followup       # diagnosis and few-shot adaptation
    python -m scripts.experiment_g8 --repredict      # rerun every prediction of the trained checkpoints
    python -m scripts.experiment_g8 --report-only    # the split figure and the result figures

Outputs in ``outputs/experiment_g8``: ``split.npz`` (the masks the trainings read
through ``data.split``), ``split_figure`` and ``split_table`` (why the split is
meaningful), ``generalisation`` and ``generalisation_table`` (the result).
"""
import os
import random
import subprocess
import sys
from collections import Counter

import numpy as np
import scipy.sparse as sparse
import torch
from omegaconf import OmegaConf
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from chem import ELEM_LIST, canonical_match_smiles
from data import read_steps
from models.afm import SYMMETRIC, decompose
from models.recon import rank_mapped
from scripts.experiment_sizes import train_queue
from scripts.utils import (
    ANALYSIS_CPU, ANALYSIS_GPU, ANALYSIS_MEM, BUDGET, DATA_ROOT, DISPLAY_NAMES, GPU, MEM, PAPER_PROTOCOL, PLACES_NOTE, PLOT,
    REPORT_ONLY_FLAG, ROOT, RUN_FLAG, SIZES, autocast, batches, bootstrap, color, load_model,
    load_results, mark, output_dir, pattern, pmap, ranked_cells, result_record, save_figure, save_results,
    step_matrices, submit, submit_multi_gpu,
)

NAME = "experiment_g8"
SPLIT_FLAG = "--split"
SPLITS = ("train", "val", "test")
#: The five split models, in the order of the figures.
MODELS = ("afm", "flower_discrete", "flower", "mecht5", "molecular_transformer")
#: Suffix of a model key and of its run directory for the run trained on the split.
SUFFIX = "_g8"
#: Share of the eligible signatures held out in each decade of training frequency.
HOLDOUT = 0.1
#: A signature held by more than this share of the training steps stays in
#: training, so that no single held-out signature dominates the held-out part.
LARGEST = 0.01
#: Steps predicted in each part of the test split.
PART_STEPS = 10000
#: The parts of the test split.
PARTS = ("seen", "held-out")
#: Reactants of each part compared with the training reactants by fingerprint.
SIMILARITY_STEPS = 2000
#: Signature distances at or above this are pooled into one bin.
FAR = 4
#: Move counts at or above this are pooled into one bin.
LONG = 8
#: Examples per held-out signature the split models are fine-tuned on.
SHOTS = (1, 10, 100)
#: One fine-tuning recipe for both models: a low constant rate after a short
#: warmup, a fixed budget of epochs without early stopping, and the checkpoint
#: chosen by the loss on the held-out validation steps.
FEWSHOT = ("++model.lr=1.0e-4", "++model.warmup_steps=100", "++model.min_lr_ratio=1.0", "++model.max_epochs=20",
           "++model.patience=20", "++model.devices=1", "++model.batch_size=96")
#: Seen training steps replayed beside the examples, so that fine-tuning does not
#: forget the seen signatures.
REPLAY = 20000
#: The controlled pair, fine-tuned and diagnosed.
PAIR = ("afm", "flower_discrete")
#: The flow models whose held-out predictions are diagnosed.
FLOW = ("afm", "flower_discrete", "flower")
MASKS_FLAG = "--masks"
DIAGNOSE_FLAG = "--diagnose"
FOLLOWUP_FLAG = "--followup"
REPREDICT_FLAG = "--repredict"
#: The training recipe Discrete FlowER takes from Arrow Flow Matching.
RECIPE = ("devices", "max_epochs", "lr", "warmup_steps", "batch_size")
AFM_CONFIG = OmegaConf.load(ROOT / "configs" / "model" / "afm.yaml")
SPLIT_PATH = output_dir(NAME) / "split.npz"
#: Morgan fingerprints of the reactants, as in the similarity experiments.
_FINGERPRINTS = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------

def signature(pair: tuple[str, str]) -> tuple | None:
    """The move signature of a mapped step.

    The two atoms of a homolysis or a colligation are unordered, so their
    elements are sorted.

    Parameters
    ----------
    pair : tuple of str
        Atom-mapped reactant and product.

    Returns
    -------
    tuple or None
        The signature, empty for a step without moves, or None when the step has
        no decomposition.
    """
    ids, rbe, pbe = step_matrices(*pair)
    moves = decompose(ids.astype(np.int64), rbe, pbe)
    symbols = [ELEM_LIST[k] for k in ids]
    triple = lambda k, i, j: (k, *sorted((symbols[i], symbols[j]))) if SYMMETRIC[k] else (k, symbols[i], symbols[j])
    return None if moves is None else tuple(sorted(triple(*m) for m in moves))


def hold_out(counts: Counter, total: int) -> set:
    """Draw the held-out signatures.

    Signatures with at least one move and at most :data:`LARGEST` of the
    training steps are eligible.  They are grouped by the decade of their
    training count, and :data:`HOLDOUT` of each group is drawn in a seeded
    order.  A signature is skipped when holding it out would leave one of its
    moves in no kept training signature.

    Parameters
    ----------
    counts : Counter
        Training steps per signature.
    total : int
        Training steps.

    Returns
    -------
    set
        The held-out signatures.
    """
    holders = Counter(t for s in counts for t in set(s))
    eligible = sorted(s for s, c in counts.items() if s and c <= LARGEST * total)
    random.Random(0).shuffle(eligible)
    decades = Counter(int(np.log10(counts[s])) for s in eligible)
    quota = {d: round(HOLDOUT * n) for d, n in decades.items()}
    held = set()
    for s in eligible:
        decade = int(np.log10(counts[s]))
        if quota[decade] > 0 and all(holders[t] > 1 for t in set(s)):
            quota[decade] -= 1
            holders.subtract(set(s))
            held.add(s)
    return held


def features(signatures: list[tuple], vocabulary: dict) -> sparse.csr_matrix:
    """Signatures as indicator rows over ``(move, k)``, one column per k-th copy of a move.

    The dot product of two rows is the size of the multiset intersection, since
    ``min(a, b)`` is the number of ``k`` with ``a >= k`` and ``b >= k``.
    """
    rows, cols = [], []
    for r, s in enumerate(signatures):
        for (t, c) in Counter(s).items():
            rows += [r] * c
            cols += [vocabulary[(t, k)] for k in range(c)]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(signatures), len(vocabulary)))


def nearest(queries: list[tuple], kept: list[tuple]) -> np.ndarray:
    """The smallest multiset distance of each query signature to a kept signature.

    The distance is the size of the symmetric difference, the number of moves
    to add or remove to turn one signature into the other.
    """
    copies = {(t, k) for s in queries + kept for t, c in Counter(s).items() for k in range(c)}
    vocabulary = {key: i for i, key in enumerate(sorted(copies))}
    q, x = features(queries, vocabulary), features(kept, vocabulary)
    size_x = np.array([len(s) for s in kept])
    out = np.zeros(len(queries), dtype=int)
    for start in range(0, len(queries), 256):
        overlap = (q[start:start + 256] @ x.T).toarray()
        size_q = np.array([len(s) for s in queries[start:start + 256]])
        out[start:start + 256] = (size_q[:, None] + size_x[None, :] - 2 * overlap).min(1)
    return out


def fingerprint(reactant: str):
    """The Morgan fingerprint of a reactant, read without its atom map."""
    return _FINGERPRINTS.GetFingerprint(Chem.MolFromSmiles(canonical_match_smiles(reactant)))


_TRAIN_FINGERPRINTS: list = []


def most_similar(reactant: str) -> float:
    """The largest Tanimoto similarity of a reactant to a training reactant."""
    return max(DataStructs.BulkTanimotoSimilarity(fingerprint(reactant), _TRAIN_FINGERPRINTS))


def build_split() -> dict:
    """Signatures of every step, the held-out set, the masks, the test parts and the statistics of the split."""
    global _TRAIN_FINGERPRINTS
    steps = {split: read_steps(os.path.join(DATA_ROOT, f"{split}.txt")) for split in SPLITS}
    sigs = {split: pmap(signature, [s[:2] for s in steps[split]], 256) for split in SPLITS}
    counts = Counter(s for s in sigs["train"] if s is not None)
    held = hold_out(counts, len(sigs["train"]))
    keep = {split: np.array([s not in held for s in sigs[split]]) for split in ("train", "val")}
    np.savez(SPLIT_PATH, **keep)
    rng = random.Random(0)
    pools = {"seen": [i for i, s in enumerate(sigs["test"]) if s and s not in held],
             "held-out": [i for i, s in enumerate(sigs["test"]) if s in held]}
    parts = {p: sorted(rng.sample(pool, min(PART_STEPS, len(pool)))) for p, pool in pools.items()}
    kept = sorted(s for s in counts if s not in held)
    trained = {t for s in kept for t in s}
    held_test = sorted({sigs["test"][i] for i in parts["held-out"]})
    distance = dict(zip(held_test, nearest(held_test, kept).tolist()))
    train_reactants = sorted(set(pmap(canonical_match_smiles, sorted({r for r, _, _ in steps["train"]}), 1024)))
    _TRAIN_FINGERPRINTS = pmap(fingerprint, train_reactants, 1024)
    known = set(train_reactants)
    reactants = {p: [steps["test"][i][0] for i in parts[p]] for p in PARTS}
    return {
        "counts": counts, "held": held, "parts": parts,
        "test": [steps["test"][i] for p in PARTS for i in parts[p]],
        "product": pmap(canonical_match_smiles, [steps["test"][i][1] for p in PARTS for i in parts[p]], 256),
        "signature": {p: [sigs["test"][i] for i in parts[p]] for p in PARTS},
        "pool": {p: len(pool) for p, pool in pools.items()},
        "removed": {split: int((~keep[split]).sum()) for split in keep},
        "sizes": {split: len(steps[split]) for split in SPLITS},
        "distance": distance,
        "covered": float(np.mean([set(sigs["test"][i]) <= trained for i in parts["held-out"]])),
        "similarity": {p: pmap(most_similar, rng.sample(reactants[p], min(SIMILARITY_STEPS, len(reactants[p]))), 4)
                       for p in PARTS},
        "known": {p: float(np.mean([c in known for c in pmap(canonical_match_smiles, reactants[p], 256)]))
                  for p in PARTS},
    }


# ---------------------------------------------------------------------------
# Trainings and predictions
# ---------------------------------------------------------------------------

def train_command(model: str) -> str:
    """The ``train.py`` command of one split model.

    Discrete FlowER takes the data-parallel recipe of Arrow Flow Matching, and
    every other baseline its own settings for Arrow Flow Matching's epochs.
    """
    recipe = {"afm": (), "flower_discrete": tuple(f"++model.{k}={AFM_CONFIG[k]}" for k in RECIPE)}
    overrides = recipe.get(model, (f"++model.max_epochs={AFM_CONFIG.max_epochs}",))
    return (f"python train.py model={model} model_name={model}_nano{SUFFIX} {' '.join(SIZES[model]['nano'])} "
            f"{' '.join(overrides)} +data.split={SPLIT_PATH.relative_to(ROOT)}")


def predict(name: str) -> list[dict]:
    """Predict both parts of the test split with one checkpoint under the paper's protocol."""
    network, collate, cfg = load_model(name, overrides=PAPER_PROTOCOL)
    steps = load_results(NAME, "split.pkl")["test"]
    records: list[dict] = [{} for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, cfg.model.get("eval_batch_size", cfg.eval_batch_size)):
            for i, result in zip(group, network.predict(batch, BUDGET)):
                records[i] = result_record(result, steps[i][0])
            print(f"{name}: {sum(bool(r) for r in records)}/{len(steps)}", flush=True)
    return records


def submit_all() -> None:
    """Submit the split, the ten trainings and predictions, and the report.

    A split already on disk is reused, so that a resubmission trains on the same
    masks as the runs before it.
    """
    split = "" if (output_dir(NAME) / "split.pkl").exists() else submit(
        f"{NAME}_split", ANALYSIS_CPU, "240000", f"python -m scripts.{NAME} {SPLIT_FLAG}\n", cpus=96)
    print(f"Split job: {split or 'reused from disk'}")
    trained = {
        model: submit_multi_gpu(f"{NAME}_{model}_train", train_command(model), AFM_CONFIG.devices, split)
        if model in ("afm", "flower_discrete") else
        submit(f"{NAME}_{model}_train", train_queue(model, "nano"), MEM, train_command(model) + "\n", gres=GPU,
               after=split)
        for model in MODELS
    }
    print(f"Submitted the trainings ({trained})")
    predictions = [
        submit(f"{NAME}_{name}", ANALYSIS_GPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {name}\n",
               gres=GPU, after=after)
        for model in MODELS for name, after in ((model, split), (model + SUFFIX, trained[model]))
    ]
    print(f"Submitted the predictions ({' '.join(predictions)})")
    report = submit(f"{NAME}_report", PLOT, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                    after=":".join(predictions), kind="afterany")
    print(f"Submitted the report ({report})")


# ---------------------------------------------------------------------------
# Follow-up: few-shot adaptation and the diagnosis of the held-out errors
# ---------------------------------------------------------------------------

#: Queues of the short follow-up jobs: any fast partition with a free GPU.
FAST_ANY = ("amdgpufast,h200fast", "4:00:00")


def shots_path(k: int):
    """The masks of the fine-tuning set with ``k`` examples per held-out signature."""
    return output_dir(NAME) / f"shots_{k}.npz"


def shot_masks() -> None:
    """Write the fine-tuning masks for every entry of :data:`SHOTS`.

    Each held-out signature contributes its first ``k`` training steps in a
    seeded order, so the sets are nested.  The same :data:`REPLAY` seen training
    steps are added to every set.  The checkpoint is chosen on the validation
    steps with a held-out signature, the target of the adaptation, which are
    disjoint from the test split.  Forgetting is read on the seen test part.
    """
    sigs = load_results(NAME, "signatures.pkl")["train"]
    held = load_results(NAME, "split.pkl")["held"]
    val = ~np.load(SPLIT_PATH)["val"]
    rng = np.random.default_rng(0)
    groups: dict[tuple, list[int]] = {}
    for i in rng.permutation([i for i, s in enumerate(sigs) if s in held]):
        groups.setdefault(sigs[i], []).append(int(i))
    replay = rng.choice([i for i, s in enumerate(sigs) if s not in held], REPLAY, replace=False)
    for k in SHOTS:
        train = np.zeros(len(sigs), dtype=bool)
        train[[i for group in groups.values() for i in group[:k]]] = True
        train[replay] = True
        np.savez(shots_path(k), train=train, val=val)
        print(f"{k} shots: {int(train.sum()) - REPLAY} examples of {len(groups)} signatures")


def finetune_command(model: str, k: int) -> str:
    """Fine-tune a split model on ``k`` examples per held-out signature with :data:`FEWSHOT`."""
    return (f"python train.py model={model} model_name={model}_nano{SUFFIX}_k{k} {' '.join(SIZES[model]['nano'])} "
            f"+finetune_from=outputs/runs/{model}_nano{SUFFIX}/checkpoints/best.ckpt "
            f"+data.split={shots_path(k).relative_to(ROOT)} {' '.join(FEWSHOT)}")


@torch.no_grad()
def diagnose(name: str) -> list[dict]:
    """The mapped top-1 of every held-out step and, for Arrow Flow Matching, the likelihood of the reference.

    Returns
    -------
    list of dict
        Per held-out step, ``top1`` (mapped top-1 product, empty when there is
        none), ``best`` (log-probability of the most likely sampled trajectory)
        and ``reference`` (exact log-probability of the reference trajectory,
        NaN for a model without one).
    """
    network, collate, cfg = load_model(name, overrides=PAPER_PROTOCOL)
    split = load_results(NAME, "split.pkl")
    steps = split["test"][len(split["parts"]["seen"]):]
    likelihood = name.startswith("afm")
    records: list[dict] = [{} for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, cfg.model.get("eval_batch_size", cfg.eval_batch_size)):
            candidates = network.mapped_candidates(batch, BUDGET)
            ranked = rank_mapped(candidates, network.aggregate, network.hparams.rank_length_penalty)
            reference = network.reference_log_prob(batch).cpu().numpy() if likelihood else np.full(len(group), np.nan)
            for k, i in enumerate(group):
                records[i] = {"top1": ranked[k][0][0] if ranked[k] else "",
                              "best": max(score.logp for _, score in candidates[k]), "reference": float(reference[k])}
            print(f"{name}: {sum(bool(r) for r in records)}/{len(steps)}", flush=True)
    return records


def queued(job: str) -> bool:
    """Whether a job of this name waits or runs in the queue."""
    return job in subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split()


def submit_followup() -> None:
    """Submit the diagnosis of the held-out errors, the few-shot fine-tunings and their predictions, and the report.

    Diagnoses already queued or on disk, and masks already on disk, are reused.
    """
    diagnoses = [submit(f"{NAME}_diagnose_{name}", FAST_ANY, ANALYSIS_MEM,
                        f"python -m scripts.{NAME} {DIAGNOSE_FLAG} {name}\n", gres=GPU)
                 for name in (*(m + SUFFIX for m in FLOW), "afm") if not queued(f"{NAME}_diagnose_{name}")
                 and not (output_dir(NAME) / f"{name}_diagnosis.pkl").exists()]
    masks = "" if shots_path(SHOTS[-1]).exists() else submit(
        f"{NAME}_masks", ANALYSIS_CPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {MASKS_FLAG}\n")
    predictions = []
    for model in PAIR:
        for k in SHOTS:
            tuned = submit(f"{NAME}_{model}_k{k}_train", FAST_ANY, MEM, finetune_command(model, k) + "\n", gres=GPU,
                           after=masks)
            predictions.append(submit(f"{NAME}_{model}_k{k}", FAST_ANY, ANALYSIS_MEM,
                                      f"python -m scripts.{NAME} {RUN_FLAG} {model}{SUFFIX}_k{k}\n", gres=GPU,
                                      after=tuned))
    report = submit(f"{NAME}_report", PLOT, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                    after=":".join(diagnoses + predictions), kind="afterany")
    print(f"Submitted the diagnoses ({' '.join(diagnoses)}), the masks ({masks}), the fine-tunings and their "
          f"predictions ({' '.join(predictions)}) and the report ({report})")


def submit_predictions(experiment: str, names: list[str]) -> None:
    """Rerun the predictions of trained checkpoints of an experiment, and then its report."""
    jobs = [submit(f"{experiment}_{name}", FAST_ANY, ANALYSIS_MEM, f"python -m scripts.{experiment} {RUN_FLAG} {name}\n",
                   gres=GPU) for name in names]
    report = submit(f"{experiment}_report", PLOT, ANALYSIS_MEM, f"python -m scripts.{experiment} {REPORT_ONLY_FLAG}\n",
                    after=":".join(jobs), kind="afterany")
    print(f"Submitted the predictions ({' '.join(jobs)}) and the report ({report})")


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------

#: Axis options shared by every panel.
AXIS = (r"width=6.4cm, height=5.0cm, ymajorgrids=true, grid style={dashed,opacity=0.3}, label style={font=\small}, "
        r"tick label style={font=\scriptsize}, title style={font=\small}, legend style={font=\scriptsize, "
        r"fill=white, fill opacity=0.8, text opacity=1, draw=none, at={(0.97,0.97)}, anchor=north east}")
#: How the two parts of the test split are drawn.
PART_STYLE = {"seen": "ink!45", "held-out": "nogo"}


def shares(values: list[int], bins: range) -> list[float]:
    """The share of ``values`` in each bin, the last bin pooling everything above it."""
    clipped = np.minimum(values, bins[-1])
    return [float(np.mean(clipped == b)) for b in bins]


def bars(values: dict[str, list[float]], bins: range) -> str:
    """pgfplots grouped bars of the two parts over the given bins."""
    return "".join(
        rf"\addplot[ybar, bar width=5pt, bar shift={shift}pt, area legend, fill={PART_STYLE[p]}, draw={PART_STYLE[p]}] "
        rf"coordinates {{" + " ".join(f"({b},{v:.4f})" for b, v in zip(bins, values[p])) + rf"}};\addlegendentry{{{p}}}"
        for p, shift in zip(PARTS, (-3, 3))
    )


def split_report(split: dict) -> None:
    """Why the split is meaningful: the figure and the table."""
    counts, held = split["counts"], split["held"]
    decades = range(int(np.log10(max(counts.values()))) + 1)
    per_decade = {name: [sum(1 for s in counts if s and int(np.log10(counts[s])) == d and (s in held) == flag)
                         for d in decades] for name, flag in (("kept", False), ("held out", True))}
    decade_bars = "".join(
        rf"\addplot[ybar, bar width=5pt, bar shift={shift}pt, area legend, fill={c}, draw={c}] coordinates {{"
        + " ".join(f"({d},{max(n, 0.5)})" for d, n in zip(decades, per_decade[name])) + rf"}};\addlegendentry{{{name}}}"
        for name, c, shift in (("kept", "ink!45", -3), ("held out", "nogo", 3))
    )
    moves = range(1, LONG + 1)
    distances = range(1, FAR + 1)
    edges = np.linspace(0, 1, 21)
    similarity = {p: np.histogram(split["similarity"][p], edges)[0] / len(split["similarity"][p]) for p in PARTS}
    lines = "".join(
        rf"\addplot[color={PART_STYLE[p]}, thick, const plot mark mid] coordinates {{"
        + " ".join(f"({(a + b) / 2:.3f},{v:.4f})" for a, b, v in zip(edges[:-1], edges[1:], similarity[p]))
        + rf"}};\addlegendentry{{{p}}}"
        for p in PARTS
    )
    held_distance = [split["distance"][s] for s in split["signature"]["held-out"]]

    def panel(title: str, xlabel: str, ylabel: str, plots: str, extra: str = "") -> str:
        return rf"\nextgroupplot[title={{{title}}}, xlabel={{{xlabel}}}, ylabel={{{ylabel}}}{extra}]" + plots

    ticks = lambda bins, last: (rf", xtick={{{','.join(map(str, bins))}}}, xticklabels={{"
                                + ",".join([str(b) for b in bins[:-1]] + [rf"$\geq${last}"]) + "}")
    body = (
        r"\begin{tikzpicture}\begin{groupplot}[group style={group size=4 by 1, horizontal sep=52pt}, " + AXIS + "]"
        + panel("(a) Signatures", "training steps per signature", "signatures",
                decade_bars, r", ymode=log, log origin=infty, ymin=0.7, xtick={" + ",".join(map(str, decades))
                + "}, xticklabels={" + ",".join(f"$10^{d}$" for d in decades) + "}")
        + panel("(b) Moves per step", "moves", "share of the test part",
                bars({p: shares([len(s) for s in split["signature"][p]], moves) for p in PARTS}, moves),
                ", ymin=0" + ticks(moves, LONG))
        + panel("(c) Distance to training", "moves to add or remove", "share of the held-out part",
                rf"\addplot[ybar, bar width=8pt, fill=nogo, draw=nogo] coordinates {{"
                + " ".join(f"({d},{v:.4f})" for d, v in zip(distances, shares(held_distance, distances))) + "};",
                ", ymin=0" + ticks(distances, FAR))
        + panel("(d) Reactant similarity", "largest Tanimoto similarity to training", "share of the test part",
                lines, ", ymin=0, xmin=0, xmax=1, legend style={at={(0.03,0.97)}, anchor=north west}")
        + r"\end{groupplot}\end{tikzpicture}"
    )
    caption = (
        r"The move-signature split. The move signature of a step is the multiset of its moves, each written as its "
        r"type and the elements of its two atoms. (a) Signatures of the training split by their number of training "
        rf"steps. In each decade {100 * HOLDOUT:.0f}\% of the signatures are held out, so rare and common signatures "
        rf"are both held out. Signatures of more than {100 * LARGEST:.0f}\% of the training steps are kept. (b) Moves "
        r"per step in the seen and the held-out part of the test split. The held-out part holds more long steps. "
        r"The models trained on the full split measure how much harder the held-out part is by itself. (c) For each held-out test step, the fewest "
        r"moves to add or remove to turn its signature into a training signature. A held-out step is a new "
        r"combination of moves, and panel (c) shows how far it lies from the combinations seen in training. (d) The "
        rf"largest Tanimoto similarity (Morgan fingerprints, radius 2) of {len(split['similarity']['seen']):,} "
        r"reactants of each part to the training reactants. Both parts are about as close to the training "
        r"molecules, so the held-out part differs from training in its mechanism and not in its molecules."
    )
    save_figure(output_dir(NAME) / "split_figure", body, caption, "26cm")

    effective = lambda sigs: float(np.exp(-sum(c / len(sigs) * np.log(c / len(sigs)) for c in Counter(sigs).values())))
    median = {p: float(np.median(split["similarity"][p])) for p in PARTS}
    rows = [
        ("training steps", f"{split['sizes']['train']:,}"),
        ("signatures with at least one move", f"{sum(1 for s in counts if s):,}"),
        ("held-out signatures", f"{len(held):,}"),
        ("training steps removed", f"{split['removed']['train']:,} ({100 * split['removed']['train'] / split['sizes']['train']:.1f}\\%)"),
        ("validation steps removed", f"{split['removed']['val']:,} of {split['sizes']['val']:,}"),
        ("test steps with a held-out signature", f"{split['pool']['held-out']:,}"),
        ("steps predicted, seen and held-out part", f"{len(split['parts']['seen']):,} and {len(split['parts']['held-out']):,}"),
        ("distinct signatures, seen and held-out part",
         f"{len(set(split['signature']['seen'])):,} and {len(set(split['signature']['held-out'])):,}"),
        ("effective number of signatures, seen and held-out part",
         f"{effective(split['signature']['seen']):.0f} and {effective(split['signature']['held-out']):.0f}"),
        ("held-out steps whose every move occurs in a kept training signature", f"{100 * split['covered']:.1f}\\%"),
        ("reactant occurs in training, seen and held-out part",
         f"{100 * split['known']['seen']:.1f}\\% and {100 * split['known']['held-out']:.1f}\\%"),
        ("median largest similarity to training, seen and held-out part",
         f"{median['seen']:.3f} and {median['held-out']:.3f}"),
    ]
    table = (r"\begin{tabular}{@{}lr@{}}\toprule quantity & value \\ \midrule "
             + " ".join(f"{a} & {b} \\\\" for a, b in rows) + r" \bottomrule\end{tabular}")
    caption = (
        r"Counts of the move-signature split. The effective number of signatures is the exponential of the entropy "
        r"of the signature distribution of a part, so a part dominated by few signatures has a small value. A "
        r"reactant occurs in training when its canonical SMILES without atom map is a training reactant. The "
        r"same reactant can enter a seen step in training and a held-out step in test, since a reactant can react "
        r"in several ways."
    )
    save_figure(output_dir(NAME) / "split_table", table, caption, "12cm")


def retention(seen: np.ndarray, held: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Held-out top-1 as a share of seen top-1, with its 95% bootstrap interval over the steps of both parts."""
    rng = np.random.default_rng(seed)
    ratio = (held[rng.integers(0, len(held), (draws, len(held)))].mean(1)
             / seen[rng.integers(0, len(seen), (draws, len(seen)))].mean(1))
    return float(held.mean() / seen.mean()), float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))


def recorded(split: dict) -> list[set]:
    """Every canonical product the three splits record for the reactant of each predicted test step, cached.

    A reactant often reacts in several recorded ways, so a candidate that is not
    the recorded product of its step can still be the product of another
    recorded step of the same reactant.
    """
    path = output_dir(NAME) / "recorded.pkl"
    if path.exists():
        return load_results(NAME, "recorded.pkl")
    wanted = {r for r, _, _ in split["test"]}
    products: dict[str, set] = {r: set() for r in wanted}
    for part in SPLITS:
        for r, p, _ in read_steps(os.path.join(DATA_ROOT, f"{part}.txt")):
            products.get(r, set()).add(p)
    unique = sorted({p for ps in products.values() for p in ps})
    canon = dict(zip(unique, pmap(canonical_match_smiles, unique, 64)))
    out = [{canon[p] for p in products[r]} for r, _, _ in split["test"]]
    save_results(NAME, out, "recorded.pkl")
    return out


def scores(split: dict, name: str, experiment: str = NAME) -> dict:
    """Per-step hits and validity of one checkpoint, per part of the test split, from an experiment's predictions.

    ``top1`` asks for the recorded product of the step and ``branch`` for any
    product recorded for its reactant.  ``unique`` marks the steps whose
    reactant has one recorded product, on which the answer is unambiguous.
    ``conserved`` is the mean of the electron, heavy-atom and proton checks
    over a step's candidates, the conservation pillar of the paper's score.
    """
    records = load_results(experiment, f"{name}.pkl")
    top1 = np.array([r["ranked"][:1] == [g] for r, g in zip(records, split["product"])])
    products = recorded(split)
    branch = np.array([bool(r["ranked"]) and r["ranked"][0] in b for r, b in zip(records, products)])
    unique = np.array([len(b) == 1 for b in products])
    valid = np.array([r["valid"] for r in records])
    conserved = np.array([np.mean(r["conserved"]) for r in records])
    seen = len(split["parts"]["seen"])
    parted = lambda x: {"seen": x[:seen], "held-out": x[seen:]}
    return {"top1": parted(top1), "branch": parted(branch), "valid": parted(valid), "conserved": parted(conserved),
            "unique": parted(unique)}


def result_report(split: dict) -> None:
    """The generalisation figure and table of every model whose two checkpoints have predicted."""
    models = [m for m in MODELS if all((output_dir(NAME) / f"{n}.pkl").exists() for n in (m, m + SUFFIX))]
    full = {m: scores(split, m) for m in models}
    ours = {m: scores(split, m + SUFFIX) for m in models}
    keep = {m: retention(ours[m]["top1"]["seen"], ours[m]["top1"]["held-out"]) for m in models}
    top = max(float(ours[m]["top1"][p].mean()) for m in models for p in PARTS)
    columns = "".join(
        rf"\addplot[ybar, bar width=9pt, bar shift={shift}pt, fill={color(m)}{tint}, draw={color(m)}{pattern(m) * (p == 'held-out')}, "
        rf"forget plot] coordinates {{({k},{ours[m]['top1'][p].mean():.4f})}};"
        for k, m in enumerate(models) for p, shift, tint in (("seen", -5, "!35"), ("held-out", 5, ""))
    )
    labels = "".join(rf"\node[font=\scriptsize, anchor=south] at (axis cs:{k},{ours[m]['top1']['seen'].mean() + 0.01:.4f}) "
                     rf"{{{keep[m][0]:.2f}}};" for k, m in enumerate(models))
    held_distance = np.array([split["distance"][s] for s in split["signature"]["held-out"]])
    distances = range(1, FAR + 1)
    binned = np.minimum(held_distance, FAR)
    lines = "".join(
        rf"\addplot[color={color(m)}, mark={mark(m)}, thick] coordinates {{"
        + " ".join(f"({d},{ours[m]['top1']['held-out'][binned == d].mean():.4f})" for d in distances
                   if (binned == d).sum() >= 30) + rf"}};\addlegendentry{{{DISPLAY_NAMES[m]}}}"
        for m in models
    )
    body = (
        r"\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 1, horizontal sep=60pt}, " + AXIS
        + r", width=8.4cm, height=5.6cm]"
        + rf"\nextgroupplot[title={{(a) Top-1 on the seen (light) and the held-out (dark) part}}, ylabel={{top-1}}, "
          rf"ymin=0, ymax={min(1.0, top + 0.12):.2f}, xtick={{0,...,{len(models) - 1}}}, xticklabels={{"
        + ",".join(DISPLAY_NAMES[m] for m in models)
        + r"}, xticklabel style={rotate=25, anchor=north east, font=\scriptsize}, enlarge x limits=0.15]"
        + columns + labels
        + rf"\nextgroupplot[title={{(b) Held-out top-1 against distance to training}}, xlabel={{moves to add or remove}}, "
          rf"ylabel={{top-1 on the held-out part}}, ymin=0, legend columns=2, "
          rf"legend style={{at={{(0.5,-0.28)}}, anchor=north}}, xtick={{1,...,{FAR}}}, xticklabels={{"
        + ",".join([str(d) for d in distances][:-1] + [rf"$\geq${FAR}"]) + "}]" + lines
        + r"\end{groupplot}\end{tikzpicture}"
    )
    caption = (
        r"Models retrained on the move-signature split and scored under the protocol of the paper's table. (a) "
        r"Top-1 on the seen part, the test steps whose signature occurs in training, and on the held-out part, the "
        r"test steps whose signature was removed from training. The number above each pair is the retention, the "
        r"held-out top-1 as a share of the seen top-1. Arrow Flow Matching and Discrete FlowER share the network, "
        r"the data and the training recipe and differ only in the head. (b) Top-1 on the held-out part against the "
        r"fewest moves to add or remove to turn a step's signature into a training signature, for bins of at least "
        r"30 steps."
    )
    save_figure(output_dir(NAME) / "generalisation", body, caption, "18cm")

    cells = [
        [*(stat for run in (full[m], ours[m]) for stat in (
            bootstrap(run["top1"]["seen"]), bootstrap(run["top1"]["held-out"]),
            retention(run["top1"]["seen"], run["top1"]["held-out"]), bootstrap(run["branch"]["held-out"]))),
         bootstrap(ours[m]["valid"]["held-out"]), bootstrap(ours[m]["conserved"]["held-out"])]
        for m in models
    ]
    rows = ranked_cells(cells, [True] * len(models))
    table = (
        r"\begin{tabular}{@{}lcccccccccc@{}}\toprule & \multicolumn{4}{c}{trained on the full split} & "
        r"\multicolumn{6}{c}{trained on the move-signature split} \\ \cmidrule(lr){2-5}\cmidrule(l){6-11} "
        r"model & seen & held-out & retention & any product & seen & held-out & retention & any product & "
        r"validity & conservation \\ \midrule "
        + " ".join(f"{DISPLAY_NAMES[m]} & " + " & ".join(r) + r" \\" for m, r in zip(models, rows))
        + r" \bottomrule\end{tabular}"
    )
    caption = (
        rf"Top-1 on the {len(split['parts']['seen']):,} seen and the {len(split['parts']['held-out']):,} held-out test "
        r"steps of the move-signature split, for each model trained on the full training split and retrained on the "
        r"split. The retention is the held-out top-1 as a share of the seen top-1. \emph{Any product} is the held-out "
        r"top-1 when a candidate counts as correct if it is any product the data record for the step's reactant. "
        r"Validity and conservation are taken on the held-out part. Conservation is the mean of the electron, "
        r"heavy-atom and proton checks, as in the paper's composite score. For the models trained on the "
        r"full split it measures how hard the held-out steps are when their signatures are seen in training. For "
        r"the retrained models it measures how well a model predicts steps whose combination of moves it has never "
        r"seen. Validity is the share of candidates that parse as molecules. Intervals are 95\% bootstrap "
        r"intervals over steps." + PLACES_NOTE
    )
    save_figure(output_dir(NAME) / "generalisation_table", table, caption, "20cm")


def predicted_signature(pair: tuple[str, str]) -> tuple | None:
    """The signature of a predicted step, None when there is no candidate or no decomposition."""
    return signature(pair) if pair[1] else None


def contains(first: tuple, second: tuple) -> bool:
    """Whether the move multiset ``first`` contains the move multiset ``second``."""
    return not Counter(second) - Counter(first)


#: The kinds of held-out error, in table order, with the test that picks each.
#: A seen signature is compared with the reference signature as a multiset.
ERRORS = (
    ("the reactant", lambda p, t, seen, held: p == ()),
    ("no candidate, or not writable as moves", lambda p, t, seen, held: p is None),
    ("the right signature on other atoms", lambda p, t, seen, held: p == t),
    ("a seen signature with every reference move and more", lambda p, t, seen, held: p in seen and contains(p, t)),
    ("a seen signature with only some reference moves", lambda p, t, seen, held: p in seen and contains(t, p)),
    ("a seen signature sharing some moves", lambda p, t, seen, held: p in seen and bool(Counter(p) & Counter(t))),
    ("a seen signature sharing no move", lambda p, t, seen, held: p in seen),
    ("another held-out signature", lambda p, t, seen, held: p in held),
    ("a signature absent from training", lambda p, t, seen, held: True),
)


def error_kind(predicted: tuple | None, truth: tuple, seen: set, held: set) -> str:
    """The first kind of :data:`ERRORS` a wrong prediction falls into."""
    return next(name for name, test in ERRORS if test(predicted, truth, seen, held))


def diagnosis_report(split: dict) -> None:
    """What the flow models predict when they miss a held-out step, and how likely Arrow Flow Matching finds the reference."""
    names = [n for n in (*(m + SUFFIX for m in FLOW), "afm") if (output_dir(NAME) / f"{n}_diagnosis.pkl").exists()]
    if not names:
        return
    first = len(split["parts"]["seen"])
    steps, truth = split["test"][first:], split["signature"]["held-out"]
    products = split["product"][first:]
    held = split["held"]
    seen = {s for s in split["counts"] if s not in held}
    columns, likelihood = {}, {}
    for name in names:
        records = load_results(NAME, f"{name}_diagnosis.pkl")
        top = pmap(canonical_match_smiles, [r["top1"] for r in records], 64)
        right = np.array([t == g for t, g in zip(top, products)])
        other = np.array([t in b for t, b in zip(top, recorded(split)[first:])]) & ~right
        wrong = np.nonzero(~right)[0]
        predicted = pmap(predicted_signature, [(steps[i][0], records[i]["top1"]) for i in wrong], 64)
        kinds = Counter(error_kind(p, truth[i], seen, held) for p, i in zip(predicted, wrong))
        columns[name] = (right.mean(), {kind: kinds[kind] / len(steps) for kind, _ in ERRORS}, other.mean())
        gap = np.array([r["reference"] - r["best"] for r in records])
        likelihood[name] = (gap, right)
    label = lambda n: DISPLAY_NAMES[max((m for m in MODELS if n.startswith(m)), key=len)] + (
        "" if n.endswith(SUFFIX) else ", full training split")
    rows = ["correct top-1 & " + " & ".join(f"{100 * columns[n][0]:.1f}" for n in names) + r" \\",
            "wrong top-1 that is another product recorded for the reactant & "
            + " & ".join(f"{100 * columns[n][2]:.1f}" for n in names) + r" \\ \midrule"]
    rows += [f"{kind} & " + " & ".join(f"{100 * columns[n][1][kind]:.1f}" for n in names) + r" \\"
             for kind, _ in ERRORS]
    tuned = [n for n in names if n.startswith("afm")]
    rows += [r"\midrule \multicolumn{" + str(len(names) + 1) + r"}{@{}l}{Arrow Flow Matching, reference trajectory} \\"]
    rows += [rf"{text} & " + " & ".join(value(*likelihood[n]) if n in tuned else "" for n in names) + r" \\"
             for text, value in (
                 ("median log-likelihood gap, correct steps", lambda g, r: f"{np.median(g[r]):.2f}"),
                 ("median log-likelihood gap, wrong steps", lambda g, r: f"{np.median(g[~r]):.2f}"),
                 (r"wrong steps with a gap above $-\log 10$", lambda g, r: f"{100 * np.mean(g[~r] > -np.log(10)):.1f}"),
                 ("wrong steps with a gap above zero", lambda g, r: f"{100 * np.mean(g[~r] > 0):.1f}"),
             )]
    table = (r"\begin{tabular}{@{}l" + "r" * len(names) + r"@{}}\toprule share of held-out steps (\%) & "
             + " & ".join(rf"\rotatebox{{60}}{{{label(n)}}}" for n in names) + r" \\ \midrule "
             + " ".join(rows) + r" \bottomrule\end{tabular}")
    caption = (
        rf"What the flow models predict on the {len(steps):,} held-out test steps of the move-signature split, by the "
        r"signature of their top-1 candidate. A wrong top-1 falls into the first kind that fits it. A seen signature "
        r"occurs in training, and it is compared with the reference signature move by move. "
        r"The last rows compare, for Arrow Flow Matching, the exact log-likelihood of the reference trajectory with "
        r"that of the most likely of the ten sampled trajectories. A gap above zero means that the model gives the "
        r"reference more probability than anything it sampled. The top-1 is drawn anew here, so its accuracy can "
        r"differ slightly from the main table."
    )
    save_figure(output_dir(NAME) / "diagnosis_table", table, caption, "14cm")


def fewshot_report(split: dict) -> None:
    """Held-out and seen top-1 of the controlled pair against the examples per held-out signature.

    Panel (a) takes every step, panel (b) only the steps whose reactant has one
    recorded product, where no choice between recorded reactions is involved.
    """
    budget = (0, *SHOTS)
    run = lambda m, k: m + SUFFIX + (f"_k{k}" if k else "")
    ready = {m: [k for k in budget if (output_dir(NAME) / f"{run(m, k)}.pkl").exists()] for m in PAIR}
    hits = {(m, k): scores(split, run(m, k)) for m in PAIR for k in ready[m]}
    stats = {(m, k, only): {p: bootstrap(h["top1"][p][h["unique"][p] | (not only)]) for p in PARTS}
             for (m, k), h in hits.items() for only in (False, True)}

    def lines(only: bool, legend: bool) -> str:
        return "".join(
            rf"\addplot[color={color(m)}, mark={mark(m)}, thick{', densely dashed' if p == 'seen' else ''}, "
            rf"error bars/.cd, y dir=both, y explicit] coordinates {{"
            + " ".join(f"({budget.index(k)},{stats[m, k, only][p][0]:.4f}) +- "
                       f"(0,{(stats[m, k, only][p][2] - stats[m, k, only][p][1]) / 2:.4f})" for k in ready[m])
            + "};" + (rf"\addlegendentry{{{DISPLAY_NAMES[m]}, {p}}}" if legend else "")
            for m in PAIR for p in PARTS
        )

    panel = lambda title, only: (
        rf"\nextgroupplot[title={{{title}}}, xlabel={{examples per held-out signature}}, ylabel={{top-1}}, "
        rf"ymin=0, ymax=1, xtick={{0,...,{len(budget) - 1}}}, xticklabels={{{','.join(map(str, budget))}}}]"
        + lines(only, not only))
    body = (
        r"\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 1, horizontal sep=50pt}, " + AXIS
        + r", width=8cm, height=6cm, legend style={at={(0.97,0.03)}, anchor=south east}]"
        + panel("(a) All steps", False) + panel("(b) Steps whose reactant has one recorded product", True)
        + r"\end{groupplot}\end{tikzpicture}"
    )
    caption = (
        r"Few-shot adaptation to the held-out signatures of the move-signature split. Each model trained on the split "
        rf"is fine-tuned on $k$ training steps of each held-out signature together with {REPLAY:,} replayed seen steps, "
        r"with one recipe for both models, and $k = 0$ is the model before fine-tuning. Solid lines give the top-1 on "
        r"the held-out part and dashed lines on the seen part, with 95\% bootstrap intervals. The checkpoint is chosen "
        r"by the loss on the validation steps with a held-out signature, which are disjoint from the test steps. (a) "
        r"Every step. (b) Only the steps whose reactant has one product recorded in the data. On the other steps the "
        r"reactant reacts in several recorded ways, and the top-1 also measures which of them a model ranks first."
    )
    save_figure(output_dir(NAME) / "fewshot", body, caption, "17cm")


def report() -> None:
    """Every figure and table from what is on disk."""
    split = load_results(NAME, "split.pkl")
    split_report(split)
    result_report(split)
    diagnosis_report(split)
    fewshot_report(split)


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == [SPLIT_FLAG]:
        split = build_split()
        save_results(NAME, split, "split.pkl")
        split_report(split)
    elif args[:1] == [RUN_FLAG]:
        save_results(NAME, predict(args[1]), f"{args[1]}.pkl")
    elif args[:1] == [DIAGNOSE_FLAG]:
        save_results(NAME, diagnose(args[1]), f"{args[1]}_diagnosis.pkl")
    elif args[:1] == [MASKS_FLAG]:
        shot_masks()
    elif args[:1] == [FOLLOWUP_FLAG]:
        submit_followup()
    elif args[:1] == [REPREDICT_FLAG]:
        submit_predictions(NAME, [*MODELS, *(m + SUFFIX for m in MODELS),
                                  *(m + SUFFIX + f"_k{k}" for m in PAIR for k in SHOTS)])
    elif args[:1] == [REPORT_ONLY_FLAG]:
        report()
    else:
        submit_all()


if __name__ == "__main__":
    main()
