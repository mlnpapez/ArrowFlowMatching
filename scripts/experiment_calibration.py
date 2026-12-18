"""R15. Calibration of the alternative products, by each model's own probability.

Each model draws ten candidates per step under the paper's protocol, on the steps
of every condition of ``experiment_budget``.  Every distinct product of a step is
an alternative, and each model scores its alternatives two ways.

* *Frequency*, the share of the ten draws that give the product, as the paper ranks.
* *Model probability*.  For Arrow Flow Matching, the exact probability of the
  product's trajectory along the order the model is trained on, the sum of the
  log-probabilities of its moves and its stop
  (:meth:`models.afm.ArrowFlowMatching.reference_log_prob`), summed over the
  distinct matrices that give the product.  Discrete FlowER has no exact
  probability of an end state, which sums over every chain that reaches it.  Its
  model probability is the probability the last head of each chain gives the
  product's matrix, averaged over the ten chains, the denoiser's own estimate of
  its distribution.

Discrete FlowER is also scored after the filter, its alternatives restricted to the
candidates that are valid and conserving.  The report ranks the alternatives by
each score and reads how well the score, divided by its sum over the step's
alternatives, is calibrated (expected calibration error over all alternatives)
and separates the recorded product from the others (AUROC over all alternatives).

Run from the repository root::

    python -m scripts.experiment_calibration                       # every missing job
    python -m scripts.experiment_calibration --run afm_g8          # one job (inside a job)
    python -m scripts.experiment_calibration --report-only         # the tables

Outputs in ``outputs/experiment_calibration``: one pickle per job and ``tables.md``.
"""
import math
import sys

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import rankdata

from chem import product_mapped_smiles_from_be
from models.afm import decompose
from models.recon import canonicalize, reconstruct
from scripts.experiment_budget import CONDITIONS, LENGTH, steps_of
from scripts.experiment_g8 import FAST_ANY
from scripts.utils import (
    ANALYSIS_MEM, BUDGET, GPU, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, autocast, batches, candidate_flags,
    family, load_model, load_results, markdown, output_dir, pmap, queued, save_markdown, save_results,
    step_matrices, submit,
)

NAME = "experiment_calibration"
MODELS = ("afm", "flower_discrete")
#: Bins of the expected calibration error.
BINS = 10


def decomposable(pair: tuple[str, str]) -> bool:
    """Whether the change from a reactant to a mapped candidate splits into moves."""
    ids, rbe, pbe = step_matrices(*pair)
    return decompose(ids.astype(np.int64), rbe, pbe) is not None


def merged(names: list[str], logp: list[float]) -> dict[str, float]:
    """The log of the summed probabilities of the distinct matrices that give each product."""
    out = {}
    for name, value in zip(names, logp):
        out.setdefault(name, []).append(value)
    return {name: float(logsumexp(values)) for name, values in out.items()}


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


def exact(network, collate, steps: list, candidates: list[list[str]], size: int) -> list[dict[str, float]]:
    """Per step, the exact log-probability Arrow Flow Matching gives each distinct product of its candidates."""
    distinct = [sorted(set(c)) for c in candidates]
    pairs = [(s[0], m, s[2]) for s, group in zip(steps, distinct) for m in group]
    logp = [float(d.sum()) for d in trajectories(network, collate, pairs, size)[1]]
    names = canonicalize(distinct)
    bounds = np.cumsum([0] + [len(g) for g in distinct])
    return [merged(n, logp[a:b]) for n, a, b in zip(names, bounds[:-1], bounds[1:])]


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


def unique_ends(paths: list[torch.Tensor], size: int) -> list[int]:
    """The chains whose endpoint matrix, over the step's ``size`` atoms, no earlier chain of the step reached."""
    seen, out = set(), []
    for k, p in enumerate(paths):
        key = p[-1, :size, :size].cpu().numpy().tobytes()
        out += [k] * (key not in seen)
        seen.add(key)
    return out


@torch.no_grad()
def compute(key: str) -> dict:
    """The candidates of one model on the steps of one condition, with their flags and model probabilities."""
    network, collate, cfg = load_model(key, overrides=PAPER_PROTOCOL)
    steps, products = steps_of(key)
    size = cfg.model.get("eval_batch_size", cfg.eval_batch_size)
    mapped = [[] for _ in steps]
    probability = [{} for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, size):
            if family(key) == "afm":
                for i, found in zip(group, network.mapped_candidates(batch, BUDGET)):
                    mapped[i] = [m for m, _ in found]
                continue
            matrices, scores, paths = network.sample_chains(batch, BUDGET)
            found = reconstruct(batch["reactant_mols"], matrices, scores, product_mapped_smiles_from_be)
            endpoints = [torch.stack([p[-1] for p in chains]) for chains in paths]
            for k, (i, (lp, _)) in enumerate(zip(group, denoised(network, batch, paths, endpoints))):
                mapped[i] = [m for m, _ in found[k]]
                ends = unique_ends(paths[k], int(batch["lengths"][k]))
                names = canonicalize([[mapped[i][e] for e in ends]])[0]
                # The mean over the chains of the probability each gives the endpoint.
                per_end = logsumexp(lp[:, ends], axis=0) - np.log(BUDGET)
                probability[i] = merged(names, per_end.tolist())
            print(f"{key}: {sum(map(bool, mapped))}/{len(steps)}", flush=True)
    if family(key) == "afm":
        probability = exact(network, collate, steps, mapped, size)
    canonical = canonicalize(mapped)
    return {"product": products, "canonical": canonical, "probability": probability,
            "flags": pmap(candidate_flags, [(s[0], c) for s, c in zip(steps, canonical)], 16)}


def alternatives(result: dict, i: int, filtered: bool) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The distinct products of a step in generation order, their frequency and their model log-probability."""
    names = [n for n, f in zip(result["canonical"][i], result["flags"][i]) if all(f) or not filtered]
    distinct = list(dict.fromkeys(names))
    return (distinct, np.array([names.count(n) for n in distinct], dtype=float),
            np.array([result["probability"][i].get(n, -np.inf) for n in distinct]))


def auroc(score: np.ndarray, right: np.ndarray) -> float:
    """The probability that a right alternative outscores a wrong one, ties counting half."""
    r = rankdata(score)
    n1, n0 = right.sum(), (~right).sum()
    return float((r[right].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(confidence: np.ndarray, right: np.ndarray) -> float:
    """Expected calibration error over :data:`BINS` equal bins of the confidence."""
    bins = np.minimum((confidence * BINS).astype(int), BINS - 1)
    return float(sum(abs(confidence[bins == b].mean() - right[bins == b].mean()) * (bins == b).mean()
                     for b in np.unique(bins)))


def scored(result: dict, filtered: bool, by: str) -> dict:
    """Top-1 and top-5 when ranked by one score, and its calibration and AUROC over every alternative.

    The calibration is read twice, of the score divided by its sum over the step's
    alternatives, and of the score as it is, a probability of the product.
    """
    ranks, confidence, raw, right, mass = [], [], [], [], []
    for i, product in enumerate(result["product"]):
        names, frequency, logp = alternatives(result, i, filtered)
        score = frequency if by == "frequency" else np.exp(logp)
        # A stable sort keeps generation order among ties, as the paper's ranking does.
        order = np.argsort(-score, kind="stable")
        ranks.append([names[k] for k in order].index(product) if product in names else BUDGET)
        confidence += (score / score.sum()).tolist() if score.sum() > 0 else [0.0] * len(names)
        raw += (score / BUDGET if by == "frequency" else score).tolist()
        right += [n == product for n in names]
        mass.append(float(np.exp(logp).sum()))
    ranks, confidence, right = np.array(ranks), np.array(confidence), np.array(right)
    return {"top1": float(np.mean(ranks == 0)), "top5": float(np.mean(ranks < 5)), "ece": ece(confidence, right),
            "ece_raw": ece(np.array(raw), right),
            "auroc": auroc(confidence, right), "mass": float(np.mean(mass))}


#: The rows of every condition: label, model, whether filtered, and the score.
ROWS = (("Arrow Flow Matching, frequency", "afm", False, "frequency"),
        ("Arrow Flow Matching, exact probability", "afm", False, "probability"),
        ("Discrete FlowER, frequency", "flower_discrete", False, "frequency"),
        ("Discrete FlowER, last-head probability", "flower_discrete", False, "probability"),
        ("Discrete FlowER + filter, frequency", "flower_discrete", True, "frequency"),
        ("Discrete FlowER + filter, last-head probability", "flower_discrete", True, "probability"))


def report() -> None:
    """Per condition, the ranking, calibration and AUROC of every score."""
    folder = output_dir(NAME)
    text = ""
    for suffix, condition in CONDITIONS.items():
        loaded = {m: load_results(NAME, f"{m}{suffix}.pkl") for m in MODELS if (folder / f"{m}{suffix}.pkl").exists()}
        rows = [[label, *(f"{s[c]:.4f}" for c in ("top1", "top5", "ece", "ece_raw", "auroc", "mass"))]
                for label, model, filtered, by in ROWS if model in loaded
                for s in [scored(loaded[model], filtered, by)]]
        text += (f"\n### {condition}\n\n" + markdown(
            ["score", "top-1", "top-5", "ECE", "ECE, unnormalised", "AUROC", "summed model probability"], rows)) * bool(rows)
    save_markdown(NAME, "tables.md", text)
    print(text)


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        save_results(NAME, compute(sys.argv[2]), f"{sys.argv[2]}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    waiting = queued()
    for key in [f"{m}{c}" for c in CONDITIONS if c != LENGTH for m in MODELS]:
        if (output_dir(NAME) / f"{key}.pkl").exists() or f"{NAME}_{key}" in waiting:
            continue
        job = submit(f"{NAME}_{key}", FAST_ANY, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {key}\n", gres=GPU)
        print(f"Submitted {key} as job {job}")


if __name__ == "__main__":
    main()
