"""Probabilities of alternative mechanisms, each model scoring the same alternatives.

Paper outputs
-------------
* Table 23, the alternatives of a step and the arrows of wrong top-1 mechanisms.
* The ``first wrong arrow found / calibration error`` row of Table 5.

Both models score the same alternatives with their own probability: Arrow Flow
Matching the exact probability of the product's trajectory along the order it is
trained on, and Discrete FlowER the probability the last head of each of its ten
chains gives the product's matrix, averaged over the chains
(:func:`scripts.utils.denoised`).  Discrete FlowER + filter + resample, the third
model, scores the same alternatives with the first ten of :data:`FILTER_DRAWS`
chains that pass the filter.  On the random test steps of the analysis subset:

* *Proposed alternatives*.  The alternatives of a step are the recorded product and
  every valid and conserving product among the ten candidates of either model.
  Each model's probability, divided by its sum over the alternatives, should rank
  the recorded product first, separate it from the others (AUROC) and be
  calibrated (expected calibration error).
* *The doubtful arrow*.  On a step whose top-1 product is wrong, the moves of that
  product's decomposition are scored one by one: by Arrow Flow Matching as the
  probability of each decision of its trajectory, and by Discrete FlowER as the sum
  of the log-probabilities its chains give the entries that the move changes.  The
  least probable move should be the first move that the recorded mechanism does not
  contain.

On reactants of the test split recorded with several products, *competing
outcomes*: each model's probability over the recorded products, divided by its
sum, against the share of the records that give each product.

The steps and the reactants are split into :data:`SHARDS` parts, one GPU job each.

Run from the repository root::

    python -m scripts.experiment_11                 # every missing shard
    python -m scripts.experiment_11 --run 2         # one shard (inside a job)
    python -m scripts.experiment_11 --report-only   # the tables

Outputs in ``outputs/experiment_11``: one pickle per shard and ``tables.md``.
"""
import os
import random
import sys
from collections import Counter

import numpy as np
import torch
from scipy.special import logsumexp

from arrow_flow_matching.chem import canonical_match_smiles, product_mapped_smiles_from_be
from data import read_steps
from arrow_flow_matching.recon import canonicalize, passes, reconstruct
from scripts.experiment_9 import ranked, steps_of
from scripts.experiment_5 import FAST_ANY
from scripts.utils import (
    AFM, ANALYSIS_MEM, BUDGET, DATA_ROOT, FILTER, FILTER_DRAWS, GPU, ORDER_FLAG, PAPER_PROTOCOL, REPORT_ONLY_FLAG,
    RUN_FLAG, VARIANT, auroc, autocast, batches, candidate_flags, denoised, ece, load_model, load_results, markdown,
    output_dir, pmap, queued, save_markdown, save_results, step_matrices, submit, trajectories,
)

NAME = "experiment_11"
#: The output folder, :data:`NAME` with the variant of Arrow Flow Matching it reads.
OUT = NAME + VARIANT
MODELS = ("afm", "flower_discrete", "flower_discrete" + FILTER)
#: The models that propose the alternatives.
PROPOSERS = MODELS[:2]
#: Reactants with several recorded products scored, drawn with a seed.
GROUPS = 2000
#: Parts the steps and the reactants are split into, one job each.
SHARDS = 4


def by_frequency(names: list[str]) -> list[str]:
    """The distinct products of some candidates, ranked by frequency as in the paper."""
    return ranked(names, [0.0] * len(names), [1] * len(names))


def padded(pair: tuple[str, str], n: int) -> np.ndarray:
    """The bond--electron matrix of a mapped product, padded to ``n`` atoms."""
    product = step_matrices(*pair)[2]
    out = np.zeros((n, n), dtype=np.int64)
    out[:len(product), :len(product)] = product
    return out


@torch.no_grad()
def flower_scores(network, collate, size: int, steps: list, alternatives: list[list[str]],
                  filtered: bool = False) -> tuple[list, list]:
    """Discrete FlowER's candidates of every step, and its log-probability and entry log-probabilities of each alternative.

    A ``filtered`` model draws :data:`FILTER_DRAWS` chains per step and keeps the first
    :data:`BUDGET` that pass the filter, as Discrete FlowER + filter + resample does.

    Returns
    -------
    tuple of list
        Per step, the mapped candidates of its chains, and per alternative the log
        of the probability averaged over the chains and the ``(n, n)`` entry log-probabilities.
    """
    mapped, scores = [[] for _ in steps], [[] for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, size):
            matrices, found, paths = network.sample_chains(batch, FILTER_DRAWS if filtered else BUDGET)
            found = reconstruct(batch["reactant_mols"], matrices, found, product_mapped_smiles_from_be)
            kept = [[c for c, ok in enumerate(passes(r, f)) if ok or not filtered][:BUDGET]
                    for r, f in zip(batch["reactants"], found)]
            found = [[f[c] for c in k] for f, k in zip(found, kept)]
            paths = [[p[c] for c in k] for p, k in zip(paths, kept)]
            n = batch["atom_ids"].shape[1]
            ends = [torch.as_tensor(np.stack([padded((steps[i][0], m), n) for m in alternatives[i]]),
                    device=batch["atom_ids"].device) for i in group]
            for k, (i, (joint, entries)) in enumerate(zip(group, denoised(network, batch, paths, ends))):
                size_i = int(batch["lengths"][k])
                mapped[i] = [m for m, _ in found[k]]
                scores[i] = [(float(logsumexp(joint[:, j]) - np.log(len(joint))), entries[j, :size_i, :size_i])
                             for j in range(len(alternatives[i]))]
            print(f"flower_discrete: {sum(map(bool, mapped))}/{len(steps)}", flush=True)
    return mapped, scores


@torch.no_grad()
def afm_candidates(network, collate, size: int, steps: list) -> list[list[str]]:
    """The mapped candidates Arrow Flow Matching draws for every step."""
    out = [[] for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, size):
            for i, found in zip(group, network.mapped_candidates(batch, BUDGET)):
                out[i] = [m for m, _ in found]
            print(f"afm: {sum(map(bool, out))}/{len(steps)}", flush=True)
    return out


def distinct(pairs: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """The first mapped product of each distinct canonical product among ``(canonical, mapped)`` pairs."""
    first = dict(reversed(pairs))
    names = list(dict.fromkeys(c for c, _ in pairs))
    return names, [first[c] for c in names]


def competing() -> list[tuple[str, str, list[str], list[str], list[int]]]:
    """Reactants of the test split recorded with several products: tag, canonical and mapped products and counts."""
    steps = read_steps(os.path.join(DATA_ROOT, "test.txt"))
    canonical = pmap(canonical_match_smiles, [s[1] for s in steps], 256)
    groups = {}
    for s, c in zip(steps, canonical):
        groups.setdefault(s[0], []).append((c, s[1], s[2]))
    several = sorted(r for r, g in groups.items() if len({c for c, _, _ in g}) > 1)
    picked = sorted(random.Random(0).sample(several, min(GROUPS, len(several))))
    out = []
    for r in picked:
        counts = Counter(c for c, _, _ in groups[r])
        names, mapped = distinct([(c, m) for c, m, _ in groups[r]])
        out.append((r, groups[r][0][2], names, mapped, [counts[c] for c in names]))
    return out


def compute(shard: int) -> dict:
    """Both models' scores of the proposed alternatives, of the moves of their wrong top-1 products and of competing
    outcomes, on every :data:`SHARDS`-th step and reactant from ``shard``."""
    steps, products = (x[shard::SHARDS] for x in steps_of("afm"))
    afm, afm_collate, afm_cfg = load_model(AFM, overrides=PAPER_PROTOCOL)
    flower, flower_collate, flower_cfg = load_model("flower_discrete", overrides=PAPER_PROTOCOL)
    afm_size = afm_cfg.model.get("eval_batch_size", afm_cfg.eval_batch_size)
    flower_size = flower_cfg.model.get("eval_batch_size", flower_cfg.eval_batch_size)

    drawn = {"afm": afm_candidates(afm, afm_collate, afm_size, steps)}
    # Discrete FlowER's chains are drawn once to propose its candidates and once more to score the alternatives.
    drawn["flower_discrete"] = flower_scores(flower, flower_collate, flower_size, steps, [[s[1]] for s in steps])[0]
    names = {m: canonicalize(drawn[m]) for m in PROPOSERS}
    flags = {m: pmap(candidate_flags, [(s[0], c) for s, c in zip(steps, names[m])], 16) for m in PROPOSERS}
    pools = [distinct([(p, s[1])] + [(c, x) for m in PROPOSERS
                                    for c, x, f in zip(names[m][i], drawn[m][i], flags[m][i]) if all(f)])
             for i, (s, p) in enumerate(zip(steps, products))]
    alternatives = [mapped for _, mapped in pools]
    filtered = flower_scores(flower, flower_collate, flower_size, steps, alternatives, filtered=True)
    names[MODELS[2]] = canonicalize(filtered[0])
    flower_logp = {MODELS[1]: flower_scores(flower, flower_collate, flower_size, steps, alternatives)[1],
                   MODELS[2]: filtered[1]}
    print(f"{sum(map(len, alternatives))} alternatives scored by Discrete FlowER", flush=True)
    pairs = [(s[0], m, s[2]) for s, group in zip(steps, alternatives) for m in group]
    moves, decisions = trajectories(afm, afm_collate, pairs, afm_size)
    bounds = np.cumsum([0] + [len(g) for g in alternatives])
    print("alternatives scored by Arrow Flow Matching", flush=True)

    # A filtered step whose chains all fail has no top-1 product.
    top1 = {m: [next(iter(by_frequency(c)), "") for c in names[m]] for m in MODELS}
    # Only the entries of a wrong top-1 product of Discrete FlowER are read, by the doubtful-arrow question.
    entries = {m: [scores[pool[0].index(t)][1] if t != p and t in pool[0] else np.zeros((0, 0))
                   for scores, pool, t, p in zip(flower_logp[m], pools, top1[m], products)] for m in MODELS[1:]}
    groups = competing()[shard::SHARDS]
    print(f"{len(groups)} reactants with competing outcomes", flush=True)
    group_pairs = [(r, m, tag) for r, tag, _, mapped, _ in groups for m in mapped]
    group_bounds = np.cumsum([0] + [len(g[3]) for g in groups])
    group_afm = [float(d.sum()) for d in trajectories(afm, afm_collate, group_pairs, afm_size)[1]]
    group_flower = {m: flower_scores(flower, flower_collate, flower_size,
                                     [(r, mapped[0], tag) for r, tag, _, mapped, _ in groups],
                                     [mapped for _, _, _, mapped, _ in groups], filtered=m == MODELS[2])[1]
                    for m in MODELS[1:]}
    return {
        "product": products, "top1": top1,
        "alternatives": [n for n, _ in pools],
        "afm": [[float(d.sum()) for d in decisions[a:b]] for a, b in zip(bounds[:-1], bounds[1:])],
        "afm_moves": [moves[a:b] for a, b in zip(bounds[:-1], bounds[1:])],
        "afm_decisions": [decisions[a:b] for a, b in zip(bounds[:-1], bounds[1:])],
        **{m: [[lp for lp, _ in s] for s in flower_logp[m]] for m in MODELS[1:]},
        "entries": entries,
        "groups": {"counts": [g[4] for g in groups],
                   "afm": [group_afm[a:b] for a, b in zip(group_bounds[:-1], group_bounds[1:])],
                   **{m: [[lp for lp, _ in s] for s in group_flower[m]] for m in MODELS[1:]}},
    }


def normalised(logp: list[float]) -> np.ndarray:
    """Log-probabilities divided by their sum, zero everywhere when every one is ``-inf``."""
    logp = np.array(logp)
    return np.exp(logp - logsumexp(logp)) if np.isfinite(logp).any() else np.zeros(len(logp))


def proposed(results: dict, model: str) -> dict:
    """Ranking, AUROC and calibration of a model's probability over the proposed alternatives of every step with two or more."""
    rows = [i for i, a in enumerate(results["alternatives"]) if len(a) > 1]
    confidence = [normalised(results[model][i]) for i in rows]
    right = [np.arange(len(c)) == 0 for c in confidence]
    flat, hits = np.concatenate(confidence), np.concatenate(right)
    return {"steps": len(rows), "alternatives": float(np.mean([len(c) for c in confidence])),
            "first": float(np.mean([c[0] > c[1:].max() for c in confidence])),
            "auroc": auroc(flat, hits), "ece": ece(flat, hits)}


def move_scores(results: dict, model: str, i: int, j: int) -> np.ndarray:
    """The score of every move of the top-1 alternative ``j`` of step ``i``: a decision of its trajectory, or its entries."""
    moves = results["afm_moves"][i][j]
    if model == "afm":
        return results["afm_decisions"][i][j][:len(moves)]
    entries = results["entries"][model][i]
    return np.array([entries[a, a] + entries[b, b] + entries[a, b] for _, a, b in moves])


def first_wrong(moves: np.ndarray, recorded: np.ndarray) -> int:
    """The position of the first move the recorded moves do not contain, or -1."""
    left = Counter(map(tuple, recorded.tolist()))
    for k, move in enumerate(map(tuple, moves.tolist())):
        if left[move] == 0:
            return k
        left[move] -= 1
    return -1


def doubtful(results: dict, model: str) -> dict:
    """On the wrong top-1 products with a move outside the recorded ones, how often the least probable move is the first such move."""
    found, chance = [], []
    for i, (top, product) in enumerate(zip(results["top1"][model], results["product"])):
        if top == product or top not in results["alternatives"][i]:
            continue
        j = results["alternatives"][i].index(top)
        moves = results["afm_moves"][i][j]
        wrong = first_wrong(moves, results["afm_moves"][i][0])
        if wrong < 0 or len(moves) < 2:
            continue
        found.append(int(np.argmin(move_scores(results, model, i, j))) == wrong)
        chance.append(1 / len(moves))
    return {"steps": len(found), "least probable is first wrong": float(np.mean(found)), "chance": float(np.mean(chance))}


def outcomes(results: dict, model: str) -> dict:
    """Distance between a model's probability over competing recorded products and the share of records of each.

    Whether the most probable product is the most recorded one is read on the
    reactants with one most recorded product.
    """
    distance, agree = [], []
    for counts, logp in zip(results["groups"]["counts"], results["groups"][model]):
        share = np.array(counts) / sum(counts)
        p = normalised(logp)
        distance.append(0.5 * np.abs(p - share).sum())
        agree += [np.argmax(p) == np.argmax(share)] * int((share == share.max()).sum() == 1)
    return {"reactants": len(distance), "total variation": float(np.mean(distance)),
            "with one most recorded": len(agree), "most probable is most recorded": float(np.mean(agree))}


def report(results: dict) -> None:
    """The three tables, one row per model."""
    text = ""
    for title, fn in (("Proposed alternatives", proposed), ("The doubtful arrow", doubtful),
                      ("Competing recorded outcomes", outcomes)):
        rows = [fn(results, m) for m in MODELS]
        text += f"\n### {title}\n\n" + markdown(["model", *rows[0]], [[m, *(f"{v:.4f}" if isinstance(v, float) else
                                                                           f"{v:,}" for v in r.values())]
                                                                      for m, r in zip(MODELS, rows)])
    save_markdown(OUT, "tables.md", text)
    print(text)


def merged(parts: list[dict]) -> dict:
    """The results of the shards as one, every list concatenated."""
    return {k: merged([p[k] for p in parts]) if isinstance(parts[0][k], dict) else [x for p in parts for x in p[k]]
            for k in parts[0]}


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        save_results(OUT, compute(int(sys.argv[2])), f"shard{sys.argv[2]}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report(merged([load_results(OUT, f"shard{k}.pkl") for k in range(SHARDS)]))
        return
    waiting = queued()
    for k in range(SHARDS):
        if (output_dir(OUT) / f"shard{k}.pkl").exists() or f"{OUT}_{k}" in waiting:
            continue
        job = submit(f"{OUT}_{k}", (FAST_ANY[0] + ",gpufast", FAST_ANY[1]), ANALYSIS_MEM,
                     f"python -m scripts.{NAME} {RUN_FLAG} {k} {ORDER_FLAG * bool(VARIANT)}\n", gres=GPU)
        print(f"Submitted shard {k} as job {job}")


if __name__ == "__main__":
    main()
