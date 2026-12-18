"""R4. Arrows decomposed after the fact, the control the reviews ask for Table 3.

On the chemist-arrow test steps of ``experiment_i1``, the change from the reactant
to a product is factorised into arrows exactly as the move bridge factorises a
training step (:func:`scripts.utils.change_moves`).  This is done for

* the recorded product, the oracle that tells how often the endpoints alone
  determine the chemist's arrows;
* the top-1 candidate of Discrete FlowER and of Continuous FlowER under the
  paper's protocol, read from the dump;
* :data:`SAMPLES` chains of each FlowER model per step, so that the mechanisms
  decomposed from its sampled endpoints can be ranked by frequency, and the
  chemist's is *first* when no other mechanism comes back more often and *drawn*
  when it comes back at all.

Both are done for every run of Table 3 (:data:`RUNS`), each FlowER model as
trained and fine-tuned, for every seed of :data:`scripts.utils.ARROW_SEEDS`, and
the last table gives the decomposed rows of Table 3 as the mean over the seeds.
Every run is also read with the filter and resampling of the paper's table: its
top-1 candidate from the filtered dump, and its samples the first :data:`SAMPLES`
chains that pass the filter among :data:`DRAW_RATIO` times as many.  A job keeps
the runs already in the stored results and computes the others.

Arrow Flow Matching is read from ``experiment_i1``, as trained, seed 0.  A step
whose chemist's arrows differ from the oracle's has an endpoint that does not
determine its arrows, and those steps are reported on their own.

Run from the repository root::

    python -m scripts.experiment_posthoc                 # submit
    python -m scripts.experiment_posthoc --report-only   # the tables

Outputs in ``outputs/experiment_posthoc``: ``results.pkl`` and ``tables.md``.
"""
from collections import Counter

import numpy as np
import torch

from chem import canonical_match_smiles
from scripts.experiment_g8 import FAST_ANY
from scripts.experiment_i1 import TABLE_VARIANT, exact, hashable, measures, rank
from models.recon import passes
from scripts.utils import (
    ARROW_SEEDS, BUDGET, CHEMIST_GROUPS, FILTER, FILTER_DRAWS, GPU, PAPER_PROTOCOL, autocast, batches, change_moves, chemist_form, experiment,
    finetuned, load_dump, load_model, load_results, load_truth, markdown, pmap, save_markdown, seeded, step_matrices,
    output_dir, top1_mapped,
)

NAME = "experiment_posthoc"
SAMPLES = 100
MODELS = ("flower_discrete", "flower")
LABELS = {"flower_discrete": "Discrete FlowER", "flower": "Continuous FlowER"}
#: The runs of Table 3 per model, as trained and fine-tuned.
TABLE_KEYS = {model: (model, finetuned(model, TABLE_VARIANT)) for model in MODELS}
#: Every run decomposed, each key of :data:`TABLE_KEYS` with every seed.
#: The variants of every run, as decoded in the paper and filtered and resampled.
TAILS = ("", FILTER)
RUNS = tuple(seeded(key, s) + tail for keys in TABLE_KEYS.values() for key in keys for s in ARROW_SEEDS
             for tail in TAILS)
#: Chains a filtered run draws per kept sample, the ratio of the filter of the paper's table.
DRAW_RATIO = FILTER_DRAWS // BUDGET


def posthoc(task: tuple[str, str]) -> Counter | None:
    """The arrows of the change from a reactant to a mapped product; None when it has none or does not parse."""
    reactant, mapped = task
    matrices = step_matrices(reactant, mapped) if canonical_match_smiles(mapped) else None
    moves = change_moves(matrices[1], matrices[2]) if matrices else None
    return None if moves is None else chemist_form(moves)


@torch.no_grad()
def sample(model: str, steps: list) -> list[list[str]]:
    """:data:`SAMPLES` mapped candidates of one FlowER run per step, its seed seeding the sampler.

    A filtered run keeps the first :data:`SAMPLES` of :data:`DRAW_RATIO` times as
    many chains that pass the filter.
    """
    network, collate, _ = load_model(model, overrides=PAPER_PROTOCOL)
    filtered = model.endswith(FILTER)
    out = [[] for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, 8):
            found = network.mapped_candidates(batch, SAMPLES * DRAW_RATIO ** filtered)
            for i, reactant, chains in zip(group, batch["reactants"], found):
                kept = passes(reactant, chains) if filtered else [True] * len(chains)
                out[i] = [m for (m, _), ok in zip(chains, kept) if ok][:SAMPLES]
    return out


def compute() -> dict:
    """The oracle, and the top-1 and the sampled post-hoc arrows of every run of :data:`RUNS` not yet stored."""
    truth = load_truth()
    chosen = load_results("experiment_i1")["steps"]
    position = {s: i for i, s in enumerate(truth["steps"])}
    index = [position[s] for s in chosen]
    stored = output_dir(NAME) / "results.pkl"
    out = load_results(NAME) if stored.exists() else {"oracle": pmap(posthoc, [(r, p) for r, p, _ in chosen], 4)}
    for model in [m for m in RUNS if f"{m}/top1" not in out]:
        dump = load_dump(model)
        out[f"{model}/top1"] = pmap(posthoc, [(chosen[k][0], top1_mapped(dump[i])) for k, i in enumerate(index)], 4)
        drawn = sample(model, chosen)
        flat = pmap(posthoc, [(s[0], m) for s, ms in zip(chosen, drawn) for m in ms], 64)
        # A filtered step keeps at most SAMPLES chains, so each step's share of the flat list is its own length.
        bounds = np.cumsum([0] + [len(ms) for ms in drawn])
        out[f"{model}/samples"] = [flat[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        out[f"{model}/correct"] = [bool(dump[i]["ranked"]) and dump[i]["ranked"][0] == truth["product"][i]
                                   for i in index]
    return out


def frequency_routes(samples: list[list[Counter | None]], classes: list[np.ndarray]) -> list[dict]:
    """Per step, the distinct sampled mechanisms, each scored by how often it came back."""
    return [{"mechanisms": dict(Counter(hashable(a, c) for a in s if a is not None))}
            for s, c in zip(samples, classes)]


def report(results: dict) -> None:
    """Table 3 with the post-hoc rows, over all steps, on the steps with a correct product, and on the ambiguous ones."""
    i1 = load_results("experiment_i1")
    drawn, classes = i1["drawn"], i1["classes"]
    ambiguous = [not exact(o, d, c) for o, d, c in zip(results["oracle"], drawn, classes)]
    rows = {"recorded product, decomposed (oracle)": (results["oracle"], None, [True] * len(drawn)),
            "Arrow Flow Matching, its own moves": (i1["arrows"]["afm"], i1["routes"]["afm"], i1["correct"]["afm"])}
    for model in MODELS:
        rows[f"{LABELS[model]}, its own chain"] = (i1["arrows"][model], None, i1["correct"][model])
        rows[f"{LABELS[model]}, top-1 decomposed"] = (
            results[f"{model}/top1"], frequency_routes(results[f"{model}/samples"], classes), results[f"{model}/correct"])
    text = ""
    for subset, keep in (("all steps", lambda k, ok: True), ("steps whose top-1 product is correct", lambda k, ok: ok),
                         ("steps whose endpoints do not determine the chemist's arrows", lambda k, ok: ambiguous[k])):
        table = []
        for name, (arrows, routes, correct) in rows.items():
            cells = []
            for _, tags in CHEMIST_GROUPS:
                members = [k for k, s in enumerate(i1["steps"]) if s[2] in tags and keep(k, correct[k])]
                values = measures(arrows, routes, drawn, classes, members) if members else [np.nan] * 4
                cells += [f"{v:.1f}" if np.isfinite(v) else "--" for v in values] + [str(len(members))]
            table.append([name] + cells)
        header = ["arrows"] + [f"{g.split(',')[0]} {m}" for g, _ in CHEMIST_GROUPS
                               for m in ("account", "chemist", "first", "drawn", "steps")]
        text += f"\n### {subset}\n\n" + markdown(header, table)
    text += (f"\nSteps whose endpoints do not determine the chemist's arrows: {sum(ambiguous)} of {len(ambiguous)}. "
             f"*First* and *drawn* of the FlowER rows rank the mechanisms decomposed from {SAMPLES} sampled endpoints "
             f"by how often they come back.\n")
    text += "\n### Table 3 with the decomposed rows, mean over seeds " + ", ".join(map(str, ARROW_SEEDS)) + "\n\n" + table3(results, i1)
    save_markdown(NAME, "tables.md", text)
    print(text)


def table3(results: dict, i1: dict) -> str:
    """The decomposed FlowER rows in the columns of Table 3, as trained (no) and fine-tuned (yes), each the mean over seeds."""
    drawn, classes = i1["drawn"], i1["classes"]
    groups = [[k for k, s in enumerate(i1["steps"]) if s[2] in tags] for _, tags in CHEMIST_GROUPS]
    rows = []
    for (model, keys), tail in ((item, tail) for item in TABLE_KEYS.items() for tail in TAILS):
        # Per run, an array of seeds by groups by the four measures.
        per = [np.array([[measures(results[f"{seeded(key, s)}{tail}/top1"],
                                   frequency_routes(results[f"{seeded(key, s)}{tail}/samples"], classes), drawn,
                                   classes, g)
                          for g in groups] for s in ARROW_SEEDS]) for key in keys]
        rows.append([f"{LABELS[model]}{' + filter + resample' * bool(tail)}, decomposed"]
                    + [f"{v[:, g, m].mean():.1f}" for g in range(len(groups)) for m in range(4) for v in per])
    header = ["arrows"] + [f"{name.split(',')[0]} {m} {tuned}" for name, _ in CHEMIST_GROUPS
                           for m in ("account", "chemist", "first", "drawn") for tuned in ("no", "yes")]
    return markdown(header, rows)


if __name__ == "__main__":
    experiment(NAME, compute, report, FAST_ANY, GPU)
