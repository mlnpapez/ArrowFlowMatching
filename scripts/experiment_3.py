"""Does the mechanism a model computes give the arrows a chemist draws?

Paper outputs
-------------
* Table 3, the mechanism of each model read as curly arrows, as the mean over
  :data:`scripts.utils.ARROW_SEEDS`. Its model rows come from the *arrows* stage and its ``decomposed`` rows
  from the *decomposed* stage.
* Figure 17, two test steps whose arrows chemists drew beside the trajectory of Arrow Flow Matching, from
  the *arrows* stage, written as ``chemist_trajectories.tikz`` for the paper to input.
* Table 17, the share of top-1 arrows that form one chain along the flow of electrons, from the *flow*
  stage.

The experiment reads the chemist-arrow test set (``chemist_arrows``) and the
prediction dump (``dump``), both at the smallest width.

*Arrows*.  Only models whose own process can be read as curly arrows take part
(:data:`scripts.utils.NATIVE_SOURCES`): Arrow Flow Matching (its move sequence),
ELECTRO (its electron path), and Discrete and Continuous FlowER (the chain of
states behind their top-1 candidate, read as arrows where every update conserves
electrons), each also fine-tuned on curated steps (``experiment_4``).  Every
model's own arrows for its top-1 candidate are compared with the arrows the
PMechDB or RMechDB curator drew, after mapping every atom to its symmetry class.
The two models that score arrows, Arrow Flow Matching and ELECTRO, each sample
:data:`SAMPLES` mechanisms per step, which give the columns *first* (the
chemist's arrows score best among them) and *drawn* (they are among them).  Every
measurement is repeated for each seed of :data:`scripts.utils.ARROW_SEEDS`, each
seed repeating the fine-tuning, the decoding and the sampling from the one
trained checkpoint.

*Decomposed*.  The control for the FlowER models, whose chains rarely give
arrows: the change from the reactant to a product is factorised into arrows
exactly as the move bridge factorises a training step
(:func:`scripts.utils.change_moves`).  This is done for the recorded product, the
oracle that tells how often the endpoints alone determine the chemist's arrows,
for the top-1 candidate of each FlowER model under the paper's protocol, and for
:data:`SAMPLES` sampled chains per step, so that the mechanisms decomposed from
its sampled endpoints can be ranked by frequency.  Every run is read as decoded
and with the filter and resampling of Table 2.

*Flow*.  A sequence of arrows follows the flow of electrons when every arrow
starts where the previous one ends.  PMechDB writes the arrows of a polar step as
a sequence, and this stage checks whether the recorded sequence follows the flow
and whether it is the only ordering of its arrows that does.  On the polar steps
of Table 3 with two arrows or more it checks the same of the
sequence Arrow Flow Matching draws, each arrow placed at its first move, and of
the decomposed top-1 arrows of each FlowER model in their best order.

Run from the repository root::

    python -m scripts.experiment_3                     # every missing stage
    python -m scripts.experiment_3 --run arrows        # one stage (inside a job)
    python -m scripts.experiment_3 --order             # the stages of the random-order model
    python -m scripts.experiment_3 --report-only       # the table, the figure and the markdown tables

Outputs in ``outputs/experiment_3``: ``arrows.pkl`` with ``arrow_seeds.pdf`` (Table
3) and ``chemist_trajectories.tikz`` (Figure 17),
``decomposed.pkl`` with ``decomposed.md``, and ``flow.pkl`` with ``flow.md``.  The
stages of the random-order model write to ``outputs/experiment_3_order``.
"""
import ast
import itertools
import math
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch

from arrow_flow_matching.chem import apply_changes, canonical_match_smiles, electro_path_to_changes
from models.afm import (
    BOND_TO_LONE,
    COLLIGATION,
    HOMOLYSIS,
    LONE_TO_BOND,
    NUM_MOVES,
    _real,
    order_moves,
    scatter_moves,
)
from arrow_flow_matching.recon import passes
from scripts.chemist_arrows import NAME as CHEMIST, PMECHDB
from scripts.experiment_5 import FAST_ANY
from scripts.utils import (
    AFM, ANALYSIS_CPU, ANALYSIS_GPU, ANALYSIS_MEM, ARROW_SEEDS, BA, BB, BUDGET, CHEMIST_GROUPS, CO, DEVICE, FILTER,
    FILTER_DRAWS, GPU, HO, LB, NATIVE_RUNS, NATIVE_SOURCES, ORDER_FLAG, PAPER_PROTOCOL, PLACES_NOTE,
    REPORT_ONLY_FLAG, RUN_FLAG, VARIANT, Scene, afm_trace, autocast, batches, change_moves, chemist_form,
    expand, family, finetuned, load_dump, load_model, load_results, load_truth, markdown, native_sources,
    output_dir, path_arrows, pmap, prefix_states, queued, ranked_cells, save_drawing, save_figure,
    save_markdown, save_results,
    seeded, stacked_rows, step_matrices, submit, symmetry_classes, top1_mapped, trajectory_tikz, up_to_symmetry,
)

NAME = "experiment_3"
#: Where the stages that read a variant of Arrow Flow Matching write.
OUT = NAME + VARIANT
#: The three stages, each the name of its stored results.
ARROWS, DECOMPOSED, FLOW = "arrows", "decomposed", "flow"
#: Mechanisms each model samples per step, for the columns *first* and *drawn*.
SAMPLES = 100
#: The models that score arrows.
ROUTE_MODELS = ("afm", "electro")
#: Their runs, as trained and fine-tuned.
ROUTE_RUNS = [key for key in NATIVE_RUNS if family(key) in ROUTE_MODELS]
#: The fine-tuning the table reports beside each model as trained.
TABLE_VARIANT = "curated_replay"
#: The runs of the table, each model as trained and fine-tuned, averaged over :data:`ARROW_SEEDS`.
TABLE_RUNS = [key for model in NATIVE_SOURCES for key in (model, finetuned(model, TABLE_VARIANT))]


def chemist_groups(results: dict) -> list[tuple[str, list[int]]]:
    """The polar and the radical steps of the chemist-arrow set, each with its member positions."""
    return [(group, [k for k, s in enumerate(results["steps"]) if s[2] in tags]) for group, tags in CHEMIST_GROUPS]


# ---------------------------------------------------------------------------
# The arrows a model's own mechanism gives
# ---------------------------------------------------------------------------

def exact(predicted, drawn, classes) -> float:
    """Whether a model's arrows equal the curator's up to symmetry; zero without arrows."""
    return float(predicted is not None and up_to_symmetry(predicted, classes) == up_to_symmetry(drawn, classes))


def hashable(arrows: Counter, classes: np.ndarray) -> tuple:
    """An arrow multiset up to symmetry, as a key that distinct mechanisms can be grouped by."""
    return tuple(sorted(up_to_symmetry(arrows, classes).items()))


def best_scores(mechanisms: list[tuple[Counter | None, float]], classes: np.ndarray) -> dict:
    """The distinct mechanisms among sampled ones, each with the best score it was drawn with."""
    out = {}
    for arrows, score in mechanisms:
        key = hashable(arrows, classes) if arrows is not None else None
        out[key] = max(out.get(key, -math.inf), score)
    out.pop(None, None)
    return out


def head_probabilities(network, batch: dict, taken: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """The move head after the first ``taken`` moves of each route: move and stop probabilities.

    Returns
    -------
    moves : np.ndarray
        ``(B, NUM_MOVES, N, N)`` probability of every move.
    stop : np.ndarray
        ``(B,)`` probability of the stop class.
    """
    source = network._source(batch)
    moves = batch["moves"]
    b, n, _ = source.shape
    state = source.clone()
    positions = torch.arange(moves.shape[1], device=DEVICE)
    scatter_moves(state, moves[..., 0], moves[..., 1], moves[..., 2], positions[None, :] < taken[:, None])
    log_probs = network._score(batch["atom_ids"], batch["lengths"], _real(batch["lengths"], n), state, source,
                               taken.float())
    probs = log_probs.float().exp().cpu().numpy()
    return probs[:, :-1].reshape(b, NUM_MOVES, n, n), probs[:, -1]


def equivalent(head: np.ndarray, move: tuple, classes: np.ndarray) -> float:
    """The probability of a move summed over the moves symmetric atoms make equal to it."""
    kind, i, j = move
    rows, cols = classes == classes[i], classes == classes[j]
    pairs = np.outer(rows, cols) | (np.outer(cols, rows) if kind in (HOMOLYSIS, COLLIGATION) else False)
    return float(head[kind, : len(classes), : len(classes)][pairs].sum())


@torch.no_grad()
def afm_routes(key: str, steps: list, drawn: list[Counter], classes: list[np.ndarray]) -> list[dict]:
    """Arrow Flow Matching's probabilities along the chemist's route, and the mechanisms it samples.

    The chemist's arrows are expanded into moves and put in the greedy admissible
    order of the training bridge.  The network then scores every decision of this
    route, teacher-forced: the probability of each chemist move at the state it is
    taken from, of the final stop, and of stopping early at every intermediate
    state.  :data:`SAMPLES` trajectories drawn by the model's own sampler give the
    distinct mechanisms it considers, each with its best trajectory score.
    """
    network, collate, _ = load_model(key, overrides=PAPER_PROTOCOL)
    # Many small batches of varying size: an analysis script leaves the encoder
    # uncompiled, which avoids a recompilation per shape and runs the same on a
    # GPU or on a CPU node.
    out = [{} for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, 8):
            ordered = [order_moves(step_matrices(*steps[i][:2])[1], list(expand(drawn[i]).elements()))
                       for i in group]
            routes = [r or [] for r in ordered]
            counts = torch.as_tensor([len(r) for r in routes], device=DEVICE)
            padded = np.zeros((len(routes), max(1, int(counts.max())), 3), dtype=np.int64)
            for row, r in enumerate(routes):
                padded[row, : len(r)] = r
            batch["moves"] = torch.as_tensor(padded, device=DEVICE)
            heads = [head_probabilities(network, batch, counts.clamp(max=k)) for k in range(int(counts.max()) + 1)]
            traces = afm_trace(network, batch, SAMPLES)
            for j, (i, r) in enumerate(zip(group, routes)):
                moves = [equivalent(heads[k][0][j], r[k], classes[i]) for k in range(len(r))]
                out[i] = {"ordered": ordered[j] is not None, "moves": len(r),
                          "decision": moves + [float(heads[len(r)][1][j])],
                          "stop": [float(heads[k][1][j]) for k in range(1, len(r))],
                          "mechanisms": best_scores([(chemist_form(t["moves"]), t["score"]) for t in traces[j]],
                                                    classes[i])}
    return out


@torch.no_grad()
def electro_routes(key: str, steps: list, classes: list[np.ndarray]) -> list[dict]:
    """The mechanisms ELECTRO samples, each electron path read as arrows, with its best score."""
    network, collate, _ = load_model(key, overrides=PAPER_PROTOCOL)
    out = [{} for _ in steps]
    for group, batch in batches(steps, collate, 8):
        node = network._node_mask(batch["lengths"], batch["atom_index"].size(1))
        for j, (i, paths) in enumerate(zip(group, network.search_paths(batch, SAMPLES, node))):
            rbe = batch["reactant_be"][j]
            read = [(path_arrows(p, rbe, apply_changes(rbe, electro_path_to_changes(p, rbe))), s) for p, s in paths]
            out[i] = {"mechanisms": best_scores(read, classes[i])}
    return out


def rank(record: dict, drawn: Counter, classes: np.ndarray) -> float:
    """Where the chemist's route ranks among the distinct mechanisms sampled; infinity when never drawn."""
    mechanisms, own = record["mechanisms"], hashable(drawn, classes)
    return 1 + sum(score > mechanisms[own] for score in mechanisms.values()) if own in mechanisms else math.inf


def scored(keys: list[str], steps: list, drawn: list[Counter], classes: list[np.ndarray]) -> dict:
    """The route scores of every run in ``keys``, each by the reader of its model."""
    return {key: afm_routes(key, steps, drawn, classes) if family(key) == "afm"
            else electro_routes(key, steps, classes) for key in keys}


def top1_moves(dump: list[dict], index: list[int]) -> list[list]:
    """The moves of the top-1 trajectory of Arrow Flow Matching on each step of ``index``, none after a fallback."""
    return [[] if not dump[i]["ranked"] or dump[i]["trace"][0]["fallback"] else dump[i]["trace"][0]["moves"]
            for i in index]


def compute_arrows() -> dict:
    """Every native source's arrows on the chemist-arrow test steps, the curator's, and the route scores."""
    truth = load_truth()
    chemist = load_results(CHEMIST)["arrows"]
    steps = truth["steps"]
    index = [i for i, (r, p, _) in enumerate(steps) if (r, p) in chemist]
    arrows, correct = native_sources(truth, index, list(NATIVE_RUNS))
    afm = load_dump(AFM)
    chosen, drawn = [steps[i] for i in index], [chemist[steps[i][:2]] for i in index]
    classes = [symmetry_classes(steps[i][0]) for i in index]
    seeds = {}
    for seed in ARROW_SEEDS[1:]:
        keys = [seeded(key, seed) for key in TABLE_RUNS]
        seed_arrows, seed_correct = native_sources(truth, index, keys)
        seeds[seed] = {"arrows": seed_arrows, "correct": seed_correct,
                       "routes": scored([k for k in keys if family(k) in ROUTE_MODELS], chosen, drawn, classes)}
    return {"steps": chosen, "drawn": drawn, "arrows": arrows, "correct": correct, "classes": classes,
            "routes": scored(ROUTE_RUNS, chosen, drawn, classes), "seeds": seeds,
            "afm_moves": top1_moves(afm, index)}


def measures(arrows: list, routes: list | None, drawn: list[Counter], classes: list[np.ndarray],
             members: list[int]) -> list[float]:
    """Account, chemist, first and drawn of one run on some steps, in %; the last two NaN without routes."""
    ranks = np.array([rank(routes[k], drawn[k], classes[k]) for k in members]) if routes else np.full(1, np.nan)
    return [100 * np.mean([arrows[k] is not None for k in members]),
            100 * np.mean([exact(arrows[k], drawn[k], classes[k]) for k in members]),
            100 * np.mean(ranks == 1) if routes else math.nan, 100 * np.mean(np.isfinite(ranks)) if routes else math.nan]


def arrows_table(results: dict) -> None:
    """The arrows of every model as trained and fine-tuned, as mean and deviation over :data:`ARROW_SEEDS`."""
    drawn, classes, groups = results["drawn"], results["classes"], chemist_groups(results)
    runs = {0: results} | results["seeds"]
    cells = []
    for model in NATIVE_SOURCES:
        row = []
        for _, members in groups:
            per_run = [np.array([measures(runs[s]["arrows"][seeded(key, s)], runs[s]["routes"].get(seeded(key, s)),
                                          drawn, classes, members) for s in ARROW_SEEDS])
                       for key in (model, finetuned(model, TABLE_VARIANT))]
            row += [(v[:, m].mean(), v[:, m].std()) if np.isfinite(v[:, m]).all() else "--"
                    for m in range(4) for v in per_run]
        cells.append(row)
    shown = ranked_cells(cells, [True] * len(cells), show=lambda s: rf"{s[0]:.1f} {{\scriptsize $\pm${s[1]:.1f}}}")
    rows = " ".join(f"{name} & " + " & ".join(row) + r" \\" for name, row in zip(NATIVE_SOURCES.values(), shown))
    metrics = ("account", "chemist", "first", "drawn")
    header = " & ".join(rf"\multicolumn{{8}}{{c}}{{{group.split(',')[0]} ({len(m)})}}" for group, m in groups)
    table = (
        r"\begin{tabular}{@{}l*{16}{r}@{}}\toprule & " + header + r" \\ \cmidrule(lr){2-9}\cmidrule(lr){10-17} & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{m}}}" for m in metrics * 2) + r" \\ fine-tuned & "
        + " & ".join(["no & yes"] * 8) + r" \\ \midrule " + rows + r"\bottomrule\end{tabular}"
    )
    caption = (
        rf"Table 3 of the paper as the mean and standard deviation over {len(ARROW_SEEDS)} seeds. Each seed repeats "
        r"the fine-tuning, the decoding and the sampling of mechanisms from the one trained checkpoint of every "
        r"model. \emph{Account}: the steps with arrows. \emph{Chemist}: the steps whose top-1 arrows equal the "
        rf"chemist's. \emph{{First}} and \emph{{drawn}}: among {SAMPLES} sampled mechanisms, the chemist's is the "
        r"best-scored one, or is drawn at all. \emph{Fine-tuned}: on the polar and radical curated steps with "
        r"replay. Values in \%." + PLACES_NOTE
    )
    save_figure(output_dir(OUT) / "arrow_seeds", table, caption, "20cm")
    draw_examples(results)


def examples(results: dict) -> list[int]:
    """The two drawn steps, each the smallest drawing among the correct steps of its kind.

    The polar step is an organometallic addition to a carbonyl group that the
    curator draws with a bond shift; the radical step is a hydrogen abstraction,
    one homolysis and one colligation.
    """
    drawn, correct, steps, moves = results["drawn"], results["correct"][AFM], results["steps"], results["afm_moves"]

    def atoms(k: int) -> int:
        ids, rbe, _ = step_matrices(*steps[k][:2])
        return len(Scene(ids, prefix_states(rbe, moves[k]), {a for arrow in drawn[k] for a in arrow[1:]}).atoms)

    polar = [k for k, s in enumerate(steps) if s[2] == "PM" and correct[k] and "Mg" in s[0]
             and any(a[0] == BB for a in drawn[k])]
    radical = [k for k, s in enumerate(steps) if s[2] in ("RS", "RC") and correct[k]
               and sorted(a[0] for a in drawn[k].elements()) == sorted([HO, CO])]
    return [min(polar, key=atoms), min(radical, key=atoms)]


def draw_examples(results: dict) -> None:
    """Two steps, one row each: the curator's arrows on the reactant, then Arrow Flow Matching's trajectory.

    The panels of both rows share one pitch, so that the columns line up.
    """
    drawn, steps, moves = results["drawn"], results["steps"], results["afm_moves"]
    picked = examples(results)
    matrices = [step_matrices(*steps[k][:2]) for k in picked]
    paths = [prefix_states(rbe, moves[k]) for k, (_, rbe, _) in zip(picked, matrices)]
    scenes = [Scene(ids, states, {a for arrow in drawn[k] for a in arrow[1:]})
              for k, (ids, _, _), states in zip(picked, matrices, paths)]
    pitch = max(scene.width for scene in scenes) + 2.4
    rows = []
    for e, (k, scene, states) in enumerate(zip(picked, scenes, paths)):
        labels = [r"$B^r$"] + [rf"$x_{{{j}}}$" for j in range(1, len(states) - 1)] + [r"$B^p$"]
        trajectory, _ = trajectory_tikz(scene, states, moves[k], labels, pitch - scene.width, prefix=f"e{e}s")
        chemist = "\n".join(scene.arrow(f"e{e}s0", a, "pairarrow,okc") for a in drawn[k].elements())
        rows.append((f"({'ab'[e]})", trajectory + chemist, scene.height))
    caption = (
        r"Two test steps whose arrows chemists drew, one per row. The first panel is the reactant with the "
        r"chemist's arrows (green), and the following panels are the top-1 trajectory of Arrow Flow Matching, "
        r"one panel per move. On both steps the arrows of the model equal the chemist's. (a) A polar step, the "
        r"addition of a carbon--magnesium bond to a carbonyl group, with two arrows of the chemist. The first, "
        r"from the carbon--magnesium bond to the carbonyl carbon, is a bond shift, which the model makes as a "
        r"bond-to-lone move and a lone-to-bond move from the shared carbon. The second, from the carbonyl bond "
        r"onto the oxygen, is the third move. (b) A radical step, a hydrogen abstraction. The chemist's "
        r"four half-arrows are the homolysis of the O--H bond and the colligation of the hydrogen with the "
        r"other oxygen radical, the model's two moves. Changed atoms and bonds are orange, a breaking bond is "
        r"dotted, and grey stubs are bonds to atoms not drawn."
    )
    save_drawing(output_dir(OUT) / "chemist_trajectories", stacked_rows(rows), caption)

# ---------------------------------------------------------------------------
# The same arrows decomposed from the endpoints
# ---------------------------------------------------------------------------

#: The models whose chain is decomposed after the fact.
FLOWER_MODELS = ("flower_discrete", "flower")
FLOWER_LABELS = {"flower_discrete": "Discrete FlowER", "flower": "Continuous FlowER"}
#: The runs of Table 3 per model, as trained and fine-tuned.
TABLE_KEYS = {model: (model, finetuned(model, TABLE_VARIANT)) for model in FLOWER_MODELS}
#: The variants of every run, as decoded in the paper and filtered and resampled.
TAILS = ("", FILTER)
#: Every run decomposed, each key of :data:`TABLE_KEYS` with every seed and every variant.
RUNS = tuple(seeded(key, s) + tail for keys in TABLE_KEYS.values() for key in keys for s in ARROW_SEEDS
             for tail in TAILS)
#: Chains a filtered run draws per kept sample, the ratio of the filter of Table 2.
DRAW_RATIO = FILTER_DRAWS // BUDGET


def decomposed_arrows(task: tuple[str, str]) -> Counter | None:
    """The arrows of the change from a reactant to a mapped product; None when it has none or does not parse."""
    reactant, mapped = task
    matrices = step_matrices(reactant, mapped) if canonical_match_smiles(mapped) else None
    moves = change_moves(matrices[1], matrices[2]) if matrices else None
    return None if moves is None else chemist_form(moves)


@torch.no_grad()
def flower_samples(model: str, steps: list) -> list[list[str]]:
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


def compute_decomposed() -> dict:
    """The oracle, and the top-1 and the sampled post-hoc arrows of every run of :data:`RUNS` not yet stored."""
    truth = load_truth()
    chosen = load_results(NAME, f"{ARROWS}.pkl")["steps"]
    position = {s: i for i, s in enumerate(truth["steps"])}
    index = [position[s] for s in chosen]
    stored = output_dir(NAME) / f"{DECOMPOSED}.pkl"
    out = (load_results(NAME, f"{DECOMPOSED}.pkl") if stored.exists()
           else {"oracle": pmap(decomposed_arrows, [(r, p) for r, p, _ in chosen], 4)})
    for model in [m for m in RUNS if f"{m}/top1" not in out]:
        dump = load_dump(model)
        out[f"{model}/top1"] = pmap(decomposed_arrows,
                                    [(chosen[k][0], top1_mapped(dump[i])) for k, i in enumerate(index)], 4)
        drawn = flower_samples(model, chosen)
        flat = pmap(decomposed_arrows, [(s[0], m) for s, ms in zip(chosen, drawn) for m in ms], 64)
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


def decomposed_tables(results: dict) -> None:
    """Table 3 with the post-hoc rows, over all steps, on the steps with a correct product, and on the ambiguous ones."""
    own = load_results(NAME, f"{ARROWS}.pkl")
    drawn, classes = own["drawn"], own["classes"]
    ambiguous = [not exact(o, d, c) for o, d, c in zip(results["oracle"], drawn, classes)]
    rows = {"recorded product, decomposed (oracle)": (results["oracle"], None, [True] * len(drawn)),
            "Arrow Flow Matching, its own moves": (own["arrows"]["afm"], own["routes"]["afm"], own["correct"]["afm"])}
    for model in FLOWER_MODELS:
        rows[f"{FLOWER_LABELS[model]}, its own chain"] = (own["arrows"][model], None, own["correct"][model])
        rows[f"{FLOWER_LABELS[model]}, top-1 decomposed"] = (
            results[f"{model}/top1"], frequency_routes(results[f"{model}/samples"], classes), results[f"{model}/correct"])
    text = ""
    for subset, keep in (("all steps", lambda k, ok: True), ("steps whose top-1 product is correct", lambda k, ok: ok),
                         ("steps whose endpoints do not determine the chemist's arrows", lambda k, ok: ambiguous[k])):
        table = []
        for name, (arrows, routes, correct) in rows.items():
            cells = []
            for _, tags in CHEMIST_GROUPS:
                members = [k for k, s in enumerate(own["steps"]) if s[2] in tags and keep(k, correct[k])]
                values = measures(arrows, routes, drawn, classes, members) if members else [np.nan] * 4
                cells += [f"{v:.1f}" if np.isfinite(v) else "--" for v in values] + [str(len(members))]
            table.append([name] + cells)
        header = ["arrows"] + [f"{g.split(',')[0]} {m}" for g, _ in CHEMIST_GROUPS
                               for m in ("account", "chemist", "first", "drawn", "steps")]
        text += f"\n### {subset}\n\n" + markdown(header, table)
    text += (f"\nSteps whose endpoints do not determine the chemist's arrows: {sum(ambiguous)} of {len(ambiguous)}. "
             f"*First* and *drawn* of the FlowER rows rank the mechanisms decomposed from {SAMPLES} sampled endpoints "
             f"by how often they come back.\n")
    text += "\n### Table 3 with the decomposed rows, mean over seeds " + ", ".join(map(str, ARROW_SEEDS)) + "\n\n" + table3(results, own)
    save_markdown(NAME, f"{DECOMPOSED}.md", text)
    print(text)


def table3(results: dict, own: dict) -> str:
    """The decomposed FlowER rows in the columns of Table 3, as trained (no) and fine-tuned (yes), each the mean over seeds."""
    drawn, classes = own["drawn"], own["classes"]
    groups = [[k for k, s in enumerate(own["steps"]) if s[2] in tags] for _, tags in CHEMIST_GROUPS]
    rows = []
    for (model, keys), tail in ((item, tail) for item in TABLE_KEYS.items() for tail in TAILS):
        # Per run, an array of seeds by groups by the four measures.
        per = [np.array([[measures(results[f"{seeded(key, s)}{tail}/top1"],
                                   frequency_routes(results[f"{seeded(key, s)}{tail}/samples"], classes), drawn,
                                   classes, g)
                          for g in groups] for s in ARROW_SEEDS]) for key in keys]
        rows.append([f"{FLOWER_LABELS[model]}{' + filter + resample' * bool(tail)}, decomposed"]
                    + [f"{v[:, g, m].mean():.1f}" for g in range(len(groups)) for m in range(4) for v in per])
    header = ["arrows"] + [f"{name.split(',')[0]} {m} {tuned}" for name, _ in CHEMIST_GROUPS
                           for m in ("account", "chemist", "first", "drawn") for tuned in ("no", "yes")]
    return markdown(header, rows)

# ---------------------------------------------------------------------------
# The order of the arrows along the flow of electrons
# ---------------------------------------------------------------------------

#: Atoms an arrow's pair leaves and the atom it reaches, per kind of chemist arrow.
SOURCE = {LB: lambda a: {a[1]}, BA: lambda a: {a[1], a[2]}, BB: lambda a: {a[1], a[2]}}
SINK = {LB: lambda a: a[2], BA: lambda a: a[2], BB: lambda a: a[3]}
#: The moves of the alphabet each kind of arrow is written with.
MOVES = {LB: lambda a: [(LONE_TO_BOND, a[1], a[2])], BA: lambda a: [(BOND_TO_LONE, a[1], a[2])],
         BB: lambda a: [(BOND_TO_LONE, a[1], a[2]), (LONE_TO_BOND, a[2], a[3])]}


def code_atoms(end: int | tuple) -> set:
    """The atoms of one end of a PMechDB arrow, an atom or a bond."""
    return {end} if isinstance(end, int) else set(end)


def code_flows(arrows: tuple) -> bool:
    """Whether a sequence of PMechDB arrows follows the flow of electrons."""
    return all(code_atoms(a[1]) & code_atoms(b[0]) for a, b in zip(arrows, arrows[1:]))


def drawn_order(moves: list[tuple]) -> list[tuple]:
    """The chemist arrows of a move sequence, each placed at its first move."""
    position = {}
    for k, move in enumerate(moves):
        position.setdefault(tuple(move), k)
    arrows = chemist_form([tuple(m) for m in moves]).elements()
    return sorted(arrows, key=lambda a: min(position[m] for m in MOVES[a[0]](a)))


def flows(arrows: list[tuple]) -> bool:
    """Whether a sequence of chemist arrows follows the flow of electrons."""
    return all(SINK[a[0]](a) in SOURCE[b[0]](b) for a, b in zip(arrows, arrows[1:]))


def order_flows(arrows: tuple, follows) -> tuple[bool, bool]:
    """Whether a sequence of arrows follows the flow by ``follows``, and whether no other order of them does."""
    return follows(arrows), sum(map(follows, itertools.permutations(arrows))) == 1


def chain(arrows: list[tuple], orders) -> bool:
    """Whether arrows, all moving pairs and at least one, follow the flow of electrons in one of ``orders(arrows)``."""
    return bool(arrows) and all(a[0] in SINK for a in arrows) and any(map(flows, orders(arrows)))


def own_order(moves: list[tuple]) -> bool:
    """Whether the top-1 arrows of Arrow Flow Matching, all moving pairs, follow the flow in the order it draws them."""
    return chain(list(chemist_form([tuple(m) for m in moves]).elements()), lambda _: [drawn_order(moves)])


def compute_flow() -> dict:
    """Per PMechDB step and per Table 3 step of Arrow Flow Matching, whether its sequence flows and is the only one."""
    table = pd.concat(pd.read_parquet(PMECHDB / f"{split}.parquet") for split in ("train", "val", "test"))
    codes = [tuple(ast.literal_eval(p) for p in code.split(";"))
             for code in table["mech_smi_ori"].str.split("|").str[-1] if ";" in code]
    own = load_results(OUT, f"{ARROWS}.pkl")
    polar = next(tags for name, tags in CHEMIST_GROUPS if name.startswith("polar"))
    right = [i for i, (_, _, tag) in enumerate(own["steps"])
             if tag in polar and sum(own["drawn"][i].values()) >= 2 and own["afm_moves"][i]
             and exact(own["arrows"][AFM][i], own["drawn"][i], own["classes"][i])]
    multi = [i for i, (_, _, tag) in enumerate(own["steps"]) if tag in polar and sum(own["drawn"][i].values()) >= 2]
    posthoc = load_results(NAME, f"{DECOMPOSED}.pkl")
    position = {s: i for i, s in enumerate(load_truth()["steps"])}
    index = [position[s] for s in own["steps"]]
    # Per seed, the top-1 moves of Arrow Flow Matching and the decomposed top-1 arrows of each FlowER model.
    moves = [top1_moves(load_dump(seeded(AFM, s)), index) for s in ARROW_SEEDS]
    decomposed = {"recorded product, decomposed": [posthoc["oracle"]] * len(ARROW_SEEDS)} | {
        f"{label}{' + filter + resample' * bool(tail)}, decomposed": [posthoc[f"{seeded(model, s)}{tail}/top1"]
                                                                     for s in ARROW_SEEDS]
        for model, label in FLOWER_LABELS.items() for tail in TAILS}
    return {"recorded": [order_flows(c, code_flows) for c in codes],
            "afm": [order_flows(tuple(drawn_order(own["afm_moves"][i])), flows) for i in right],
            "chain": {"Arrow Flow Matching, own moves": [[own_order(m[i]) for i in multi] for m in moves]}
            | {name: [[chain(list(f[i].elements()) if f[i] else [], itertools.permutations) for i in multi]
                      for f in found] for name, found in decomposed.items()}}


def flow_tables(results: dict) -> None:
    """The share of sequences along the flow of electrons, and of those that are the only order along it."""
    rows = [[name, f"{len(results[key]):,}", *(f"{v:.3f}" for v in np.mean(results[key], axis=0))]
            for name, key in (("PMechDB, recorded", "recorded"), ("Arrow Flow Matching, top-1, arrows correct", "afm"))]
    text = ("### Polar steps with two arrows or more\n\n"
            + markdown(["sequence", "steps", "along the flow", "the only order along the flow"], rows)
            + "\n### Top-1 arrows of every polar step of Table 3 with two arrows or more, one chain along the flow, "
            + f"mean over seeds {', '.join(map(str, ARROW_SEEDS))}\n\n"
            + markdown(["arrows", "steps", "along the flow (%)"],
                       [[name, str(len(v[0])), f"{100 * np.mean(v):.1f}"] for name, v in results["chain"].items()]))
    save_markdown(OUT, f"{FLOW}.md", text)
    print(text)

# ---------------------------------------------------------------------------
# The three stages under one command line
# ---------------------------------------------------------------------------

#: Per stage: where it stores its results, what computes them, what reports them,
#: and the queue and the GPU reservation of its job.  The decomposed stage reads
#: the FlowER models, which have no random-order variant, so it is run once.
STAGES = {
    ARROWS: (OUT, compute_arrows, arrows_table, ANALYSIS_GPU, GPU),
    DECOMPOSED: (NAME, compute_decomposed, decomposed_tables, FAST_ANY, GPU),
    FLOW: (OUT, compute_flow, flow_tables, ANALYSIS_CPU, ""),
}


def report() -> None:
    """Redraw whichever stages are on disk."""
    for stage, (folder, _, draw, _, _) in STAGES.items():
        if (output_dir(folder) / f"{stage}.pkl").exists():
            draw(load_results(folder, f"{stage}.pkl"))


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    if flag == RUN_FLAG:
        stage = sys.argv[2]
        folder, compute, draw = STAGES[stage][:3]
        results = compute()
        save_results(folder, results, f"{stage}.pkl")
        draw(results)
        return
    waiting = queued()
    for stage, (folder, _, _, queue, gres) in STAGES.items():
        if (output_dir(folder) / f"{stage}.pkl").exists() or f"{folder}_{stage}" in waiting:
            continue
        job = submit(f"{folder}_{stage}", queue, ANALYSIS_MEM,
                     f"python -m scripts.{NAME} {RUN_FLAG} {stage} {ORDER_FLAG * bool(VARIANT)}\n", gres=gres)
        print(f"Submitted {stage} as job {job} on {queue[0]}")


if __name__ == "__main__":
    main()
