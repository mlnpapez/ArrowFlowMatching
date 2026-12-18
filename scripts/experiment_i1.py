"""I1. Do the models' own mechanisms give the arrows a chemist draws?

Only models whose own process can be read as curly arrows take part
(:data:`scripts.utils.NATIVE_SOURCES`): Arrow Flow Matching (its move sequence),
ELECTRO (its electron path), and Discrete and Continuous FlowER (the chain of
states behind their top-1 candidate, read as arrows where every update
conserves electrons), each also fine-tuned on two sets of curated steps
(:data:`scripts.utils.NATIVE_RUNS`).  On the chemist-arrow test
set every model's own arrows for its top-1 candidate are compared with the arrows
the PMechDB or RMechDB curator drew, after mapping every atom to its symmetry
class.

Per group of steps (polar, radical) the main table gives three shares: the steps
on which the model's process gives arrows at all (its *arrow account*), the
steps on which those arrows equal the curator's, and the same among the steps
whose top-1 product is correct.  A second table gives the arrow F1 with paired
differences from Arrow Flow Matching on the same steps, over all steps and over
the steps both models get wrong.  A figure draws two steps of Arrow Flow
Matching beside the curator's arrows, a polar step with a bond shift and a
radical step drawn with half-arrows, one row each; its TikZ source is written
separately for the paper, which sets it with its own caption.

The two models that score arrows, Arrow Flow Matching and ELECTRO, are also
asked where the chemist's mechanism stands among the mechanisms they consider:
each samples :data:`SAMPLES` mechanisms per step, and a table gives how often the
chemist's arrows are the best-scored one, drawn lower, or never drawn.  Arrow
Flow Matching also scores the chemist's route decision by decision, and a figure
draws the probability of each chemist decision and of stopping early along it.

Table 3 of the paper is also given as the mean and deviation over
:data:`scripts.utils.ARROW_SEEDS`, each seed repeating the fine-tuning, the
decoding and the sampling of mechanisms from the one trained checkpoint.

Outputs in ``outputs/experiment_i1``: ``arrow_account``, ``arrow_f1``, ``route_rank``,
``route_probability``, ``arrow_seeds``, ``chemist_trajectories`` and ``chemist_trajectories.tikz``.
"""
import math
from collections import Counter

import numpy as np
import torch

from chem import apply_changes, electro_path_to_changes
from models.afm import COLLIGATION, HOMOLYSIS, NUM_MOVES, _order, _real, scatter_moves
from scripts.utils import (
    AFM, ANALYSIS_GPU, ARROW_SEEDS, BB, CHEMIST_GROUPS, CO, DEVICE, FINETUNE_STYLES, GPU, HO, NATIVE_RUNS, NATIVE_SOURCES,
    PAPER_PROTOCOL, PLACES_NOTE, ROOT, Scene, afm_trace, autocast, batches, bootstrap, chemist_form, expand,
    experiment, f1, family, finetuned, group_rule, load_dump, load_model, load_results, load_truth, native_sources, paired_difference,
    path_arrows, prefix_states, ranked_cells, save_drawing, save_figure, seeded, stacked_rows, step_matrices,
    symmetry_classes, table_label, trajectory_tikz, up_to_symmetry, VARIANT,
)

NAME = "experiment_i1"
#: Mechanisms each model samples per step for the rank of the chemist's route.
SAMPLES = 100
#: The models that score arrows.
ROUTE_MODELS = ("afm", "electro")
#: Their runs, as trained and fine-tuned.
ROUTE_RUNS = [key for key in NATIVE_RUNS if family(key) in ROUTE_MODELS]
#: The fine-tuning the summary table reports beside each model as trained.
TABLE_VARIANT = "curated_replay"
#: The runs of the summary table, each model as trained and fine-tuned, averaged over :data:`ARROW_SEEDS`.
TABLE_RUNS = [key for model in NATIVE_SOURCES for key in (model, finetuned(model, TABLE_VARIANT))]
#: Positions of the chemist's route the probability figure draws.
ROUTE_POSITIONS = 3
#: The row every paired difference is taken against.
PAIRED_AGAINST = AFM


def exact(predicted, drawn, classes) -> float:
    """Whether a model's arrows equal the curator's up to symmetry; zero without arrows."""
    return float(predicted is not None and up_to_symmetry(predicted, classes) == up_to_symmetry(drawn, classes))


def arrow_f1(predicted, drawn, classes) -> float:
    """Multiset F1 of a model's arrows against the curator's up to symmetry; zero without arrows."""
    return 0.0 if predicted is None else f1(up_to_symmetry(predicted, classes), up_to_symmetry(drawn, classes))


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
    # Many small batches of varying size: the uncompiled encoder avoids a
    # recompilation per shape and runs the same on a GPU or on a CPU node.
    network.encoder = network.encoder._orig_mod
    out = [{} for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, 8):
            ordered = [_order(step_matrices(*steps[i][:2])[1], list(expand(drawn[i]).elements())) for i in group]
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


def compute() -> dict:
    """Every native source's arrows on the chemist-arrow test steps, the curator's, and the route scores."""
    truth = load_truth()
    chemist = load_results("experiment_chemist_arrows")["arrows"]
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


def report(results: dict) -> None:
    """The arrow-account table, the paired arrow-F1 table and the drawn trajectories."""
    drawn, arrows, correct, classes = results["drawn"], results["arrows"], results["correct"], results["classes"]
    groups = [(group, [k for k, s in enumerate(results["steps"]) if s[2] in tags]) for group, tags in CHEMIST_GROUPS]
    cells = []
    for source in NATIVE_RUNS:
        row = []
        for _, members in groups:
            right = [k for k in members if correct[source][k]]
            row += [(100 * np.mean([arrows[source][k] is not None for k in members]),),
                    (100 * np.mean([exact(arrows[source][k], drawn[k], classes[k]) for k in members]),),
                    (100 * np.mean([exact(arrows[source][k], drawn[k], classes[k]) for k in right]),) if right else "--"]
        cells.append(row)
    shown = ranked_cells(cells, [True] * len(cells), show=lambda s: f"{s[0]:.1f}")
    keys = list(NATIVE_RUNS)
    rows = " ".join(f"{table_label(key)} & " + " & ".join(row) + r" \\" + group_rule(keys, r)
                    for r, (key, row) in enumerate(zip(keys, shown)))
    header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{group.split(',')[0]} ({len(m)})}}" for group, m in groups)
    columns = (r"\shortstack{arrow\\account} & \shortstack{chemist's\\arrows} & "
               r"\shortstack{chemist's arrows,\\correct product}")
    table = (
        r"\begin{tabular}{@{}lrrrrrr@{}}\toprule & " + header + r" \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"
        rf"model & {columns} & {columns} \\ \midrule " + rows + r"\bottomrule\end{tabular}"
    )
    caption = (
        rf"Each model's own mechanism read as curly arrows, on {len(drawn)} test steps whose arrows chemists drew "
        r"in PMechDB (polar) and RMechDB (radical): the moves of Arrow Flow Matching, the electron path of "
        r"ELECTRO and the chain of states of the FlowER models, each as trained and fine-tuned on curated "
        r"training steps, either the polar steps alone or the polar and radical steps. \emph{Arrow account}: the share of steps on "
        r"which the mechanism gives arrows at all, that is, every one of its steps conserves electrons. "
        r"\emph{Chemist's arrows}: the share on which these arrows equal the chemist's, over all steps and over "
        r"the steps whose predicted product is correct. Values in \%." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / (NAME + VARIANT) / "arrow_account", table, caption, "16cm")

    paired = []
    for group, members in groups:
        base = [arrow_f1(arrows[PAIRED_AGAINST][k], drawn[k], classes[k]) for k in members]
        grid = []
        for source in NATIVE_RUNS:
            mine = [arrow_f1(arrows[source][k], drawn[k], classes[k]) for k in members]
            both = [n for n, k in enumerate(members) if not correct[source][k] and not correct[PAIRED_AGAINST][k]]
            grid.append([bootstrap(mine), paired_difference(mine, base), str(len(both)),
                         paired_difference([mine[n] for n in both], [base[n] for n in both]) if len(both) >= 5 else "--"])
        paired.append(rf"\midrule\multicolumn{{5}}{{@{{}}l}}{{\emph{{{group}}} ({len(members)} steps)}} \\ \midrule "
                      + " ".join(f"{name} & " + " & ".join(row) + r" \\"
                                 for name, row in zip(map(table_label, NATIVE_RUNS),
                                                      ranked_cells(grid, [True] * len(grid)))))
    table = (
        r"\begin{tabular}{@{}lrrrr@{}}\toprule & \multicolumn{2}{c}{all steps} & \multicolumn{2}{c}{both wrong} \\"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5} model & arrow F1 & difference & steps & difference \\ "
        + " ".join(paired) + r"\bottomrule\end{tabular}"
    )
    caption = (
        r"Arrow F1 of each model's own arrows against the chemist's, the harmonic mean of the multiset precision "
        r"and recall, with zero where the mechanism gives no arrows. \emph{Difference}: from Arrow Flow Matching "
        r"on the same steps, over all steps and over the steps where both predicted products are wrong, with 95\% "
        r"paired-bootstrap intervals." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / (NAME + VARIANT) / "arrow_f1", table, caption, "14cm")
    route_report(results, groups)
    summary_table(results, groups)
    draw_examples(results)



def measures(arrows: list, routes: list | None, drawn: list[Counter], classes: list[np.ndarray],
             members: list[int]) -> list[float]:
    """Account, chemist, first and drawn of one run on some steps, in %; the last two NaN without routes."""
    ranks = np.array([rank(routes[k], drawn[k], classes[k]) for k in members]) if routes else np.full(1, np.nan)
    return [100 * np.mean([arrows[k] is not None for k in members]),
            100 * np.mean([exact(arrows[k], drawn[k], classes[k]) for k in members]),
            100 * np.mean(ranks == 1) if routes else math.nan, 100 * np.mean(np.isfinite(ranks)) if routes else math.nan]


def summary_table(results: dict, groups: list) -> None:
    """The arrows of every model as trained and fine-tuned, as mean and deviation over :data:`ARROW_SEEDS`."""
    drawn, classes = results["drawn"], results["classes"]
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
    save_figure(ROOT / "outputs" / (NAME + VARIANT) / "arrow_seeds", table, caption, "20cm")

def route_report(results: dict, groups: list) -> None:
    """The rank of the chemist's route among sampled mechanisms, and the probabilities along it."""
    drawn, classes, routes = results["drawn"], results["classes"], results["routes"]
    keys = list(routes)
    cells = []
    for key in keys:
        row = []
        for _, members in groups:
            ranks = np.array([rank(routes[key][k], drawn[k], classes[k]) for k in members])
            row += [(100 * np.mean(ranks == 1),), f"{100 * np.mean((ranks > 1) & np.isfinite(ranks)):.1f}",
                    f"{100 * np.mean(np.isinf(ranks)):.1f}"]
        cells.append(row)
    # Only the first column of each group is coloured, the share of steps the chemist's route wins.
    shown = ranked_cells(cells, [True] * len(cells), show=lambda s: f"{s[0]:.1f}")
    rows = " ".join(f"{table_label(key)} & " + " & ".join(row) + r" \\" + group_rule(keys, r)
                    for r, (key, row) in enumerate(zip(keys, shown)))
    header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{group.split(',')[0]} ({len(m)})}}" for group, m in groups)
    columns = r"first & lower & never drawn"
    table = (
        r"\begin{tabular}{@{}lrrrrrr@{}}\toprule & " + header + r" \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"
        rf"model & {columns} & {columns} \\ \midrule " + rows + r"\bottomrule\end{tabular}"
    )
    caption = (
        rf"Where the chemist's mechanism ranks among the mechanisms a model considers. Each model draws {SAMPLES} "
        r"mechanisms with its own sampler on every chemist-arrow test step, and equal arrow sets, up to "
        r"symmetry, are merged, each with the best score it was drawn with. \emph{First}: the chemist's arrows "
        r"are the best-scored mechanism. \emph{Lower}: they are drawn, below another mechanism. \emph{Never "
        r"drawn}: no sample gives them. Only Arrow Flow Matching and ELECTRO score arrows, so only they take "
        r"part. Values in \%. The first three places of the first column of each group are coloured as in the "
        r"paper's table."
    )
    save_figure(ROOT / "outputs" / (NAME + VARIANT) / "route_rank", table, caption, "16cm")
    route_probability(results, groups)


def route_probability(results: dict, groups: list) -> None:
    """Probability of each decision along the chemist's route, and of stopping before it ends."""
    routes = results["routes"]
    runs = [key for key in routes if family(key) == "afm"]
    styles = {AFM: ("ink", "*")} | {finetuned(AFM, v): style for v, style in FINETUNE_STYLES.items()}
    panels = ""
    for g, (group, members) in enumerate(groups):
        kept = [k for k in members if routes[AFM][k]["ordered"]]
        longest = min(ROUTE_POSITIONS, max(routes[AFM][k]["moves"] for k in kept))
        for quantity, (label, values) in enumerate((
                ("probability of the chemist's decision", lambda r, p: r["decision"][p] if p < len(r["decision"]) else None),
                ("probability of stopping early", lambda r, p: r["stop"][p] if p < len(r["stop"]) else None))):
            lines = ""
            for key in runs:
                color, mark = styles[key]
                points = [(p + 1, [v for k in kept for v in [values(routes[key][k], p)] if v is not None])
                          for p in range(longest + 1 - quantity)]
                lines += (rf"\addplot[color={color}, mark={mark}, thick] coordinates {{"
                          + " ".join(f"({x},{np.mean(v):.4f})" for x, v in points if v) + "};"
                          + (rf"\addlegendentry{{{table_label(key).removeprefix(chr(92) + 'quad ')}}}"
                             if g == quantity == 0 else ""))
            panels += (rf"\nextgroupplot[title={{{group.split(',')[0]}}}, ylabel={{{label}}}, "
                       rf"xlabel={{{'decision' if quantity == 0 else 'moves taken'}}}]" + lines)
    body = (
        r"\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 2, horizontal sep=56pt, vertical sep=54pt, "
        r"columns=2}, width=7cm, height=5cm, ymin=0, ymax=1.02, xtick distance=1, label style={font=\small}, "
        r"tick label style={font=\scriptsize}, title style={font=\small}, grid=major, grid style={dashed,opacity=0.3}, "
        r"legend style={font=\scriptsize, draw=none, legend columns=3, at={(1.1,1.25)}, anchor=south}]" + panels
        + r"\end{groupplot}\end{tikzpicture}"
    )
    caption = (
        r"Arrow Flow Matching along the chemist's route, teacher-forced. The chemist's arrows are expanded into "
        r"moves in the greedy admissible order of the training bridge, and the network scores every decision "
        r"of this route. Top: the mean probability of the chemist's decision at each position, the last "
        r"decision of a route being its stop. Bottom: the mean probability of stopping after each move of a "
        r"route that has not ended, a premature stop. One line per run, as trained and fine-tuned."
    )
    save_figure(ROOT / "outputs" / (NAME + VARIANT) / "route_probability", body, caption, "15cm")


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
    save_drawing(ROOT / "outputs" / (NAME + VARIANT) / "chemist_trajectories", stacked_rows(rows), caption)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_GPU, GPU)
