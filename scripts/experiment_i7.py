"""I7. Probing the encoder: does training on arrows shape a picture of electron flow?

The three flow models share one transformer stack and differ in what it is
trained to output: moves (Arrow Flow Matching), per-entry categories (Discrete
FlowER) or a continuous velocity (Continuous FlowER).  Linear probes read their
final atom embeddings.

The encoders see matched inputs.  For every probed step the reference path
``x_0 = B^r, x_1, ..., x_m = B^p`` of the training bridge is formed, and at each
state ``x_k`` before a move (``k < m``) every encoder receives that state:
Arrow Flow Matching with move count ``k``, Discrete FlowER at bridge time
``k / m``, and Continuous FlowER at time ``k / m`` with the input noise it was
trained with.  The labels describe what is still to happen from ``x_k``:

* *remaining* -- the atom's row differs between ``x_k`` and ``B^p``;
* *next move* -- the atom is one of the two atoms of the next reference move
  ``y_k``, which is Arrow Flow Matching's own training target at ``x_k``;
* *gives* and *receives* -- the atom owns fewer or more valence electrons in
  ``B^p`` than in ``x_k`` (lone electrons plus one per bonding pair);
* *random* -- a label drawn at the base rate of *remaining*, the floor.

A probe on the one-hot element and a probe on an untrained copy of Arrow Flow
Matching are the controls.  Arrow Flow Matching's own head is read out as well:
the probability of the admissible moves that touch an atom scores that atom.
The probes are logistic regressions on standardised embeddings, trained on the
states of 80% of the steps and scored on the other 20%.

Outputs in ``outputs/experiment_i7``: ``probe_precision`` and ``probe_table``.
"""
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem import ELEM_LIST
from scripts.utils import (
    ANALYSIS_GPU, DISPLAY_NAMES, GPU, NUM_MOVES, ROOT, autocast, batches, color, experiment, load_model,
    load_truth, prefix_states, random_part, ranked_cells, save_figure, step_matrices,
)

NAME = "experiment_i7"
#: Steps probed; each gives one state per reference move, about 112 atoms each.
STEPS = 1000
LABELS = ("remaining", "next move", "gives", "receives", "random")
#: The encoders probed, as ``(key, model, trained, legend text)``.
ENCODERS = (
    ("afm", "afm", True, DISPLAY_NAMES["afm"]),
    ("flower_discrete", "flower_discrete", True, DISPLAY_NAMES["flower_discrete"]),
    ("flower", "flower", True, DISPLAY_NAMES["flower"]),
    ("untrained", "afm", False, "Arrow Flow Matching, untrained"),
)


def owned(matrix: np.ndarray) -> np.ndarray:
    """Valence electrons each atom owns: its lone electrons plus one per bonding pair."""
    return matrix.sum(1)


def step_states(task: tuple[str, str, list[tuple]]) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """The states before each reference move of a step, with the labels of every atom there.

    Returns
    -------
    list of (int, np.ndarray, np.ndarray)
        Per state ``x_k``: ``k``, the state, and a ``(N, 5)`` label array in the
        order *remaining*, *next move*, *gives*, *receives*, element index.
    """
    reactant, product, moves = task
    ids, rbe, pbe = step_matrices(reactant, product)
    out = []
    for k, state in enumerate(prefix_states(rbe, moves)[:-1]):
        delta = owned(pbe) - owned(state)
        nxt = np.isin(np.arange(len(ids)), moves[k][1:])
        labels = np.stack([np.abs(pbe - state).sum(1) > 0, nxt, delta < 0, delta > 0, ids], 1).astype(int)
        out.append((k, state, labels))
    return out


@torch.no_grad()
def embeddings(model: str, trained: bool, steps: list, states: list) -> tuple[np.ndarray, np.ndarray]:
    """Final atom representations of one encoder at every probed state, and Arrow Flow Matching's head readout.

    Parameters
    ----------
    model : str
        Model key.
    trained : bool
        Whether to load the trained weights.
    steps : list
        The probed steps.
    states : list
        Per step, the output of :func:`step_states`.

    Returns
    -------
    tuple of np.ndarray
        ``(features, head)``: one row per atom and state, and the head readout
        per atom (zeros for the other encoders).
    """
    network, collate, _ = load_model(model, trained=trained)
    encoder = network.encoder._orig_mod
    captured = []
    encoder.norm.register_forward_hook(lambda module, args, out: captured.append(out.float()))
    rows: list[list[np.ndarray]] = [[] for _ in steps]
    heads: list[list[np.ndarray]] = [[] for _ in steps]
    for group, batch in batches(steps, collate, 8):
        lengths = batch["lengths"]
        n = batch["src"].shape[1]
        node = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
        pair = node[:, None] & node[:, :, None]
        source = batch["src"].masked_fill(~pair, 0.0)
        depth = max(len(states[i]) for i in group)
        for k in range(depth):
            live = [j for j, i in enumerate(group) if k < len(states[i])]
            state = source.clone()
            for j in live:
                size = int(lengths[j])
                state[j, :size, :size] = torch.as_tensor(states[group[j]][k][1], device=state.device)
            span = torch.tensor([len(states[i]) for i in group], device=state.device, dtype=torch.float)
            captured.clear()
            readout = torch.zeros(len(group), n, device=state.device)
            with autocast():
                if model == "flower":
                    noisy = state + network._noise(pair.float()) * network.sigma
                    encoder(batch["atom_ids"], lengths, noisy, k / span)
                elif model == "flower_discrete":
                    encoder(batch["atom_ids"], lengths, state.long(), source.long(), k / span)
                else:
                    encoder(batch["atom_ids"], lengths, state.long(), source.long(), torch.full_like(span, k))
                    probs = network._score(batch["atom_ids"], lengths, state.long(), source.long(),
                                           torch.full_like(span, k)).exp()
                    per_pair = probs[:, :-1].view(len(group), NUM_MOVES, n, n).sum(1)
                    readout = per_pair.sum(2) + per_pair.sum(1)
            for j in live:
                size = int(lengths[j])
                rows[group[j]].append(captured[0][j, :size].cpu().numpy())
                heads[group[j]].append(readout[j, :size].float().cpu().numpy())
    return (np.concatenate([np.concatenate(r) for r in rows]), np.concatenate([np.concatenate(h) for h in heads]))


def probe(features: np.ndarray, target: np.ndarray, train: np.ndarray) -> tuple[float, float]:
    """AUROC and average precision of a logistic probe on the held-out atoms."""
    scaler = StandardScaler().fit(features[train])
    classifier = LogisticRegression(max_iter=3000, C=0.5).fit(scaler.transform(features[train]), target[train])
    score = classifier.decision_function(scaler.transform(features[~train]))
    return float(roc_auc_score(target[~train], score)), float(average_precision_score(target[~train], score))


def compute() -> dict:
    """Embeddings of every encoder at matched states, the labels, and the probes."""
    truth = load_truth()
    pool = [i for i, (s, ref) in enumerate(zip(truth["steps"], truth["reference"])) if random_part(s) and ref]
    chosen = random.Random(0).sample(pool, STEPS)
    steps = [truth["steps"][i] for i in chosen]
    states = [step_states((s[0], s[1], truth["reference"][i])) for s, i in zip(steps, chosen)]
    y = np.concatenate([lab for st in states for _, _, lab in st])
    owner = np.concatenate([np.full(len(lab), k) for k, st in enumerate(states) for _, _, lab in st])
    train = np.isin(owner, random.Random(1).sample(range(STEPS), int(0.8 * STEPS)))
    rng = np.random.default_rng(0)
    targets = {"remaining": y[:, 0], "next move": y[:, 1], "gives": y[:, 2], "receives": y[:, 3],
               "random": (rng.random(len(y)) < y[:, 0].mean()).astype(int)}
    features, head = {}, None
    for key, model, trained, _ in ENCODERS:
        features[key], readout = embeddings(model, trained, steps, states)
        head = readout if key == "afm" else head
    features["element"] = np.eye(len(ELEM_LIST))[y[:, 4]]
    scores = {key: {label: probe(f, targets[label], train) for label in LABELS} for key, f in features.items()}
    scores["head"] = {label: (float(roc_auc_score(targets[label][~train], head[~train])),
                              float(average_precision_score(targets[label][~train], head[~train]))) for label in LABELS}
    return {"scores": scores, "rates": {label: float(t.mean()) for label, t in targets.items()}, "atoms": len(y),
            "states": sum(len(st) for st in states), "steps": STEPS}


def report(results: dict) -> None:
    """Grouped bars of the probe average precision and the table with AUROC and AP."""
    scores = results["scores"]
    series = [(key, text, color(model) + ("" if trained else "!40")) for key, model, trained, text in ENCODERS]
    series += [("element", "element of the atom only", "muted!50"), ("head", "Arrow Flow Matching's own head", "okc")]
    names = ",".join(f"{{{label}}}" for label in LABELS)
    plots = "".join(
        rf"\addplot[fill={c}, draw=ink!50] coordinates {{"
        + " ".join(f"({k},{scores[key][label][1]:.4f})" for k, label in enumerate(LABELS)) + rf"}};\addlegendentry{{{text}}}"
        for key, text, c in series
    )
    body = (
        r"\begin{tikzpicture}\begin{axis}[ybar, bar width=6pt, width=15cm, height=6.5cm, ymin=0, ymax=1.0, "
        rf"xtick={{0,...,{len(LABELS) - 1}}}, xticklabels={{{names}}}, enlarge x limits=0.14, "
        r"ylabel={average precision on held-out atoms}, ymajorgrids=true, grid style={dashed,opacity=0.3}, "
        r"label style={font=\small}, tick label style={font=\small}, legend style={font=\scriptsize, draw=none, "
        r"fill=none, at={(0.5,-0.18)}, anchor=north}, legend columns=3]" + plots + r"\end{axis}\end{tikzpicture}"
    )
    rates = results["rates"]
    caption = (
        rf"Linear probes on the final atom embeddings of each encoder at the states before each reference move of "
        rf"{results['steps']:,} test steps ({results['states']:,} states, {results['atoms']:,} atom rows). Every "
        r"encoder receives the same partially executed mechanism $x_k$: Arrow Flow Matching with move count $k$, "
        r"Discrete FlowER at time $k/m$, Continuous FlowER at time $k/m$ with its input noise. Labels: the atom "
        rf"still changes before $B^p$ ({100 * rates['remaining']:.1f}\% of rows), belongs to the next reference "
        rf"move ({100 * rates['next move']:.1f}\%), ends owning fewer ({100 * rates['gives']:.1f}\%) or more "
        rf"({100 * rates['receives']:.1f}\%) valence electrons; the random label has the rate of the first. Bars "
        r"show the average precision, whose floor is the label's base rate. The green bar is no probe but Arrow "
        r"Flow Matching's own head, which scores an atom by the probability of the moves that touch it. Probes "
        r"are trained on the states of 80\% of the steps and scored on the rest."
    )
    save_figure(ROOT / "outputs" / NAME / "probe_precision", body,
                "I7. What do the encoders know about electron flow?", caption, "16.5cm")
    # The random label is a control at its base rate, so its column does not compete.
    grid = [[f"{scores[key][label][m]:.3f}" if label == "random" else (scores[key][label][m],)
             for label in LABELS for m in (0, 1)] for key, _, _ in series]
    cells = ranked_cells(grid, [True] * len(grid), show=lambda s: f"{s[0]:.3f}")
    rows = " ".join(f"{text} & " + " & ".join(row) + r" \\" for (_, text, _), row in zip(series, cells))
    header = " & ".join(rf"\multicolumn{{2}}{{c}}{{{label}}}" for label in LABELS)
    rule = "".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(LABELS)))
    table = (r"\begin{tabular}{@{}l" + "rr" * len(LABELS) + r"@{}}\toprule encoder & " + header + r" \\" + rule
             + " & " + " & ".join(["AUROC & AP"] * len(LABELS)) + r" \\ \midrule " + rows + r"\bottomrule\end{tabular}")
    save_figure(ROOT / "outputs" / NAME / "probe_table", table, "I7. Probe scores in numbers",
                r"AUROC and average precision (AP) on the held-out atoms. The AP of a random score equals the base "
                r"rate of the label. The first three places of each column but the random control are coloured "
                r"as in the paper's table.", "19cm")


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_GPU, GPU)
