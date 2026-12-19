"""Measurements of the data, and the states the move bridge passes through.

Paper outputs
-------------
* Table 26, the intermediate states of the random test steps with two moves or more, from the *states*
  stage.
* The counts the appendix quotes, from the *counts* stage. They are the moves per step (``\\nMovesMean``),
  the steps the alphabet expresses, the non-conserving candidates of an untrained roll-out under the naive
  and under the enumerated table (Appendix G.3), and the candidates the stale aromatic flags would lose
  (Appendix K.2). All of them are written to ``measure_table.pdf``, which the paper quotes and does not
  include.

*States*.  Every step of the random part is written as the ordered moves of the
training bridge (:func:`models.afm.decompose`), and the states between the
reactant and the product are read twice.  *Moves* takes every prefix of the
ordered moves, the states the network is trained on and the sampler visits.
*Arrows* merges the moves into the arrows a chemist draws
(:func:`scripts.utils.chemist_form`), which joins the two halves of a bond
migration, and applies them one at a time in the order of their first move.  A
state is a valid molecule when every atom has a local state the table accepts,
the condition under which the chain may stop.

*Counts*.  Every statement of the appendix that rests on a count of the data is
measured here, on one of two sets only.

1. The whole test split, for every count that needs no model.  Per step: whether
   the matrices are integral and their largest bond order, the implicit hydrogens
   of the reactant, identity steps, the number of moves of the decomposition, odd
   diagonal entries and odd diagonal changes (and which element pair a
   single-electron step joins), the largest total pair count of every element,
   whether the arrows of the step admit an order whose every prefix passes the
   table, whether its moves do, whether the unordered moves pass through a bond of
   order four, whether the greedy ordering fails, and whether the product reads
   back with and without the stale aromatic flags of the reconstruction template.
2. The random part of the analysis subset
   (:func:`scripts.utils.analysis_subset`), for the three counts that need a
   roll-out of Arrow Flow Matching (nano): the non-conserving candidates of the
   untrained network under the naive table (one splitting of single bonds, parse
   only) and under the enumerated table, the candidates of the latter that the
   stale aromatic flags would fail to read back, and the beam slots of the trained
   network that hold no trajectory, which the decoder before its fix filled with
   masked moves.

Every network runs on the CPU cores of the job, with ``torch.compile`` off.

Run from the repository root::

    python -m scripts.experiment_14                  # both missing stages
    python -m scripts.experiment_14 --run states     # one stage (inside a job)
    python -m scripts.experiment_14 --report-only    # the table and the counts

Outputs in ``outputs/experiment_14``: ``states.pkl`` with ``tables.md``, and
``counts.pkl`` with ``measure_table.pdf``.
"""
import math
import os
import sys
from collections import Counter

import numpy as np
import torch
from rdkit import Chem

from arrow_flow_matching.chem import (
    ELEM_LIST, apply_arrow, electron_arrows, extract_changes, mol_from_be_matrix, mol_from_mapped_smiles,
    product_mapped_smiles_from_be,
)
from data import read_steps
from models.afm import (
    BOND_TO_LONE, COLLIGATION, HOMOLYSIS, LONE_TO_BOND, MAX_BETA, MAX_BOND, MAX_DIAG, apply_move, decompose, in_sector,
    local_state, local_table, pair_moves, probe_smiles, radical_moves,
)
from scripts.utils import (
    ANALYSIS_CPU, ANALYSIS_MEM, BB, BUDGET, DATA_ROOT, REPORT_ONLY_FLAG, RUN_FLAG, _EXPANSION, analysis_subset,
    apply_arrows, autocast, batches, chemist_form, load_model, load_results, load_truth, markdown, output_dir, pmap,
    prefix_states, queued, random_part, save_figure, save_markdown, save_results, step_matrices, submit,
)
from arrow_flow_matching.chem import composition

NAME = "experiment_14"
#: The two stages, each a key of :data:`STAGES`, with the queue and the cores of its job.
STATES, COUNTS = "states", "counts"
#: The counts stage reads the whole test split and runs the networks on the CPU, so it takes a full node for a day.
COUNTS_QUEUE = ("amd", "23:00:00")
COUNTS_CORES = 96
STATES_CORES = 32


# ---------------------------------------------------------------------------
# Counts of the data and of an untrained roll-out
# ---------------------------------------------------------------------------

def _gate(x: np.ndarray, ids: np.ndarray) -> bool:
    """Is ``x`` inside the state space with every atom in a local state the table accepts?"""
    off = x[~np.eye(len(x), dtype=bool)]
    return bool(off.min() >= 0 and off.max() <= MAX_BOND and np.diagonal(x).min() >= 0 and in_sector(x, ids))


def _orderable(ids: np.ndarray, start: np.ndarray, increments: list[np.ndarray]) -> bool:
    """Is there an order of ``increments`` whose every prefix, applied to ``start``, passes :func:`_gate`?

    The state after a set of increments does not depend on their order, so the
    search runs over subsets, each visited once.
    """
    full = (1 << len(increments)) - 1
    seen, frontier = {0}, [0]
    while frontier:
        mask = frontier.pop()
        x = start + sum((increments[k] for k in range(len(increments)) if mask >> k & 1), np.zeros_like(start))
        for k in range(len(increments)):
            grown = mask | 1 << k
            if grown not in seen and _gate(x + increments[k], ids):
                seen.add(grown)
                frontier.append(grown)
    return full in seen


def _move_increment(n: int, move: tuple) -> np.ndarray:
    """The matrix one move adds."""
    x = np.zeros((n, n))
    apply_move(x, *move)
    return x


def _passes_order_four(start: np.ndarray, moves: list[tuple]) -> bool:
    """Do ``moves``, applied in their given order, pass through a bond of order above :data:`MAX_BOND`?"""
    x = start.copy()
    over = False
    for move in moves:
        apply_move(x, *move)
        over = over or x[~np.eye(len(x), dtype=bool)].max() > MAX_BOND
    return over


def _stale_readback(template: Chem.Mol, product_be: np.ndarray) -> bool:
    """Does the product read back when the template's aromatic flags are left on its atoms?

    This is the reconstruction before its correction (Appendix K.3 of the paper).
    """
    mol = mol_from_be_matrix(template, product_be)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(template.GetAtomWithIdx(atom.GetIdx()).GetIsAromatic())
    return Chem.MolFromSmiles(Chem.MolToSmiles(mol)) is not None


def _step(step: tuple[str, str, str]) -> dict:
    """Every model-free count of one test step.

    Parameters
    ----------
    step : tuple of str
        ``(reactant, product, tag)`` in atom-mapped SMILES.

    Returns
    -------
    dict
        The per-step values the report aggregates.
    """
    ids, rbe, pbe = step_matrices(step[0], step[1])
    ids = ids.astype(np.int64)
    template = mol_from_mapped_smiles(step[0])
    off = ~np.eye(len(rbe), dtype=bool)
    both = np.concatenate([rbe[off], pbe[off]])
    changes = extract_changes(rbe, pbe)
    odd_step = any(delta % 2 for _, delta in changes.lone)
    identity = changes.is_empty()
    radical = radical_moves(changes) if odd_step else None
    moves = [] if identity else radical if odd_step else pair_moves(rbe, pbe)
    arrows = None if identity or odd_step else electron_arrows(rbe, pbe)
    ordered = decompose(ids, rbe, pbe)
    cmax: dict[str, float] = {}
    for matrix in (rbe, pbe):
        diag, beta = local_state(matrix)
        for z, c in zip(ids, diag / 2 + beta):
            cmax[ELEM_LIST[z]] = max(cmax.get(ELEM_LIST[z], 0.0), float(c))
    n = len(rbe)
    return {
        "fractional": bool(np.abs(both - np.rint(both)).max() > 1e-6),
        "max_bond": float(both.max()),
        "implicit_h": sum(atom.GetTotalNumHs() for atom in template.GetAtoms()),
        "identity": identity,
        "moves": None if ordered is None else len(ordered),
        "odd_atoms": Counter(ELEM_LIST[z] for z, d in zip(ids, np.rint(np.diagonal(rbe)).astype(int)) if d % 2),
        "odd_step": odd_step,
        "radical_pair": None if radical is None else tuple(sorted(ELEM_LIST[ids[a]] for a in radical[0][1:])),
        "cmax": cmax,
        "arrow_jam": None if arrows is None else not _orderable(ids, rbe, [apply_arrow(np.zeros((n, n)), a) for a in arrows]),
        "move_jam": None if moves is None or identity else not _orderable(ids, rbe, [_move_increment(n, m) for m in moves]),
        "order_four": None if moves is None or identity else _passes_order_four(rbe, moves),
        "greedy_fails": moves is not None and not identity and in_sector(pbe, ids) and ordered is None,
        "fresh_fails": product_mapped_smiles_from_be(template, pbe) == "",
        "stale_fails": not _stale_readback(template, pbe),
    }


def _naive_cell(cell: tuple[int, int, int]) -> bool:
    """The naive probe of one local state: one splitting of single bonds, which only has to parse."""
    z, diag, beta = cell
    return composition(probe_smiles(ELEM_LIST[z], diag, (1,) * beta)[0]) is not None


def naive_table() -> np.ndarray:
    """The table the naive probe gives, in the layout of :func:`models.afm.local_table`."""
    cells = [(z, d, b) for z in range(1, len(ELEM_LIST)) for d in range(MAX_DIAG + 1) for b in range(MAX_BETA + 1)]
    table = np.zeros((len(ELEM_LIST), MAX_DIAG + 1, MAX_BETA + 1), dtype=bool)
    table[0, 0, 0] = True
    table[tuple(np.array(cells).T)] = pmap(_naive_cell, cells, chunksize=16)
    return table


def _candidates(network, collate, cfg, steps: list) -> list[list[tuple]]:
    """Decode ``steps`` with ``network`` and return the ``(mapped_smiles, score)`` candidates per step."""
    out: list[list[tuple]] = [[] for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, cfg.model.get("eval_batch_size", cfg.eval_batch_size)):
            for i, candidates in zip(group, network.mapped_candidates(batch, BUDGET)):
                out[i] = candidates
    return out


def _stale_candidate(pair: tuple[str, str]) -> bool:
    """Would the stale aromatic flags fail to read back a candidate that reconstructs?"""
    reactant, smiles = pair
    return not _stale_readback(mol_from_mapped_smiles(reactant), step_matrices(reactant, smiles)[2])


def _nonconserving(steps: list, candidates: list[list[tuple]]) -> int:
    """How many candidates carry an electron count other than their reactant's."""
    return sum(
        composition(smiles) is None or composition(smiles)[2] != composition(step[0])[2]
        for step, cands in zip(steps, candidates) for smiles, _ in cands
    )


def compute_counts() -> dict:
    """Aggregate the per-step counts of the test split and the three roll-out counts."""
    torch.set_num_threads(COUNTS_CORES)
    torch._dynamo.config.disable = True
    records = pmap(_step, read_steps(os.path.join(DATA_ROOT, "test.txt")))
    subset = [s for s in analysis_subset() if random_part(s)]
    network, collate, cfg = load_model("afm", trained=False)
    network.hparams.decode = "sample"
    rollouts = {}
    for name, table in (("naive", naive_table()), ("enumerated", local_table())):
        network.table = torch.as_tensor(table)
        candidates = _candidates(network, collate, cfg, subset)
        rollouts[name] = _nonconserving(subset, candidates)
    rollouts["stale"] = sum(pmap(_stale_candidate, [
        (step[0], smiles) for step, cands in zip(subset, candidates) for smiles, _ in cands if smiles]))
    network, collate, cfg = load_model("afm")
    beam = _candidates(network, collate, cfg, subset)
    rollouts["empty_slots"] = sum(not math.isfinite(score.logp) for cands in beam for _, score in cands)
    rollouts["candidates"] = BUDGET * len(subset)
    return {"records": records, "rollouts": rollouts, "subset": len(subset)}


def report_counts(results: dict) -> None:
    """Write the table of measurements."""
    records, rollouts = results["records"], results["rollouts"]
    total = len(records)
    usable = [r for r in records if r["moves"] is not None]
    odd = [r for r in records if r["odd_step"]]
    arrowed = [r for r in records if r["arrow_jam"] is not None]
    moved = [r for r in records if r["move_jam"] is not None]
    odd_atoms = sum((r["odd_atoms"] for r in records), Counter())
    cmax: dict[str, float] = {}
    for r in records:
        for element, c in r["cmax"].items():
            cmax[element] = max(cmax.get(element, 0.0), c)
    pairs = Counter(r["radical_pair"] for r in odd)
    rows = [
        ("test steps", f"{total:,}"),
        ("matrices with a fractional off-diagonal entry", f"{sum(r['fractional'] for r in records):,}"),
        ("largest bond order", f"{max(r['max_bond'] for r in records):g}"),
        ("implicit hydrogens on the reactants", f"{sum(r['implicit_h'] for r in records):,}"),
        ("identity steps", f"{100 * np.mean([r['identity'] for r in records]):.2f}\\%"),
        ("steps the alphabet expresses", f"{len(usable):,}"),
        ("moves per step, mean; maximum", f"{np.mean([r['moves'] for r in usable]):.2f}; {max(r['moves'] for r in usable)}"),
        ("reactants with an odd diagonal entry",
         f"{100 * np.mean([bool(r['odd_atoms']) for r in records]):.2f}\\%"),
        ("atoms with an odd diagonal entry", ", ".join(f"{e} {c:,}" for e, c in odd_atoms.most_common())),
        ("steps with an odd diagonal change", f"{100 * len(odd) / total:.2f}\\%"),
        ("single-electron steps by element pair",
         ", ".join(f"{'--'.join(p) if p else 'none'} {c:,}" for p, c in pairs.most_common())),
        ("steps with arrows, no arrow order through the table",
         f"{sum(r['arrow_jam'] for r in arrowed):,} of {len(arrowed):,}"),
        ("non-identity steps with moves, no move order through the table",
         f"{sum(r['move_jam'] for r in moved):,} of {len(moved):,}"),
        ("unordered moves through a bond of order four", f"{sum(r['order_four'] for r in moved):,} of {len(moved):,}"),
        ("steps the greedy ordering fails on", f"{sum(r['greedy_fails'] for r in records):,}"),
        ("products that fail to read back, corrected template", f"{sum(r['fresh_fails'] for r in records):,}"),
        ("products that fail to read back, stale aromatic flags", f"{sum(r['stale_fails'] for r in records):,}"),
        ("largest total pair count per element", ", ".join(f"{e} {c:g}" for e, c in sorted(cmax.items()))),
        ("roll-out subset (steps)", f"{results['subset']:,}"),
        ("untrained roll-out, non-conserving candidates, naive table",
         f"{rollouts['naive']:,} of {rollouts['candidates']:,}"),
        ("untrained roll-out, non-conserving candidates, enumerated table",
         f"{rollouts['enumerated']:,} of {rollouts['candidates']:,}"),
        ("untrained roll-out, enumerated table, candidates lost to stale aromatic flags",
         f"{rollouts['stale']:,} of {rollouts['candidates']:,}"),
        ("trained beam, slots without a trajectory", f"{rollouts['empty_slots']:,} of {rollouts['candidates']:,}"),
    ]
    body = (
        r"\begin{tabular}{@{}p{8cm}p{8cm}@{}}\toprule quantity & value \\ \midrule "
        + " ".join(rf"{q} & {v} \\" for q, v in rows)
        + r" \bottomrule\end{tabular}"
    )
    caption = (
        r"Model-free counts over the whole test split and roll-out counts of Arrow Flow Matching (nano) over the "
        r"random part of the analysis subset, ten candidates per step."
    )
    save_figure(output_dir(NAME) / "measure_table", body, caption, "17.5cm")
    for q, v in rows:
        print(f"{q}: {v}", flush=True)


# ---------------------------------------------------------------------------
# The states the bridge passes through
# ---------------------------------------------------------------------------

def position(arrow: tuple, moves: list[tuple]) -> int:
    """Where the first move of an arrow stands in the ordered moves, the atoms of a single-electron move unordered."""
    kind, i, j = _EXPANSION[arrow[0]](*arrow[1:])[0]
    return next(k for k, m in enumerate(moves)
                if m == (kind, i, j) or (kind in (HOMOLYSIS, COLLIGATION) and m == (kind, j, i)))


def read(task: tuple) -> dict:
    """Whether each intermediate state of one step lies in the sector, by moves and by arrows."""
    (reactant, product, _), moves = task
    ids, rbe, _ = step_matrices(reactant, product)
    arrows = sorted(chemist_form(moves).elements(), key=lambda a: position(a, moves))
    by_arrows = [apply_arrows(rbe, Counter(arrows[:k])) for k in range(1, len(arrows))]
    return {"moves": [in_sector(x, ids) for x in prefix_states(rbe, moves)[1:-1]],
            "arrows": [in_sector(x, ids) for x in by_arrows],
            "migrations": sum(a[0] == BB for a in arrows), "pair_moves": sum(m[0] in (BOND_TO_LONE, LONE_TO_BOND)
                                                                            for m in moves)}


def compute_states() -> list[dict]:
    """The reading of every step of the random part whose bridge has an intermediate state."""
    truth = load_truth()
    tasks = [(s, m) for s, m in zip(truth["steps"], truth["reference"]) if random_part(s) and m and len(m) > 1]
    return pmap(read, tasks, 16)


def report_states(results: list[dict]) -> None:
    """Share of intermediate states, and of steps, whose every atom the table accepts."""
    rows = []
    for level in ("moves", "arrows"):
        states = [v for r in results for v in r[level]]
        stepped = [r[level] for r in results if r[level]]
        rows.append([level, str(len(stepped)), str(len(states)), f"{np.mean(states):.4f}",
                     f"{np.mean([all(s) for s in stepped]):.4f}"])
    text = ("### Intermediate states of the move bridge, random test steps with two moves or more\n\n"
            + markdown(["read by", "steps with an intermediate state", "intermediate states", "states valid",
                        "steps with every state valid"], rows)
            + f"\nSteps: {len(results)}. Bond migrations among their arrows: "
              f"{sum(r['migrations'] for r in results)}, pair moves: {sum(r['pair_moves'] for r in results)}.\n")
    save_markdown(NAME, "tables.md", text)
    print(text)


# ---------------------------------------------------------------------------
# The two stages under one command line
# ---------------------------------------------------------------------------

#: Per stage, what computes it, what reports it, and the queue and cores of its job.
STAGES = {
    STATES: (compute_states, report_states, ANALYSIS_CPU, STATES_CORES),
    COUNTS: (compute_counts, report_counts, COUNTS_QUEUE, COUNTS_CORES),
}


def report() -> None:
    """Redraw whichever stages are on disk."""
    for stage, (_, draw, _, _) in STAGES.items():
        if (output_dir(NAME) / f"{stage}.pkl").exists():
            draw(load_results(NAME, f"{stage}.pkl"))


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    if flag == RUN_FLAG:
        stage = sys.argv[2]
        compute, draw = STAGES[stage][:2]
        results = compute()
        save_results(NAME, results, f"{stage}.pkl")
        draw(results)
        return
    waiting = queued()
    for stage, (_, _, queue, cores) in STAGES.items():
        if (output_dir(NAME) / f"{stage}.pkl").exists() or f"{NAME}_{stage}" in waiting:
            continue
        job = submit(f"{NAME}_{stage}", queue, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {stage}\n",
                     cpus=cores)
        print(f"Submitted {stage} as job {job} on {queue[0]}")


if __name__ == "__main__":
    main()
