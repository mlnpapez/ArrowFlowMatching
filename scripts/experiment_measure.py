"""The dataset measurements behind the qualitative statements of the paper's appendix.

Every statement of the appendix that rests on a count of the data is measured
here, and each count is taken on one of two sets only.

1. The whole test split, for every count that needs no model.  Per step:
   whether the matrices are integral and their largest bond order, the implicit
   hydrogens of the reactant, identity steps, the number of moves of the
   decomposition, odd diagonal entries and odd diagonal changes (and which
   element pair a single-electron step joins), the largest total pair count of
   every element, whether the arrows of the step admit an order whose every
   prefix passes the table, whether its moves do, whether the unordered moves
   pass through a bond of order four, whether the greedy ordering fails, and
   whether the product reads back with and without the stale aromatic flags of
   the reconstruction template.
2. The random part of the analysis subset (:func:`scripts.utils.analysis_subset`),
   for the three counts that need a roll-out of Arrow Flow Matching (nano): the
   non-conserving candidates of the untrained network under the naive table (one
   splitting of single bonds, parse only) and under the enumerated table, the
   candidates of the latter that the stale aromatic flags would fail to read
   back, and the beam slots of the trained network that hold no trajectory, which the
   decoder before its fix filled with masked moves.

Every network runs on the CPU cores of the job, with ``torch.compile`` off.

Run from the repository root::

    python -m scripts.experiment_measure                # submit one CPU job
    python -m scripts.experiment_measure --report-only  # redraw the table
"""
import math
import os
from collections import Counter

import numpy as np
import torch
from rdkit import Chem

from chem import (
    ELEM_LIST, apply_arrow, electron_arrows, extract_changes, mol_from_be_matrix, mol_from_mapped_smiles,
    product_mapped_smiles_from_be,
)
from data import read_steps
from models.afm import (
    MAX_BETA, MAX_BOND, MAX_DIAG, apply_move, decompose, in_sector, local_state, local_table, pair_moves,
    probe_smiles, radical_moves,
)
from scripts.utils import (
    BUDGET, DATA_ROOT, ROOT, analysis_subset, autocast, batches, experiment, load_model, pmap, random_part,
    save_figure, step_matrices,
)
from utils import composition

NAME = "experiment_measure"
#: The queue of the job: a full CPU node for up to a day.
QUEUE = ("amd", "23:00:00")
#: Cores of the job, shared by the RDKit pool and the CPU networks.
CORES = 96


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


def compute() -> dict:
    """Aggregate the per-step counts of the test split and the three roll-out counts."""
    torch.set_num_threads(CORES)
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


def report(results: dict) -> None:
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
    save_figure(ROOT / "outputs" / NAME / "measure_table", body, "Measurements on the dataset", caption, "17.5cm")
    for q, v in rows:
        print(f"{q}: {v}", flush=True)


if __name__ == "__main__":
    experiment(NAME, compute, report, QUEUE, cpus=CORES)
