"""R2. Audit of the candidates Arrow Flow Matching emits on the whole test split.

Arrow Flow Matching (nano) decodes every test step under the paper's protocol,
ten sampled trajectories ranked by frequency, through the model's own sampler
with every trajectory recorded (:func:`scripts.utils.afm_trace`) and the model's
own read-back fallback (:func:`models.afm._emit`).  Per candidate the audit keeps

* whether the chain stopped by itself or hit the move budget, in which case it
  emits the last state at which it was allowed to stop;
* whether the read-back failed, in which case the reactant is emitted;
* whether the emitted candidate is the reactant, and whether the step itself is an
  identity step;
* the four checks of the paper's metrics, and for every candidate that fails one
  of them its reactant, its mapped SMILES and its matrix.

The report gives the fate of the candidates on all steps and on the steps whose
reactant or product RDKit perceives as aromatic, the condition the local table
leaves to the read-back check.

The split is cut into :data:`SHARDS` interleaved shards, one GPU job each, and
decoded once by sampling and once by the deterministic beam search of width ten,
which reproduces a candidate exactly from one run to the next.

Run from the repository root::

    python -m scripts.experiment_audit                 # every missing shard, then the report
    python -m scripts.experiment_audit --run beam 0    # one shard of one decoder (inside a job)
    python -m scripts.experiment_audit --report-only   # the tables

Outputs in ``outputs/experiment_audit``: one pickle per shard and ``tables.md``.
"""
import os
import sys

import numpy as np
import torch
from rdkit import Chem

from chem import canonical_match_smiles
from data import read_steps
from models.recon import canonicalize
from scripts.experiment_dump import afm_candidates
from scripts.experiment_g8 import LONG_ANY
from scripts.utils import (
    ANALYSIS_MEM, BUDGET, DATA_ROOT, GPU, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, afm_trace, autocast, batches,
    candidate_flags, electrons, load_model, load_results, markdown, output_dir, pmap, save_markdown, save_results,
    queued, step_matrices, submit,
)

NAME = "experiment_audit"
SHARDS = 4
#: The decoders, each with its overrides.
DECODERS = {"sample": PAPER_PROTOCOL, "beam": ("model.decode=beam", "model.ranking=score")}


@torch.no_grad()
def audit(decoder: str, shard: int) -> dict:
    """Decode one shard of the test split and record the fate of every candidate."""
    network, collate, cfg = load_model("afm", overrides=DECODERS[decoder])
    steps = read_steps(os.path.join(DATA_ROOT, "test.txt"))[shard::SHARDS]
    traces, states, emitted = [None] * len(steps), [None] * len(steps), [None] * len(steps)
    with autocast():
        for group, batch in batches(steps, collate, cfg.model.eval_batch_size):
            found = afm_trace(network, batch, BUDGET)
            for i, hyps, candidates in zip(group, found, afm_candidates(batch, found)):
                traces[i] = [{"moves": len(h["moves"]), "stopped": h["stopped"], "fallback": h["fallback"]}
                             for h in hyps]
                states[i] = [h["state"] for h in hyps]
                emitted[i] = [m for m, _ in candidates]
            print(f"shard {shard}: {sum(t is not None for t in traces)}/{len(steps)}", flush=True)
    canonical = canonicalize(emitted)
    flags = pmap(candidate_flags, [(s[0], c) for s, c in zip(steps, canonical)], 16)
    reactants = pmap(canonical_match_smiles, [s[0] for s in steps], 256)
    failures = [{"reactant": steps[i][0], "mapped": emitted[i][k], "canonical": canonical[i][k], "flags": flags[i][k],
                 "state": states[i][k], "trace": traces[i][k]}
                for i in range(len(steps)) for k in range(len(flags[i])) if not all(flags[i][k])]
    return {"identity": [r == p for r, p, _ in steps], "traces": traces, "flags": flags,
            "is_reactant": [[c == r for c in group] for group, r in zip(canonical, reactants)], "failures": failures,
            "max_moves": network.max_moves}


def aromatic(step: tuple[str, str, str]) -> bool:
    """Whether RDKit perceives an aromatic atom in the reactant or the product of a step."""
    return any(atom.GetIsAromatic() for smiles in step[:2] for atom in Chem.MolFromSmiles(smiles).GetAtoms())


def report() -> None:
    """The fate of every candidate of each decoder, pooled over the shards on disk."""
    marked = np.array(pmap(aromatic, read_steps(os.path.join(DATA_ROOT, "test.txt")), 256))
    text = ""
    for decoder in DECODERS:
        shards = {s: load_results(NAME, f"{decoder}_{s}.pkl") for s in range(SHARDS)
                  if (output_dir(NAME) / f"{decoder}_{s}.pkl").exists()}
        text += section(decoder, shards, marked) if shards else ""
    save_markdown(NAME, "tables.md", text)
    print(text)


def fate(rows: list[tuple], steps: int, cap: int) -> str:
    """The table of the fates of some candidates, each row a trace, its flags, whether it is the reactant and
    whether its step is an identity step."""
    total = len(rows)
    capped = sum(not h["stopped"] for h, *_ in rows)
    replaced = sum(h["fallback"] for h, *_ in rows)
    reactant = [(h, ident) for h, _, r, ident in rows if r]
    count = lambda n: f"{n} ({n / total:.2e})"
    return markdown(["quantity", "candidates (share)"], [
        ["steps / candidates", f"{steps} / {total}"],
        [f"chain hit the budget of {cap} moves, emits its last stoppable state", count(capped)],
        ["read-back failed, emits the reactant", count(replaced)],
        ["validity before either replacement", f"{1 - (capped + replaced) / total:.7f}"],
        ["emitted candidate is the reactant", count(len(reactant))],
        ["... on a step that is not an identity step", count(sum(not i for _, i in reactant))],
        ["... of which by a replacement", count(sum((h["fallback"] or not h["stopped"]) and not i
                                                     for h, i in reactant))],
        ["moves per chain, mean", f"{np.mean([h['moves'] for h, *_ in rows]):.3f}"],
        ["network passes per chain, mean", f"{np.mean([h['moves'] + 1 if h['stopped'] else cap for h, *_ in rows]):.3f}"],
        ["valid / electron / heavy atom / proton",
         " / ".join(f"{np.mean([f[k] for _, f, *_ in rows]):.7f}" for k in range(4))],
    ])


def section(decoder: str, shards: dict[int, dict], marked: np.ndarray) -> str:
    """The tables of one decoder, on all steps and on the aromatic ones, and its failed checks."""
    steps = [(t, fl, rs, ident, m) for s, part in shards.items()
             for t, fl, rs, ident, m in zip(part["traces"], part["flags"], part["is_reactant"], part["identity"],
                                            marked[s::SHARDS])]
    cap = next(iter(shards.values()))["max_moves"]
    rows = lambda keep: [(h, f, r, ident) for t, fl, rs, ident, m in steps if keep(m) for h, f, r in zip(t, fl, rs)]
    failures = [f for part in shards.values() for f in part["failures"]]
    detail = markdown(["reactant", "emitted", "mapped", "valid, electron, heavy, proton", "electrons of matrix / reactant matrix", "trace"],
                      [[f["reactant"], f["canonical"], f["mapped"], ", ".join(map(str, f["flags"])),
                        f"{electrons(f['state'])} / {electrons(step_matrices(f['reactant'], f['reactant'])[1])}",
                        str(f["trace"])] for f in failures])
    return (f"### Candidates of Arrow Flow Matching (nano) on the test split, {decoder} decoding\n\n"
            f"{fate(rows(lambda m: True), len(steps), cap)}\n"
            f"### The same on the steps with an aromatic reactant or product, {decoder} decoding\n\n"
            f"{fate(rows(bool), sum(m for *_, m in steps), cap)}\n"
            f"### Failed checks, {decoder} decoding\n\n{detail}\n")


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        decoder, shard = sys.argv[2], int(sys.argv[3])
        save_results(NAME, audit(decoder, shard), f"{decoder}_{shard}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    waiting = queued()
    for decoder in DECODERS:
        for shard in range(SHARDS):
            if not (output_dir(NAME) / f"{decoder}_{shard}.pkl").exists() and f"{NAME}_{decoder}_{shard}" not in waiting:
                job = submit(f"{NAME}_{decoder}_{shard}", LONG_ANY, ANALYSIS_MEM,
                             f"python -m scripts.{NAME} {RUN_FLAG} {decoder} {shard}\n", gres=GPU)
                print(f"Submitted {decoder} shard {shard} as job {job}")


if __name__ == "__main__":
    main()
