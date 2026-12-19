"""Validity under a second checker, the fallbacks, and the composite score.

Paper outputs
-------------
* Table 27, validity under RDKit and under Open Babel with Lewis rules, from the *checker* stage.
* Table 28, every candidate of Arrow Flow Matching on the whole test split, from the *audit* stage.
* Table 29, the composite score of Table 2 under four other definitions, from the *composite* stage.

*Checker*.  Validity in the paper is decided by RDKit, the implementation the
table of local states is enumerated against.  Here every candidate of
``experiment_9`` on the random part of the analysis subset is read by Open Babel
instead, and checked against the Lewis rules computed from first principles.  For
an atom of a main group element with ``V`` valence electrons, formal charge ``q``
and ``b`` bonding pairs (hydrogens included), its non-bonding electrons are
``n = V - q - b``.  The atom is valid when ``n >= 0`` and, for hydrogen and the
second period, when its shell ``n + 2b`` holds at most two and eight electrons.
Atoms of the other elements are only asked ``n >= 0``, and atoms of the transition
metals are not checked.  The recorded products of the same steps calibrate the
checker.  ``afm_lewis`` is Arrow Flow Matching decoded with its table restricted
to the Lewis rules (:func:`scripts.utils.lewis_table`), which needs no
retraining, and both FlowER models are read as decoded and after the filter and
resampling of ``experiment_9``.

*Audit*.  Arrow Flow Matching (nano) decodes every test step under the paper's
protocol, ten sampled trajectories ranked by frequency, through the model's own
sampler with every trajectory recorded (:func:`scripts.utils.afm_trace`) and the
model's own read-back fallback (:func:`models.afm._emit`).  Per candidate the
audit keeps whether the chain stopped by itself or hit the move budget, in which
case it emits the last state at which it was allowed to stop; whether the
read-back failed, in which case the reactant is emitted; whether the emitted
candidate is the reactant, and whether the step itself is an identity step; and
the four checks of the paper's metrics, with the reactant, the mapped SMILES and
the matrix of every candidate that fails one of them.  The report gives the fate
of the candidates on all steps and on the steps whose reactant or product RDKit
perceives as aromatic, the condition the local table leaves to the read-back
check.  The split is cut into :data:`SHARDS` interleaved shards, one GPU job each,
and decoded once by sampling and once by the deterministic beam search of width
ten, which reproduces a candidate exactly from one run to the next.

*Composite*.  The composite score of the paper is the geometric mean of top-1 step
accuracy, top-1 pathway accuracy, validity and the mean of the three conservation
checks.  For a matrix model an invalid candidate fails every check, so validity
enters the score twice.  This stage reads the means of Table 2 from
``../paper/main.tex`` and recomputes the score under :data:`VARIANTS`, with the
rank of every model.

Run from the repository root::

    python -m scripts.experiment_15                       # every missing stage
    python -m scripts.experiment_15 --run checker         # one stage (inside a job)
    python -m scripts.experiment_15 --run audit_beam_0    # one shard of one decoder
    python -m scripts.experiment_15 --report-only         # the tables

Outputs in ``outputs/experiment_15``: ``checker.pkl``, ``composite.pkl``, one
pickle per audited shard and ``tables.md``.
"""
import os
import re
import sys

import numpy as np
import torch
from openbabel import openbabel as ob
from rdkit import Chem

from arrow_flow_matching.chem import canonical_match_smiles
from data import read_steps
from arrow_flow_matching.recon import canonicalize
from scripts.dump import afm_candidates
from scripts.experiment_5 import LONG_ANY
from scripts.experiment_9 import variants
from scripts.utils import (
    ANALYSIS_CPU, ANALYSIS_MEM, BUDGET, DATA_ROOT, GPU, PAPER_PROTOCOL, REPORT_ONLY_FLAG, ROOT, RUN_FLAG, SHELL,
    afm_trace, autocast, batches, candidate_flags, electrons, load_model, load_results, markdown, output_dir, pmap,
    queued, save_markdown, save_results, step_matrices, submit,
)

ob.obErrorLog.SetOutputLevel(0)

NAME = "experiment_15"
#: The stages, each the prefix of its stored results.
AUDIT, CHECKER, COMPOSITE = "audit", "checker", "composite"
#: Interleaved shards of the test split the audit runs in, one GPU job each.
SHARDS = 4
#: Cores of the checker's job, which reads every candidate with Open Babel.
CHECKER_CORES = 32


# ---------------------------------------------------------------------------
# The audit of every candidate on the test split
# ---------------------------------------------------------------------------

#: The decoders audited, each with its overrides.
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


def audit_tables() -> str:
    """The fate of every candidate of each decoder, pooled over the shards on disk."""
    marked = np.array(pmap(aromatic, read_steps(os.path.join(DATA_ROOT, "test.txt")), 256))
    text = ""
    for decoder in DECODERS:
        shards = {s: load_results(NAME, f"{AUDIT}_{decoder}_{s}.pkl") for s in range(SHARDS)
                  if (output_dir(NAME) / f"{AUDIT}_{decoder}_{s}.pkl").exists()}
        text += section(decoder, shards, marked) if shards else ""
    return text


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

# ---------------------------------------------------------------------------
# Validity under Open Babel and the Lewis rules
# ---------------------------------------------------------------------------

#: Valence electrons of the main-group elements of the data.
VALENCE = {"H": 1, "Li": 1, "Na": 1, "K": 1, "Cs": 1, "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Hg": 2,
           "B": 3, "Al": 3, "Ga": 3, "In": 3, "Tl": 3, "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "Pb": 4, "N": 5, "P": 5,
           "As": 5, "Sb": 5, "Bi": 5, "O": 6, "S": 6, "Se": 6, "Te": 6, "F": 7, "Cl": 7, "Br": 7, "I": 7}
#: The rows, each a job of ``experiment_9`` and the variant of its candidates.
ROWS = (("afm", "raw"), ("afm_lewis", "raw"), ("flower_discrete", "raw"), ("flower_discrete", "resampled"),
        ("flower", "raw"), ("flower", "resampled"))
LABELS = {"afm": "Arrow Flow Matching", "afm_lewis": "Arrow Flow Matching, table under the Lewis rules",
          "flower_discrete": "Discrete FlowER", "flower_discrete/resampled": "Discrete FlowER + filter + resample",
          "flower": "Continuous FlowER", "flower/resampled": "Continuous FlowER + filter + resample"}


def lewis(smiles: str) -> tuple[bool, bool]:
    """Whether Open Babel reads a SMILES, and whether every main-group atom obeys the Lewis rules."""
    conversion = ob.OBConversion()
    conversion.SetInFormat("smi")
    mol = ob.OBMol()
    read = bool(smiles) and conversion.ReadString(mol, smiles)
    table = ob.GetSymbol
    atoms = [(table(a.GetAtomicNum()), a.GetFormalCharge(), a.GetExplicitValence() + a.GetImplicitHCount())
             for a in ob.OBMolAtomIter(mol)] if read else []
    rules = all(VALENCE[s] - q - b >= 0 and VALENCE[s] - q - b + 2 * b <= SHELL.get(s, 99)
                for s, q, b in atoms if s in VALENCE)
    return read, read and rules


def row_key(model: str, variant: str) -> str:
    """The key of a row, its job alone for the candidates as decoded."""
    return model if variant == "raw" else f"{model}/{variant}"


def compute_checker() -> dict:
    """The Lewis reading of every candidate of the paper's protocol, and of the recorded products."""
    runs = {m: load_results("experiment_9", f"{m}.pkl") for m, _ in ROWS}
    out = {"recorded": pmap(lewis, runs["afm"]["product"], 256)}
    for model, variant in ROWS:
        run = runs[model]
        picked = variants(run, model)[variant]
        names = [run["canonical"][i][k] for i, r in enumerate(picked) for k in r["kept"]]
        rdkit = [run["flags"][i][k][0] for i, r in enumerate(picked) for k in r["kept"]]
        out[row_key(model, variant)] = {"lewis": pmap(lewis, names, 256), "rdkit": rdkit}
    return out


def checker_table(results: dict) -> str:
    """Agreement of the Lewis checker with RDKit on every model's candidates."""
    recorded = np.array(results["recorded"])
    rows = [["recorded products", str(len(recorded)), f"{recorded[:, 0].mean():.5f}", f"{recorded[:, 1].mean():.5f}",
             "--", "--", "--"]]
    for name in (row_key(m, v) for m, v in ROWS):
        lw, rd = np.array(results[name]["lewis"]), np.array(results[name]["rdkit"])
        rows.append([LABELS[name], str(len(rd)), f"{lw[:, 0].mean():.5f}", f"{lw[:, 1].mean():.5f}",
                     f"{rd.mean():.5f}", str(int((rd & ~lw[:, 1]).sum())), str(int((~rd & lw[:, 1]).sum()))])
    text = ("### Validity read by Open Babel and the Lewis rules, random test steps, ten candidates per step\n\n"
            + markdown(["candidates", "number", "Open Babel reads", "Lewis-valid", "RDKit-valid",
                        "RDKit-valid, Lewis-invalid", "RDKit-invalid, Lewis-valid"], rows))
    return text

# ---------------------------------------------------------------------------
# The composite score under other definitions
# ---------------------------------------------------------------------------

#: The columns of Table 2 this stage reads out of the paper.
COLUMNS = ("top1", "top3", "top5", "top10", "path1", "valid", "electron", "atom", "proton", "score")
#: Each variant names the pillars whose geometric mean it takes.
VARIANTS = {
    "paper": lambda m: (m["top1"], m["path1"], m["valid"], (m["electron"] + m["atom"] + m["proton"]) / 3),
    "electrons only": lambda m: (m["top1"], m["path1"], m["electron"]),
    "validity and electrons": lambda m: (m["top1"], m["path1"], m["valid"], m["electron"]),
    "accuracy only": lambda m: (m["top1"], m["path1"]),
    "top-10 and path@1, electrons": lambda m: (m["top10"], m["path1"], m["electron"]),
}


def compute_composite() -> dict:
    """The rows of Table 2, each model's ten numbers."""
    text = (ROOT.parent / "paper" / "main.tex").read_text()
    body = text[text.index(r"\label{tab:nano}"):]
    body = body[body.index(r"\midrule"):body.index(r"\bottomrule")]
    rows = {}
    for line in body.split(r"\\"):
        cells = line.replace(r"\midrule", "").split("&")
        if len(cells) == 12:
            name = re.sub(r"\\textbf\{([^}]*)\}|\(\\xref.*", r"\1", cells[0]).strip()
            rows[name] = dict(zip(COLUMNS, [float(re.findall(r"\d\.\d+", c)[0]) for c in cells[2:]]))
    return rows


def composite_table(rows: dict) -> str:
    """Score and rank of every model under every variant."""
    scores = {v: {m: float(np.prod(f(r)) ** (1 / len(f(r)))) for m, r in rows.items()} for v, f in VARIANTS.items()}
    ranks = {v: {m: 1 + sum(o > s[m] for o in s.values()) for m in s} for v, s in scores.items()}
    table = [[m] + [f"{scores[v][m]:.4f} ({ranks[v][m]})" for v in VARIANTS] for m in rows]
    text = ("### Composite score of Table 2 under other definitions, rank in brackets\n\n"
            + markdown(["model", *VARIANTS], table))
    return text

# ---------------------------------------------------------------------------
# The three stages under one command line
# ---------------------------------------------------------------------------

#: The jobs: every shard of the audit, the checker and the composite score.
JOBS = ([f"{AUDIT}_{d}_{s}" for d in DECODERS for s in range(SHARDS)] + [CHECKER, COMPOSITE])
#: Per job prefix, the queue, the cores and the GPU reservation of its job.
QUEUES = {AUDIT: (LONG_ANY, CHECKER_CORES, GPU), CHECKER: (ANALYSIS_CPU, CHECKER_CORES, ""),
          COMPOSITE: (ANALYSIS_CPU, CHECKER_CORES, "")}


def run(key: str) -> None:
    """Compute one stage and store it."""
    if key.startswith(AUDIT):
        _, decoder, shard = key.split("_")
        save_results(NAME, audit(decoder, int(shard)), f"{key}.pkl")
        return
    compute = {CHECKER: compute_checker, COMPOSITE: compute_composite}[key]
    save_results(NAME, compute(), f"{key}.pkl")


def report() -> None:
    """The three tables, from whichever stages are on disk."""
    text = audit_tables()
    for key, draw in ((CHECKER, checker_table), (COMPOSITE, composite_table)):
        if (output_dir(NAME) / f"{key}.pkl").exists():
            text += draw(load_results(NAME, f"{key}.pkl"))
    save_markdown(NAME, "tables.md", text)
    print(text)


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        run(sys.argv[2])
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    waiting = queued()
    for key in JOBS:
        if (output_dir(NAME) / f"{key}.pkl").exists() or f"{NAME}_{key}" in waiting:
            continue
        queue, cores, gres = QUEUES[key.split("_")[0]]
        job = submit(f"{NAME}_{key}", queue, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {key}\n",
                     gres=gres, cpus=cores)
        print(f"Submitted {key} as job {job}")


if __name__ == "__main__":
    main()
