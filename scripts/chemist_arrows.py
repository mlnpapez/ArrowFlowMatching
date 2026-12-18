"""Shared input: the chemist-arrow set, FlowER steps paired with the arrows a curator drew.

It writes no figure or table of the paper.  The kept steps are the test set of Tables 3 and 17 and of
Figure 17, all of which ``experiment_3`` writes, and the curated columns of Table 18.

FlowER stores every step as a reactant and a product only.  The steps it took
from PMechDB (tag ``PM``) and RMechDB (tags ``RS`` and ``RC``) were drawn with
curly arrows by the curators of those databases, and their manually curated
steps are available with the arrow codes: PMechDB in ``data/pmechdb_elem`` (the
HuggingFace copy ``SchwallerGroup/pmechdb_elem``), RMechDB in
``data/rmechdb_data``.  This experiment joins them.

1. Every tagged FlowER step and every database step is keyed by its canonical
   reaction SMILES without atom maps and without unchanged molecules
   (:func:`scripts.utils.reaction_key`).  The fraction of each FlowER tag that
   finds a database step confirms which source the tag stands for.
2. For every matched step the arrow code is carried onto the FlowER atom indices
   through a substructure match (:func:`scripts.utils.curated_arrows`).  PMechDB
   codes are arrows of electron pairs, RMechDB codes half-arrows of single
   electrons, read as homolyses and colligations.  A step is kept only when its
   arrows, applied to the FlowER reactant, give the FlowER product exactly.

The kept steps are the chemist-arrow set that I1 and I4 read.

Run from the repository root::

    python -m scripts.chemist_arrows                # submit
    python -m scripts.chemist_arrows --report-only  # redraw the table
"""
import os
from collections import Counter, defaultdict

import pandas as pd

from data import read_steps
from scripts.utils import (
    ANALYSIS_CPU, DATA_ROOT, ROOT, SOURCE_TAGS, curated_arrows, experiment, pmap, reaction_key,
    save_figure, step_matrices,
)

NAME = "chemist_arrows"
PMECHDB = ROOT / "data" / "pmechdb_elem"
RMECHDB = ROOT / "data" / "rmechdb_data" / "all.csv"
#: The database each FlowER tag is matched against.
DATABASES = {"PM": "PMechDB", "PC": "PMechDB", "RS": "RMechDB", "RC": "RMechDB"}
#: FlowER splits that carry tagged steps (the validation split has none).
SPLITS = ("train", "test")


def keyed(pair: tuple[str, str]) -> str:
    """:func:`scripts.utils.reaction_key` of a ``(reactants, products)`` pair, for the pool."""
    return reaction_key(*pair)


def transfer(task: tuple[str, str, list[tuple[str, str, str]]]) -> tuple[Counter | None, str]:
    """The arrows of the first database entry that reproduces the FlowER step, or why none does.

    A step can match several entries (the same reaction curated twice).  When none
    reproduces it, the reason of the last entry tried is reported.
    """
    reactant, product, entries = task
    _, rbe, pbe = step_matrices(reactant, product)
    results = [curated_arrows(e, reactant, rbe, pbe) for e in entries]
    return next((r for r in results if r[0] is not None), results[-1])


def database_entries() -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Every curated step of both databases, as its two sides and its ``(database, reactants, code)``."""
    pmechdb = pd.concat([pd.read_parquet(PMECHDB / f"{s}.parquet") for s in ("train", "val", "test")])
    rmechdb = pd.read_csv(RMECHDB, header=None)[0].str.split(" ", n=1)
    sides = list(zip(pmechdb.elem_reac_equ, pmechdb.elem_prod_equ))
    sides += [tuple(smirks.split(">>")) for smirks, _ in rmechdb]
    entries = [("pmechdb", *code.split("|")) for code in pmechdb.mech_smi_ori]
    entries += [("rmechdb", smirks.split(">>")[0], code) for smirks, code in rmechdb]
    return sides, entries


def compute() -> dict:
    """Match the tagged FlowER steps to both databases and transfer the curators' arrows."""
    sides, entries = database_entries()
    codes = defaultdict(list)
    for key, entry in zip(pmap(keyed, sides), entries):
        codes[key].append(entry)
    steps = [(split, *s) for split in SPLITS for s in read_steps(os.path.join(DATA_ROOT, f"{split}.txt"))
             if s[2] in SOURCE_TAGS]
    flower_keys = pmap(keyed, [(r, p) for _, r, p, _ in steps])
    matched = [i for i, k in enumerate(flower_keys) if k in codes]
    transferred = pmap(transfer, [(steps[i][1], steps[i][2], codes[flower_keys[i]]) for i in matched], chunksize=8)
    kept = {(steps[i][1], steps[i][2]): a for i, (a, _) in zip(matched, transferred) if a is not None}
    dropped = Counter((steps[i][3], steps[i][0], reason) for i, (a, reason) in zip(matched, transferred) if a is None)
    counts = Counter()
    for i, (split, r, p, tag) in enumerate(steps):
        counts[(tag, split, "steps")] += 1
        counts[(tag, split, "matched")] += flower_keys[i] in codes
        counts[(tag, split, "kept")] += (r, p) in kept
    kinds = Counter(arrow[0] for a in kept.values() for arrow in a.elements())
    database = Counter(e[0] for e in entries)
    return {"arrows": kept, "counts": counts, "database": database, "kinds": kinds, "dropped": dropped,
            "test": {(r, p) for split, r, p, _ in steps if split == "test" and (r, p) in kept}}


def report(results: dict) -> None:
    """Table of the match and the transfer, per FlowER tag and split."""
    counts = results["counts"]
    rows = []
    for tag in SOURCE_TAGS:
        cells = []
        for split in SPLITS:
            n, m, k = (counts[(tag, split, c)] for c in ("steps", "matched", "kept"))
            cells.append(f"{n:,} & {m:,} & {100 * m / n:.1f}\\% & {k:,} & {100 * k / max(m, 1):.1f}\\%")
        rows.append(rf"\texttt{{{tag}}} & {DATABASES[tag]} & " + " & ".join(cells) + r" \\")
    kinds = results["kinds"]
    total = sum(kinds.values())
    kept_test = sum(counts[(tag, "test", "kept")] for tag in SOURCE_TAGS)
    body = (
        r"\begin{tabular}{@{}ll" + "rrrrr" * len(SPLITS) + r"@{}}\toprule "
        r"& & \multicolumn{5}{c}{FlowER train} & \multicolumn{5}{c}{FlowER test} \\"
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}"
        r"tag & matched against & steps & matched & rate & kept & rate & steps & matched & rate & kept & rate \\ \midrule "
        + " ".join(rows) + r"\bottomrule\end{tabular}"
    )
    caption = (
        rf"Each tagged FlowER step is looked up among the {results['database']['pmechdb']:,} manually curated "
        rf"PMechDB steps and the {results['database']['rmechdb']:,} RMechDB steps by its canonical reaction "
        r"SMILES without atom maps and without unchanged molecules (\emph{matched}). The curator's arrow code "
        r"of a matched step is then carried onto the FlowER atoms and the step is \emph{kept} when these "
        r"arrows turn the FlowER reactant into the FlowER product exactly. RMechDB draws half-arrows of single "
        r"electrons; two leaving one bond are a homolysis and two reaching one bond a colligation. The "
        r"\texttt{PM} steps match PMechDB almost completely, so \texttt{PM} is its curated part; \texttt{PC} "
        r"matches almost none of it, which is consistent with the combinatorial part of PMechDB. The "
        r"\texttt{RS} and \texttt{RC} steps all match RMechDB, so both tags are RMechDB. Of the kept arrows, "
        rf"{100 * kinds['lb'] / total:.0f}\% are lone pair to bond, {100 * kinds['ba'] / total:.0f}\% bond to "
        rf"lone pair, {100 * kinds['bb'] / total:.0f}\% bond migrations, {100 * kinds['ho'] / total:.0f}\% "
        rf"homolyses and {100 * kinds['co'] / total:.0f}\% colligations. The {kept_test:,} kept test steps, "
        rf"{len(results['test']):,} of them distinct (a step can recur in the test split), are the "
        r"chemist-arrow test set."
    )
    save_figure(ROOT / "outputs" / NAME / "chemist_arrow_set", body,
                caption, "20cm")
    dropped = results["dropped"]
    reasons = sorted({reason for _, _, reason in dropped})
    columns = [(tag, split) for tag in ("PM", "RS", "RC") for split in SPLITS]
    table = (
        r"\begin{tabular}{@{}l" + "r" * len(columns) + r"@{}}\toprule reason & "
        + " & ".join(rf"\texttt{{{tag}}} {split}" for tag, split in columns) + r" \\ \midrule "
        + " ".join(reason + " & " + " & ".join(str(dropped[(tag, split, reason)]) for tag, split in columns) + r" \\"
                   for reason in reasons)
        + r"\bottomrule\end{tabular}"
    )
    caption = (
        r"Why a matched step was not kept. A few codes name an atom their SMILES does not map; for a few steps "
        r"the database molecules do not occur in the FlowER reactant; and for the rest no substructure match and "
        r"no reading of an ambiguous arrow gives the FlowER product's net change, even after every atom is "
        r"replaced by its symmetry class in the reactant. On 45 of the 47 test steps of this kind the curator's "
        r"arrows, carried onto the FlowER reactant, give the FlowER product molecule (the same canonical SMILES), "
        r"but FlowER's atom map records a larger net change than the arrows make. There the two atom maps disagree "
        r"on which atoms react, and no arrow set can be both the curator's and a correct target under FlowER's "
        r"map. Dropped steps are left out of every experiment that "
        r"reads the curators' arrows."
    )
    save_figure(ROOT / "outputs" / NAME / "dropped_steps", table, caption, "16cm")


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
