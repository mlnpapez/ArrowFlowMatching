"""I2. Error taxonomy: what kind of mistake does each model make?

Every incorrect top-1 candidate of the analysis subset is sorted into one kind.
The *reaction centre* of a step is the set of atoms whose row of the
bond--electron matrix changes between reactant and product.  A candidate that
keeps the atom map has its own centre, and the kinds compare the two centres.

* another recorded product -- the split records the candidate for this reactant
  elsewhere, so the model answered a branch point with another of its branches;
* right centre, wrong pairing -- the same atoms change, but their bonds or lone
  pairs are redistributed differently;
* part of the centre -- the candidate changes a proper subset of the atoms, and
  the reactant returned unchanged is counted apart;
* centre plus more atoms, overlapping centre, wrong centre -- the candidate
  changes a superset, a partly shared set, or a disjoint set of atoms;
* change on an identity step -- the step is an identity step and the candidate
  is not;
* no valid candidate, and not assignable for the two models whose SMILES carry
  no atom map.

Outputs in ``outputs/experiment_i2``: ``error_taxonomy`` (stacked bars per model)
and ``error_table`` (the same shares as numbers).
"""
import numpy as np

from scripts.utils import (
    ANALYSIS_CPU, DISPLAY_NAMES, MAPPED_MODELS, ROOT, TABLE_MODELS, changed_atoms, colored, experiment,
    load_dump, load_truth, places, pmap, random_part, save_figure, step_matrices, top1_mapped,
)

NAME = "experiment_i2"
#: The kinds of error, their legend text and their colour.
KINDS = (
    ("branch", "another recorded product", "okc"),
    ("pairing", "right centre, wrong pairing", "elec"),
    ("partial", "part of the centre", "elec!45"),
    ("unchanged", "reactant returned", "muted!55"),
    ("extended", "centre plus more atoms", "eqc!80"),
    ("overlap", "overlapping centre", "eqc!40"),
    ("wrong", "wrong centre", "nogo"),
    ("spurious", "change on an identity step", "pairc!70"),
    ("invalid", "no valid candidate", "ink!85"),
    ("unmapped", "not assignable (no atom map)", "muted!25"),
)


def centres(task: tuple[str, str, str]) -> tuple[frozenset, frozenset] | None:
    """Reaction centres of the recorded product and of the candidate, or None if the atoms differ."""
    reactant, product, candidate = task
    _, rbe, pbe = step_matrices(reactant, product)
    predicted = step_matrices(reactant, candidate)
    return None if predicted is None else (changed_atoms(rbe, pbe), changed_atoms(rbe, predicted[2]))


def kind(centre: tuple[frozenset, frozenset] | None) -> str:
    """The kind of a mapped error whose candidate is not another recorded product."""
    if centre is None:
        return "wrong"
    true, pred = centre
    order = (
        (not true, "spurious"), (not pred, "unchanged"), (pred == true, "pairing"),
        (pred < true, "partial"), (pred > true, "extended"), (bool(pred & true), "overlap"),
    )
    return next((name for test, name in order if test), "wrong")


def compute() -> dict:
    """The kind of every top-1 error of every model."""
    truth = load_truth()
    out = {}
    for model in TABLE_MODELS:
        records = load_dump(model)
        kinds = ["correct"] * len(records)
        errors = [i for i, (r, gt, s) in enumerate(zip(records, truth["product"], truth["steps"]))
                  if random_part(s) and not (r["ranked"] and r["ranked"][0] == gt)]
        for i in errors:
            r = records[i]
            kinds[i] = ("invalid" if not r["ranked"] else "branch" if r["ranked"][0] in truth["branches"][i]
                        else "unmapped" if model not in MAPPED_MODELS else "")
        todo = [i for i in errors if not kinds[i]]
        steps = truth["steps"]
        for i, c in zip(todo, pmap(centres, [(steps[i][0], steps[i][1], top1_mapped(records[i])) for i in todo])):
            kinds[i] = kind(c)
        out[model] = [k for k, s in zip(kinds, truth["steps"]) if random_part(s)]
    return {"kinds": out, "n": sum(random_part(s) for s in truth["steps"])}


def report(results: dict) -> None:
    """Stacked bars of the error kinds per model, and the table of the same numbers."""
    shares = {m: {k: 100 * np.mean(np.array(v) == k) for k, _, _ in KINDS} for m, v in results["kinds"].items()}
    models = list(reversed(TABLE_MODELS))
    coords = ",".join(DISPLAY_NAMES[m] for m in models)
    bars = "".join(
        rf"\addplot[fill={c}, draw=ink!60, line width=0.2pt] coordinates {{"
        + " ".join(f"({shares[m][k]:.3f},{DISPLAY_NAMES[m]})" for m in models) + rf"}};\addlegendentry{{{text}}}"
        for k, text, c in KINDS
    )
    totals = "".join(
        rf"\node[anchor=west, font=\tiny] at (axis cs:{sum(shares[m].values()):.3f},{DISPLAY_NAMES[m]}) "
        rf"{{{sum(shares[m].values()):.1f}\%}};"
        for m in models
    )
    body = (
        r"\begin{tikzpicture}\begin{axis}[xbar stacked, bar width=9pt, width=13.5cm, height=9cm, "
        rf"xmin=0, xmax=45, symbolic y coords={{{coords}}}, ytick=data, "
        r"xlabel={share of all test steps whose top-1 candidate is wrong (\%)}, "
        r"xmajorgrids=true, grid style={dashed,opacity=0.3}, label style={font=\small}, "
        r"tick label style={font=\scriptsize}, legend style={font=\scriptsize, draw=none, fill=none, "
        r"at={(0.5,-0.14)}, anchor=north, cells={anchor=west}}, legend columns=3, "
        r"reverse legend=false, clip=false]"
        + bars + totals + r"\end{axis}\end{tikzpicture}"
    )
    caption = (
        rf"Every incorrect top-1 candidate on the {results['n']:,} steps of the random part of the analysis subset, sorted by "
        r"how its reaction centre, the set of atoms whose bonds or lone pairs change, relates to the "
        r"centre of the recorded product. The length of a bar is the top-1 error rate, printed at its "
        r"end. Green errors are no errors of chemistry: the candidate is another product the data "
        r"record for the same reactant. Grey: the model returns the reactant unchanged. Purple errors put the "
        r"change on the right atoms. Orange and "
        r"brown errors change atoms that do not react. Black candidates are not molecules. The two "
        r"string models emit SMILES without an atom map, so their other errors cannot be assigned."
    )
    save_figure(ROOT / "outputs" / NAME / "error_taxonomy", body, "I2. What kind of mistake does each model make?",
                caption, "15cm")
    header = " & ".join([r"\rotatebox{75}{" + text + "}" for _, text, _ in KINDS] + [r"\rotatebox{75}{all errors}"])
    totals = [sum(shares[m].values()) for m in TABLE_MODELS]
    rows = " ".join(
        f"{DISPLAY_NAMES[m]} & " + " & ".join(f"{shares[m][k]:.2f}" for k, _, _ in KINDS)
        + f" & {colored(f'{total:.2f}', place)} \\\\" + (r" \midrule" if m == "reactron" else "")
        for m, total, place in zip(TABLE_MODELS, totals, places(totals, higher=False, precision=2))
    )
    table = r"\begin{tabular}{@{}l" + "r" * (len(KINDS) + 1) + r"@{}}\toprule model & " + header + r" \\ \midrule " + rows + r"\bottomrule\end{tabular}"
    save_figure(ROOT / "outputs" / NAME / "error_table", table, "I2. Error kinds in numbers",
                r"The shares of the figure, in \% of all steps of the analysis subset. The three lowest error "
                r"totals are coloured as in the paper's table.", "16cm")


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
