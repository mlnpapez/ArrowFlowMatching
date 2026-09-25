"""I4. Do the models' own arrows start at electron donors and end at acceptors?

A chemist's arrow leaves an electron donor and reaches an electron acceptor.  On
the random part of the analysis subset the atoms of each model's own arrows for
its top-1 candidate (:func:`scripts.utils.native_arrows`) are checked against
three substructure rules: the atom giving a lone pair is a heteroatom or an
anion, the atom a new bond reaches is an electrophile, and the atom receiving
the pair of a broken bond is electronegative.  Only models whose process gives
pair arrows take part, Arrow Flow Matching and ELECTRO, split into correct and
incorrect top-1 candidates; the FlowER chains give arrows too rarely to count.
The curators' arrows on the chemist-arrow test set are the reference.  The rate
at which a heavy atom of the reactant satisfies a rule is the floor, and the rate
over every atom, hydrogens included, is shown beside it.

Outputs in ``outputs/experiment_i4``: ``donor_acceptor_rules``.
"""
import numpy as np
from rdkit import Chem

from scripts.utils import (
    ANALYSIS_CPU, BA, LB, ROOT, color, experiment, load_dump, load_results, load_truth, native_arrows, pmap,
    random_part, save_figure,
)

NAME = "experiment_i4"
#: Substructure rules, as ``(name, arrow part, SMARTS)``.  The part says which
#: atoms of which arrows the rule is checked on.
RULES = (
    ("lone pair on a heteroatom or anion", "lb_tail",
     "[N,O,S,P,F,Cl,Br,I,$([#6-]),$([#1-]),$([#6]-[Li,Na,K,Mg,Zn,Cu,Al,B-])]"),
    ("new bond reaches an electrophile", "lb_head",
     "[$([#6]=,#[#8,#7,#16]),$([#6X4]-[Cl,Br,I,$([#8]S(=O)=O),$([#8+]),$([#7+])]),"
     "$([#1]-[#7,#8,#16,Cl,Br,I]),$([*+]),$([B,Al;X3]),$([#6]=[#6]-,:[#6,#7,#16]=[#8]),"
     "$([Li,Na,K,Mg,Zn,Cu,Pd,Ti,Sn,Si])]"),
    ("broken bond leaves its pair on an electronegative atom", "ba_head", "[N,O,S,F,Cl,Br,I]"),
)
#: The models whose own arrows are checked.
MODELS = ("afm", "electro")
_PARSER = Chem.SmilesParserParams()
_PARSER.removeHs = False
_PATTERNS = [Chem.MolFromSmarts(smarts) for _, _, smarts in RULES]


def rule_atoms(reactant: str) -> tuple[list[frozenset], int, list[int], int]:
    """Per rule, the reactant atoms satisfying it, with the atom counts the floors need.

    Returns
    -------
    tuple
        ``(hits, atoms, heavy_hits, heavy)``: per rule the matrix indices of the
        atoms satisfying it, the number of atoms, per rule the number of heavy
        atoms satisfying it, and the number of heavy atoms.
    """
    mol = Chem.MolFromSmiles(reactant, _PARSER)
    hits = [frozenset(mol.GetAtomWithIdx(m[0]).GetAtomMapNum() - 1 for m in mol.GetSubstructMatches(p))
            for p in _PATTERNS]
    heavy = {a.GetAtomMapNum() - 1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    return hits, mol.GetNumAtoms(), [len(h & heavy) for h in hits], len(heavy)


def parts(arrows) -> dict[str, set]:
    """The atoms each rule is checked on."""
    return {
        "lb_tail": {a[1] for a in arrows if a[0] == LB},
        "lb_head": {a[2] for a in arrows if a[0] == LB},
        "ba_head": {a[2] for a in arrows if a[0] == BA},
    }


def compute() -> dict:
    """The rule atoms of every random-part reactant and every model's own arrows on them."""
    truth = load_truth()
    steps = truth["steps"]
    chemist = load_results("experiment_chemist_arrows")["arrows"]
    population = [i for i, s in enumerate(steps) if random_part(s)]
    index = [i for i, (r, p, _) in enumerate(steps) if (r, p) in chemist]
    own, correct = {}, {}
    for model in MODELS:
        records = load_dump(model)
        own[model] = native_arrows(model, records, steps, population)
        correct[model] = [bool(records[i]["ranked"]) and records[i]["ranked"][0] == truth["product"][i]
                          for i in population]
    return {
        "rules": pmap(rule_atoms, [steps[i][0] for i in population]), "own": own, "correct": correct,
        "drawn": [chemist[steps[i][:2]] for i in index], "curator_rules": pmap(rule_atoms, [steps[i][0] for i in index]),
    }


def report(results: dict) -> None:
    """Grouped bars of the rule checks with both floors."""
    rules = results["rules"]
    hits = [r[0] for r in rules]
    floor_all = [np.mean([len(r[0][k]) / r[1] for r in rules]) for k in range(len(RULES))]
    floor_heavy = [np.mean([r[2][k] / r[3] for r in rules]) for k in range(len(RULES))]
    own, correct = results["own"], results["correct"]
    curator_hits = [r[0] for r in results["curator_rules"]]
    names = {"afm": "Arrow Flow Matching", "electro": "ELECTRO"}
    series = [(f"{names[m]}, {verdict}", color(m) + shade, own[m], hits, [c == want for c in correct[m]])
              for m in MODELS for verdict, shade, want in (("correct", "", True), ("incorrect", "!45", False))]
    series += [("database curator", "okc", results["drawn"], curator_hits, [True] * len(curator_hits))]
    bars, legend = [], []
    for label, fill, pool, atom_rules, chosen in series:
        values = [100 * np.mean([atom in atom_rules[i][k] for i, a in enumerate(pool) if a is not None and chosen[i]
                                 for atom in parts(a)[part]]) for k, (_, part, _) in enumerate(RULES)]
        bars.append(rf"\addplot[fill={fill}, draw=ink!50] coordinates {{"
                    + " ".join(f"({k},{v:.2f})" for k, v in enumerate(values)) + "};")
        legend.append(rf"\addlegendentry{{{label}}}")
    for label, floor, texture in (("heavy atom of the reactant (floor)", floor_heavy, "north east lines"),
                                  ("any atom of the reactant", floor_all, "dots")):
        bars.append(rf"\addplot[fill=white, draw=ink!60, postaction={{pattern={texture}, pattern color=ink!40}}] coordinates {{"
                    + " ".join(f"({k},{100 * v:.2f})" for k, v in enumerate(floor)) + "};")
        legend.append(rf"\addlegendentry{{{label}}}")
    ticks = ",".join(f"{{{n}}}" for n, _, _ in RULES)
    body = (
        r"\begin{tikzpicture}\begin{axis}[ybar, bar width=6pt, width=16cm, height=6.5cm, ymin=0, ymax=105, "
        rf"xtick={{0,1,2}}, xticklabels={{{ticks}}}, xticklabel style={{text width=4.2cm, align=center, font=\scriptsize}}, "
        r"enlarge x limits=0.2, ylabel={atoms satisfying the rule (\%)}, ymajorgrids=true, grid style={dashed,opacity=0.3}, "
        r"label style={font=\small}, tick label style={font=\scriptsize}, legend style={font=\scriptsize, draw=none, "
        r"fill=none, at={(0.5,-0.3)}, anchor=north}, legend columns=3]"
        + "".join(b + lg for b, lg in zip(bars, legend)) + r"\end{axis}\end{tikzpicture}"
    )
    caption = (
        rf"Substructure rules for electron donors and acceptors, checked on the atoms of each model's own arrows "
        rf"for its top-1 candidate on {len(rules):,} random test steps, and on the chemists' arrows of the "
        r"chemist-arrow test set. Left: atoms giving a lone pair to a new bond. Middle: atoms that new bond "
        r"reaches. Right: atoms receiving the pair of a broken bond. The hatched bar is the rate at which a heavy "
        r"atom of the reactant satisfies the rule, the value an arrow placed on a random heavy atom would reach; "
        r"the dotted bar counts hydrogens too. Arrows that follow a chemist's intuition sit far above both, on "
        r"correct and on incorrect predictions alike."
    )
    save_figure(ROOT / "outputs" / NAME / "donor_acceptor_rules", body,
                caption)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
