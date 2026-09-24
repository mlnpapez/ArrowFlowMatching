"""I4. Source and sink atoms: do the arrows start and end where a chemist's do?

Every arrow has a *tail*, where the electrons come from (the atom of a lone pair,
or the two atoms of a bond), and a *head*, the atom the electrons newly reach.
Two comparisons are made.

1. On the chemist-arrow test set, the tails and heads of every source of arrows
   (:func:`scripts.utils.chemist_sources`) are compared with those of the arrows
   the PMechDB or RMechDB curator drew, by the Jaccard index of the atom sets,
   after mapping every atom to its symmetry class.  The sources are the recovery
   of the recorded product (the ceiling), every atom-mapped model recovered from
   its top-1 product, and the mechanisms four models compute themselves.  Rows are
   split into correct and incorrect top-1 candidates, and a paired table compares
   every source with Arrow Flow Matching recovered from its product on the same
   steps.
2. On the random part of the analysis subset, the atoms of Arrow Flow Matching's
   own arrows are checked against simple substructure rules for electron donors
   and acceptors.  The rate at which a heavy atom of the reactant satisfies a
   rule is the floor, and the rate over every atom, hydrogens included, is shown
   beside it.

Outputs in ``outputs/experiment_i4``: ``source_sink_agreement``,
``source_sink_paired`` and ``source_sink_rules``.
"""
import numpy as np
from rdkit import Chem

from scripts.utils import (
    ANALYSIS_CPU, BA, CHEMIST_GROUPS, LB, PLACES_NOTE, ROOT, chemist_form, chemist_sources, color, experiment, heads,
    jaccard, load_dump, load_results, load_truth, paired_rows, pmap, random_part, recovered_arrows,
    save_figure, split_rows, symmetry_classes, tails, up_to_symmetry,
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


def tails_heads(predicted, drawn, classes) -> tuple[float, float]:
    """Jaccard index of tails and of heads up to symmetry; zero for a missing arrow set."""
    if predicted is None:
        return 0.0, 0.0
    ours, theirs = up_to_symmetry(predicted, classes), up_to_symmetry(drawn, classes)
    return jaccard(tails(ours), tails(theirs)), jaccard(heads(ours), heads(theirs))


def compute() -> dict:
    """Arrows of every source on the chemist-arrow steps, and the rule checks on the random part."""
    truth = load_truth()
    steps = truth["steps"]
    chemist = load_results("experiment_chemist_arrows")["arrows"]
    index = [i for i, (r, p, _) in enumerate(steps) if (r, p) in chemist]
    arrows, correct = chemist_sources(truth, index)
    afm = load_dump("afm")
    population = [i for i, s in enumerate(steps) if random_part(s)]
    drawn = [chemist[steps[i][:2]] for i in index]
    return {
        "index": index, "tags": [steps[i][2] for i in index], "drawn": drawn,
        "classes": [symmetry_classes(steps[i][0]) for i in index], "arrows": arrows, "correct": correct,
        "rules": pmap(rule_atoms, [steps[i][0] for i in population]),
        "own": [chemist_form(afm[i]["trace"][0]["moves"]) if afm[i]["ranked"] and not afm[i]["trace"][0]["fallback"]
                else None for i in population],
        "own_correct": [bool(afm[i]["ranked"]) and afm[i]["ranked"][0] == truth["product"][i] for i in population],
        "reference": pmap(recovered_arrows, [steps[i][:2] for i in population]),
        "curator_rules": pmap(rule_atoms, [steps[i][0] for i in index]),
    }


def report(results: dict) -> None:
    """The agreement tables and the rule figure."""
    arrows, correct, drawn, classes = results["arrows"], results["correct"], results["drawn"], results["classes"]
    split, paired = [], []
    for group, tags in CHEMIST_GROUPS:
        members = [k for k, t in enumerate(results["tags"]) if t in tags]
        split.append(rf"\midrule\multicolumn{{7}}{{@{{}}l}}{{\emph{{{group}}} ({len(members)} steps)}} \\ \midrule "
                     + " ".join(split_rows(tails_heads, arrows, correct, drawn, classes, members)))
        paired.append(rf"\midrule\multicolumn{{5}}{{@{{}}l}}{{\emph{{{group}}} ({len(members)} steps)}} \\ \midrule "
                      + " ".join(paired_rows(tails_heads, arrows, correct, drawn, classes, members)))
    table = (
        r"\begin{tabular}{@{}lrrrrrr@{}}\toprule & \multicolumn{3}{c}{correct top-1} & \multicolumn{3}{c}{incorrect top-1} \\"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7} source of the arrows & steps & tails & heads & steps & tails & heads \\ "
        + " ".join(split) + r"\bottomrule\end{tabular}"
    )
    caption = (
        rf"Agreement of the atoms where the arrows start (tails) and end (heads) with the arrows the PMechDB or "
        rf"RMechDB curator drew, on the {len(drawn)} steps of the chemist-arrow test set. Each entry is the mean "
        r"Jaccard index of the two atom sets with its 95\% bootstrap interval; atoms a symmetry of the reactant "
        r"exchanges count as one, and a source without arrows scores zero. The first row recovers the recorded "
        r"product, the ceiling of every recovered row. \emph{Recovered} rows read a model's top-1 product; "
        r"\emph{own} rows read the mechanism the model computed: Arrow Flow Matching's trajectory, ELECTRO's "
        r"electron path, and the chains of the two FlowER models. On a correct candidate a recovered row equals "
        r"the ceiling by construction, so the incorrect candidates carry the information, but each row is "
        r"averaged over its own model's errors; the paired table compares models on the same steps." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / NAME / "source_sink_agreement", table,
                "I4. Do the arrows start and end on the chemist's atoms?", caption, "19cm")
    table = (
        r"\begin{tabular}{@{}lrrrr@{}}\toprule & \multicolumn{2}{c}{all steps} & \multicolumn{2}{c}{both wrong} \\"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5} source of the arrows & tails & difference & steps & difference \\ "
        + " ".join(paired) + r"\bottomrule\end{tabular}"
    )
    caption = (
        r"The tail agreement of the previous table compared on the same steps. \emph{All steps}: the mean over "
        r"every step of the group, a correct candidate scoring what its arrows score and a missing arrow set "
        r"zero, and its difference from Arrow Flow Matching recovered from its product. \emph{Both wrong}: the "
        r"difference on the steps where both models' top-1 candidates are wrong, so that errors are compared on "
        r"the same steps. Differences carry 95\% paired-bootstrap intervals; an interval that excludes zero is a "
        r"difference the steps support." + PLACES_NOTE
    )
    save_figure(ROOT / "outputs" / NAME / "source_sink_paired", table, "I4. Tails compared on the same steps",
                caption, "17cm")
    draw_rules(results)


def draw_rules(results: dict) -> None:
    """Grouped bars of the rule checks with both floors."""
    rules = results["rules"]
    hits = [r[0] for r in rules]
    floor_all = [np.mean([len(r[0][k]) / r[1] for r in rules]) for k in range(len(RULES))]
    floor_heavy = [np.mean([r[2][k] / r[3] for r in rules]) for k in range(len(RULES))]
    own, own_correct = results["own"], results["own_correct"]
    curator_hits = [r[0] for r in results["curator_rules"]]
    series = [
        ("recovered from the recorded product", "ink!55", results["reference"], hits, [True] * len(hits)),
        ("Arrow Flow Matching, correct", color("afm"), own, hits, own_correct),
        ("Arrow Flow Matching, incorrect", color("afm") + "!45", own, hits, [not c for c in own_correct]),
        ("database curator", "okc", results["drawn"], curator_hits, [True] * len(curator_hits)),
    ]
    bars, legend = [], []
    for label, fill, pool, atom_rules, chosen in series:
        values = [100 * np.mean([atom in atom_rules[i][k] for i, a in enumerate(pool) if a is not None and chosen[i]
                                 for atom in parts(a)[part]]) for k, (_, part, _) in enumerate(RULES)]
        bars.append(rf"\addplot[fill={fill}, draw=ink!50] coordinates {{" + " ".join(f"({k},{v:.2f})" for k, v in enumerate(values)) + "};")
        legend.append(rf"\addlegendentry{{{label}}}")
    for label, floor, texture in (("heavy atom of the reactant (floor)", floor_heavy, "north east lines"),
                                  ("any atom of the reactant", floor_all, "dots")):
        bars.append(rf"\addplot[fill=white, draw=ink!60, postaction={{pattern={texture}, pattern color=ink!40}}] coordinates {{"
                    + " ".join(f"({k},{100 * v:.2f})" for k, v in enumerate(floor)) + "};")
        legend.append(rf"\addlegendentry{{{label}}}")
    names = ",".join(f"{{{n}}}" for n, _, _ in RULES)
    body = (
        r"\begin{tikzpicture}\begin{axis}[ybar, bar width=9pt, width=15.5cm, height=6.5cm, ymin=0, ymax=105, "
        rf"xtick={{0,1,2}}, xticklabels={{{names}}}, xticklabel style={{text width=4.2cm, align=center, font=\scriptsize}}, "
        r"enlarge x limits=0.2, ylabel={atoms satisfying the rule (\%)}, ymajorgrids=true, grid style={dashed,opacity=0.3}, "
        r"label style={font=\small}, tick label style={font=\scriptsize}, legend style={font=\scriptsize, draw=none, "
        r"fill=none, at={(0.5,-0.3)}, anchor=north}, legend columns=3]"
        + "".join(b + lg for b, lg in zip(bars, legend)) + r"\end{axis}\end{tikzpicture}"
    )
    caption = (
        rf"Substructure rules for electron donors and acceptors, checked on the {len(rules):,} steps of the random "
        r"part of the analysis subset (the curator's arrows on the chemist-arrow test set). Left: atoms giving a "
        r"lone pair to a new bond. Middle: atoms that new bond reaches. Right: atoms receiving the pair of a "
        r"broken bond. The hatched bar is the rate at which a heavy atom of the reactant satisfies the rule, the "
        r"value an arrow placed on a random heavy atom would reach; the dotted bar counts hydrogens too. Arrows "
        r"that follow a chemist's intuition sit far above both, on correct and on incorrect candidates alike."
    )
    save_figure(ROOT / "outputs" / NAME / "source_sink_rules", body,
                "I4. Do the arrows start at donors and end at acceptors?", caption, "17cm")


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
