"""I7. Reading study with chemists: the material, ready to be rated.

The direct test of interpretability is to ask chemists.  Steps of the
chemist-arrow test set are drawn once for every source of arrows that gives
arrows on the step, each time in the same chemist arrow form and the same style:

* the arrows of the top-1 trajectory of Arrow Flow Matching;
* the arrows of the top-1 trajectory of Arrow Flow Matching fine-tuned on the
  curated PMechDB and RMechDB training steps (``experiment_finetune``);
* the arrows of ELECTRO's own electron path for its top-1 candidate, where the
  path gives arrows (ELECTRO has no single-electron moves);
* the arrows the PMechDB or RMechDB curator drew.

A study rates the source only where the sources differ, so the steps are drawn
among those on which at least two arrow sets differ up to symmetry.  A model's
arrows differ from the curator's almost only where its product is wrong, so
every panel shows the product its own arrows give beside the reactant.  The
rater then judges whether the drawn step is a plausible elementary step, not
whether a set of arrows fits a product it does not give.  All panels share one
drawing scale, and the panels of a step show the same atoms.  Each rater
receives a booklet with the panels in an order of its own, numbered, so that a
rater does not know the source of a panel and the order cannot bias the ratings.
Each rater marks every panel on a five-point scale (1: implausible, 5: what I
would draw).  The rating itself needs three to five chemists and cannot be run
here; once the sheets come back, the mean rating per source with a 95% interval
and the agreement between raters are the result.

Outputs in ``outputs/experiment_i7``: ``reading_study_booklet_rater<r>.pdf``,
``rating_key.json``, ``rating_sheet.csv`` and ``reading_study_design``.
"""
import csv
import json
import random

from pylatex import Document, NoEscape

from scripts.utils import (
    ANALYSIS_CPU, PAPER_COLORS, PAPER_TIKZ, Scene, apply_arrows, compile_pdf, experiment, finetuned,
    load_results, output_dir, save_figure, step_matrices, symmetry_classes, up_to_symmetry,
)

NAME = "experiment_i7"
#: Steps in the study, if that many steps have disagreeing arrow sets.
STEPS = 50
#: Booklets, one per rater, each with its own order of the panels.
RATERS = 5
#: The sources of arrows, as ``(key of experiment_i1's arrows or "curator", name)``.
SOURCES = (("afm", "Arrow Flow Matching"), (finetuned("afm", "curated"), "Arrow Flow Matching fine-tuned"),
           ("electro", "ELECTRO"), ("curator", "database curator"))
#: The sources that are models, whose correctness the design table counts.
MODELS = tuple(source for source in SOURCES if source[0] != "curator")


def compute() -> dict:
    """Choose the steps with disagreeing arrow sets and one order of the panels per rater."""
    i1 = load_results("experiment_i1")
    arrows = {source: i1["drawn"] if source == "curator" else i1["arrows"][source] for source, _ in SOURCES}
    classes = [symmetry_classes(s[0]) for s in i1["steps"]]
    present = [[source for source, _ in SOURCES if arrows[source][k] is not None] for k in range(len(i1["drawn"]))]
    disagree = [k for k, sources in enumerate(present)
                if len({frozenset(up_to_symmetry(arrows[s][k], classes[k]).items()) for s in sources}) > 1]
    chosen = sorted(random.Random(0).sample(disagree, min(STEPS, len(disagree))))
    panels = [(k, source) for k in chosen for source in present[k]]
    orders = [random.Random(rater + 1).sample(panels, len(panels)) for rater in range(RATERS)]
    return {"orders": orders, "steps": i1["steps"], "arrows": arrows, "correct": i1["correct"], "chosen": chosen,
            "disagree": len(disagree), "classes": classes, "panels": len(panels)}


def panel(results: dict, number: int, k: int, source: str) -> str:
    """One numbered panel: the reactant with one source's arrows, the product they give, and a rating scale."""
    reactant, product, _ = results["steps"][k]
    ids, rbe, recorded = step_matrices(reactant, product)
    arrows = results["arrows"][source][k]
    pbe = apply_arrows(rbe, arrows)
    focus = {a for s, _ in SOURCES if results["arrows"][s][k] is not None
             for arrow in results["arrows"][s][k] for a in arrow[1:]}
    scene = Scene(ids, [rbe, recorded], focus, max_atoms=16)
    shift = scene.width + 2.2
    drawing = (
        scene.draw(f"p{number}", rbe) + "\n".join(scene.arrow(f"p{number}", a) for a in arrows.elements())
        + rf"\draw[mv] ({scene.width + 0.5:.3f},{scene.height / 2:.3f}) -- ({shift - 0.5:.3f},{scene.height / 2:.3f});"
        + scene.draw(f"q{number}", pbe, rbe, (shift, 0.0))
    )
    scale = r"\quad".join(rf"$\square$\,{v}" for v in range(1, 6))
    return (
        r"\begin{minipage}[t]{\textwidth}\centering"
        rf"{{\bfseries Panel {number}}}\par\smallskip"
        rf"\begin{{tikzpicture}}[font=\small]{drawing}\end{{tikzpicture}}\par\smallskip"
        rf"{{\footnotesize {scale}}}\end{{minipage}}"
    )


def booklet(results: dict, order: list, path) -> None:
    """One rater's booklet, the panels in that rater's order."""
    doc = Document(documentclass="article", geometry_options=["margin=1.6cm", "landscape", "a4paper"])
    for package in ("amsmath", "amssymb", "xcolor", "graphicx", "tikz"):
        doc.packages.append(NoEscape(rf"\usepackage{{{package}}}"))
    doc.packages.append(NoEscape(r"\usetikzlibrary{arrows.meta,calc,backgrounds}"))
    for name, rgb in PAPER_COLORS.items():
        doc.packages.append(NoEscape(rf"\definecolor{{{name}}}{{HTML}}{{{rgb}}}"))
    doc.packages.append(NoEscape(PAPER_TIKZ))
    doc.append(NoEscape(
        r"\section*{Reading study: arrow-pushing mechanisms}"
        r"Each panel shows the reactant of one elementary step with a set of curly arrows, and to its right the "
        r"product these arrows give. Full arrows move an electron pair, from a lone pair (dots) or a bond to an atom "
        r"or a bond. Half-arrows with one barb move a single electron, in pairs that break a bond (homolysis) or "
        r"make one from two radicals. Atoms carry their map number and charge; grey stubs are bonds to atoms not "
        r"drawn. Please rate how plausible the arrows are as the mechanism of this one elementary step: 1 "
        r"implausible, 2 doubtful, 3 acceptable, 4 good, 5 what you would draw yourself. The same reactant may "
        r"appear more than once, with other arrows and then possibly another product. A panel without arrows proposes that "
        r"nothing happens, and its product is the reactant. Please rate each panel on its own.\par\bigskip"
    ))
    for number, (k, source) in enumerate(order, start=1):
        doc.append(NoEscape(panel(results, number, k, source) + r"\par\bigskip"))
    compile_pdf(doc, path)


def report(results: dict) -> None:
    """The booklets, the key, the empty rating sheet and a summary of the design."""
    out = output_dir(NAME)
    for rater, order in enumerate(results["orders"], start=1):
        booklet(results, order, out / f"reading_study_booklet_rater{rater}")
    key = [{"rater": rater, "panel": n, "step": results["steps"][k][0] + ">>" + results["steps"][k][1], "source": source}
           for rater, order in enumerate(results["orders"], start=1) for n, (k, source) in enumerate(order, start=1)]
    (out / "rating_key.json").write_text(json.dumps(key, indent=1))
    with open(out / "rating_sheet.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rater", "panel", "rating (1-5)"])
        writer.writerows([[entry["rater"], entry["panel"], ""] for entry in key])
    chosen, arrows, correct, classes = results["chosen"], results["arrows"], results["correct"], results["classes"]
    same = {source: sum(arrows[source][k] is not None and up_to_symmetry(arrows[source][k], classes[k])
                        == up_to_symmetry(arrows["curator"][k], classes[k]) for k in chosen) for source, _ in MODELS}
    drawn = {source: sum(arrows[source][k] is not None for k in chosen) for source, _ in MODELS}
    rows = (
        rf"test steps on which at least two arrow sets differ & {results['disagree']} \\"
        rf"steps in the study & {len(chosen)} \\ panels per booklet & {results['panels']} \\"
        rf"booklets, one per rater, each in its own order & {len(results['orders'])} \\ \midrule "
        + " ".join(rf"steps with arrows of {name} & {drawn[source]} \\" for source, name in MODELS)
        + r" \midrule "
        + " ".join(rf"steps where the top-1 product of {name} is the recorded one & "
                   rf"{sum(correct[source][k] for k in chosen)} \\" for source, name in MODELS)
        + r" \midrule "
        + " ".join(rf"steps where the arrows of {name} are the curator's & {same[source]} \\" for source, name in MODELS)
    )
    body = r"\begin{tabular}{@{}lr@{}}\toprule " + rows + r"\bottomrule\end{tabular}"
    caption = (
        r"The material of the reading study. Each drawn test step appears once for every source that gives "
        r"arrows on it: Arrow Flow Matching before and after fine-tuning on the curated PMechDB steps, ELECTRO "
        r"where its electron path gives arrows, and the curator. The study draws steps on which at least two "
        r"arrow sets differ up to symmetry, so that a rating can tell the sources apart. Every panel shows the "
        r"product its own arrows give beside the reactant, since a model's arrows differ from the curator's "
        r"almost only where its product is wrong. All panels share one drawing scale. Each rater receives a "
        r"booklet in an order of its own. The key (\texttt{rating\_key.json}) stays with the experimenter. The "
        r"mean rating per source with a 95\% interval and the inter-rater agreement (Krippendorff's $\alpha$) "
        r"are the result, and they need people, not compute."
    )
    save_figure(out / "reading_study_design", body, caption, "16cm")


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
