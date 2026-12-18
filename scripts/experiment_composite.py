"""R7. The composite score of Table 1 under other definitions.

The composite score of the paper is the geometric mean of top-1 step accuracy,
top-1 pathway accuracy, validity and the mean of the three conservation checks.
For a matrix model an invalid candidate fails every check, so validity enters the
score twice.  This script reads the means of Table 1 from ``../paper/main.tex`` and
recomputes the score under :data:`VARIANTS`, with the rank of every model.

Run from the repository root::

    python -m scripts.experiment_composite --run   # anywhere, it reads one file

Outputs in ``outputs/experiment_composite``: ``results.pkl`` and ``tables.md``.
"""
import re

import numpy as np

from scripts.utils import ANALYSIS_CPU, ROOT, experiment, markdown, save_markdown

NAME = "experiment_composite"
COLUMNS = ("top1", "top3", "top5", "top10", "path1", "valid", "electron", "atom", "proton", "score")
#: Each variant names the pillars whose geometric mean it takes.
VARIANTS = {
    "paper": lambda m: (m["top1"], m["path1"], m["valid"], (m["electron"] + m["atom"] + m["proton"]) / 3),
    "electrons only": lambda m: (m["top1"], m["path1"], m["electron"]),
    "validity and electrons": lambda m: (m["top1"], m["path1"], m["valid"], m["electron"]),
    "accuracy only": lambda m: (m["top1"], m["path1"]),
    "top-10 and path@1, electrons": lambda m: (m["top10"], m["path1"], m["electron"]),
}


def compute() -> dict:
    """The rows of Table 1, each model's ten numbers."""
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


def report(rows: dict) -> None:
    """Score and rank of every model under every variant."""
    scores = {v: {m: float(np.prod(f(r)) ** (1 / len(f(r)))) for m, r in rows.items()} for v, f in VARIANTS.items()}
    ranks = {v: {m: 1 + sum(o > s[m] for o in s.values()) for m in s} for v, s in scores.items()}
    table = [[m] + [f"{scores[v][m]:.4f} ({ranks[v][m]})" for v in VARIANTS] for m in rows]
    text = ("### Composite score of Table 1 under other definitions, rank in brackets\n\n"
            + markdown(["model", *VARIANTS], table))
    save_markdown(NAME, "tables.md", text)
    print(text)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
