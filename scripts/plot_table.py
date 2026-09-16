"""Render the headline table over repeated runs as ``outputs/table.pdf``.

Reads every evaluation the study submitted by :mod:`scripts.submit_table` has
produced, groups them by model, and writes each entry as the mean over its
repetitions with the spread underneath.  A run that has not finished simply is
not there, so the table can be drawn at any point and says, per model, how many
repetitions it rests on.

The columns, the row order and the colouring of the three best entries per column
follow the paper's table exactly, so the two can be read against each other.
"""
import json
import math
from pathlib import Path

from pylatex import Document, NoEscape

from utils import composite_score
from scripts.style import DISPLAY_NAMES, TABLE_MODELS, TABLE_RULE
from scripts.submit_table import DECODE, OUTPUTS, RANKING, SIZE

RUNS_DIR = Path(OUTPUTS) / "runs"
OUTPUT_FILE = Path("outputs/table")

#: Decimal places every entry is printed and ranked at.  Ranking on the printed
#: value rather than on the full float is what makes ties in the table ties in the
#: colouring too.
PRECISION = 4

#: The metric each column reports, as a function of one run's metrics dict.  The
#: accuracies are read off the Top-k curve, validity and conservation at the
#: macro/meank protocol -- every step weighted equally, every candidate in the
#: budget scored -- and the overall score is derived rather than stored.
COLUMNS = (
    ("top-1", lambda m: m["step_accuracy"][0]),
    ("top-3", lambda m: m["step_accuracy"][2]),
    ("top-5", lambda m: m["step_accuracy"][4]),
    ("top-10", lambda m: m["step_accuracy"][9]),
    ("path@1", lambda m: m["pathway_accuracy"][0]),
    ("valid.", lambda m: m["validity_macro_meank"]),
    ("elec.", lambda m: m["electron_macro_meank"]),
    ("atom", lambda m: m["heavy_atom_macro_meank"]),
    ("prot.", lambda m: m["proton_macro_meank"]),
    ("score", composite_score),
)

#: Colours of the first, second and third best entry of a column, matching the
#: paper's ``okc`` / ``elec`` / ``nogo``.
PLACE_COLORS = (
    ("okc", "1B9E77"),
    ("elec", "7570B3"),
    ("nogo", "D95F02"),
)

#: Width the table and its note are typeset into.  The tabular is scaled to it, so
#: the note below wraps to exactly the width of the table above it.
WIDTH = "19cm"


def load_runs(runs_dir: Path) -> dict[str, list[dict]]:
    """Collect the finished repetitions of each model.

    Parameters
    ----------
    runs_dir : Path
        Directory holding one subdirectory per ``{model}_{size}_s{t}_e{e}`` run.

    Returns
    -------
    dict
        ``{model: [metrics, ...]}``, models with no finished repetition omitted.
    """
    found = {
        model: [
            json.loads(path.read_text())
            for path in sorted(
                runs_dir.glob(f"{model}_{SIZE}_s*_e*/metrics_{DECODE}_{RANKING}.json")
            )
        ]
        for model in TABLE_MODELS
    }
    return {model: runs for model, runs in found.items() if runs}


def spread(values: list[float]) -> float:
    """Sample standard deviation of ``values``, and zero for a single value."""
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1))


def places(means: list[float]) -> list[int]:
    """Rank each mean within its column, ties sharing a place.

    Parameters
    ----------
    means : list of float
        One column's entry per model, in row order.

    Returns
    -------
    list of int
        Zero-based place of each entry among the distinct printed values.
    """
    ranked = sorted({round(v, PRECISION) for v in means}, reverse=True)
    return [ranked.index(round(v, PRECISION)) for v in means]


def cell(mean: float, deviation: float, place: int) -> str:
    """Typeset one entry as its mean with the spread subscripted, coloured by place."""
    body = rf"${mean:.{PRECISION}f}_{{\pm {deviation:.{PRECISION}f}}}$"
    styled = [rf"{{\color{{{name}}}\boldmath {body}}}" for name, _ in PLACE_COLORS] + [body]
    return styled[min(place, len(PLACE_COLORS))]


def build_rows(runs: dict[str, list[dict]]) -> list[str]:
    """Typeset one LaTeX row per model, colouring the three best entries per column.

    Parameters
    ----------
    runs : dict
        Finished repetitions per model, as returned by :func:`load_runs`.

    Returns
    -------
    list of str
        One row per model, in :data:`scripts.style.TABLE_MODELS` order.
    """
    models = [m for m in TABLE_MODELS if m in runs]
    values = {
        header: [[read(r) for r in runs[m]] for m in models] for header, read in COLUMNS
    }
    ranks = {header: places([sum(v) / len(v) for v in col]) for header, col in values.items()}
    rows = []
    for i, model in enumerate(models):
        params = sum(r["num_params"] for r in runs[model]) / len(runs[model]) / 1e6
        entries = [
            cell(sum(values[header][i]) / len(values[header][i]),
                 spread(values[header][i]), ranks[header][i])
            for header, _ in COLUMNS
        ]
        name = DISPLAY_NAMES[model]
        emphasised = rf"\textbf{{{name}}}" if model == "afm" else name
        rows.append(
            f"{emphasised} & {len(runs[model])} & {params:.2f}\\,M & " + " & ".join(entries) + r" \\"
        )
    return rows


def build_table(runs: dict[str, list[dict]], output_file: Path) -> None:
    """Compile the table to a standalone PDF.

    Parameters
    ----------
    runs : dict
        Finished repetitions per model, as returned by :func:`load_runs`.
    output_file : Path
        Output path without extension.
    """
    doc = Document(documentclass="standalone", document_options="preview")
    doc.packages.append(NoEscape(r"\usepackage{booktabs}"))
    doc.packages.append(NoEscape(r"\usepackage{graphicx}"))
    doc.packages.append(NoEscape(r"\usepackage{xcolor}"))
    for name, rgb in PLACE_COLORS:
        doc.packages.append(NoEscape(rf"\definecolor{{{name}}}{{HTML}}{{{rgb}}}"))

    rows = build_rows(runs)
    # The rule separating the six baselines from the three flow models sits after
    # however many baselines actually have runs, so a partially finished study
    # still rules off in the right place.
    baselines = sum(1 for m in TABLE_MODELS[:TABLE_RULE] if m in runs)
    body = "\n".join(rows[:baselines] + [r"\midrule "] + rows[baselines:])
    header = " & ".join(["model", "reps", "params"] + [h for h, _ in COLUMNS])
    repetitions = ", ".join(str(n) for n in sorted({len(r) for r in runs.values()}))

    doc.append(NoEscape(
        rf"\begin{{minipage}}{{{WIDTH}}}"
        r"\centering"
        r"{\large\bfseries The comparison at the smallest width, over repeated runs}"
        r"\par\medskip"
        r"\setlength{\tabcolsep}{4pt}"
        rf"\resizebox{{{WIDTH}}}{{!}}{{"
        r"\begin{tabular}{@{}lrrrrrrrrrrrr@{}}"
        r"\toprule "
        rf"{header} \\"
        r"\midrule "
        rf"{body}"
        r"\bottomrule "
        r"\end{tabular}}"
        r"\par\medskip"
        r"\footnotesize Every model is trained five times and each checkpoint is "
        r"evaluated five times, so an entry is the mean over up to 25 measurements "
        r"with the sample standard deviation subscripted. The \emph{reps} column "
        rf"gives how many of them the row rests on (present: {repetitions}). "
        r"Candidates are drawn by sampling and ranked by frequency, the one "
        r"protocol every model can fill. Path@1 is the recursive roll-out; the "
        r"last four columns are validity and electron, heavy-atom and proton "
        r"conservation, each averaged over the candidate budget; the score column "
        r"is the geometric-mean composite. In each column the "
        r"{\color{okc}\textbf{1st}}, {\color{elec}\textbf{2nd}} and "
        r"{\color{nogo}\textbf{3rd}} best mean is coloured, ties sharing a place. "
        r"The top-1 ceiling induced by branching in the data is 0.8840."
        r"\end{minipage}"
    ))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    doc.generate_pdf(str(output_file), clean_tex=False, compiler="pdflatex")
    print(f"Table saved to: {output_file}.pdf")


if __name__ == "__main__":
    data = load_runs(RUNS_DIR)
    if data:
        build_table(data, OUTPUT_FILE)
    else:
        print(f"No finished repetitions under {RUNS_DIR}; nothing to plot.")
