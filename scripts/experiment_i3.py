"""I3. Arrow account of the outputs: can a candidate be explained by curly arrows?

Arrow Flow Matching emits every candidate together with the moves that made it.
Any other model emits a product only, and a chemist who wants its mechanism has to
recover it afterwards.  For every candidate of every model the recovery is tried
in the order a chemist would need it:

1. the candidate is a valid molecule;
2. it carries exactly the reactant's atoms under the atom map;
3. it carries the reactant's valence electrons;
4. its difference from the reactant factors into curly arrows or pairs of
   half-arrows (:func:`scripts.utils.recovery_moves`), the neutral recovery that
   asks nothing of the product beyond conserving electrons;
5. it factors into moves of the alphabet whose every prefix is representable
   and whose endpoint the table accepts (:func:`models.afm.decompose`), a test
   that uses Arrow Flow Matching's own table and bridge;
6. every intermediate of that path is itself a valid local state.

A level is counted only when all levels before it hold.  The Molecular
Transformer and Graph2SMILES emit SMILES without an atom map, so for them only
the first level exists.  For Arrow Flow Matching the sixth level is also read off
its own trajectories, the path it actually took.

Outputs in ``outputs/experiment_i3``: ``arrow_account`` (the share of candidates
reaching each level) and ``arrow_account_table``.
"""
import numpy as np

from models.afm import decompose, in_sector
from scripts.utils import (
    ANALYSIS_CPU, DISPLAY_NAMES, MAPPED_MODELS, ROOT, TABLE_MODELS, color, electrons, experiment, load_dump,
    load_truth, mark, pmap, prefix_states, random_part, ranked_cells, recovery_moves, save_figure, step_matrices,
)

NAME = "experiment_i3"
#: The levels of the account, as the figure names them.
LEVELS = ("valid", "same atoms", "same electrons", "curly arrows", "alphabet path", "valid intermediates")


def account(task: tuple[str, str]) -> int:
    """How many levels of the account a mapped candidate reaches (0 to 6)."""
    reactant, candidate = task
    matrices = step_matrices(reactant, candidate)
    if matrices is None:
        return 1
    ids, rbe, pbe = matrices
    ids = ids.astype(np.int64)
    if electrons(rbe) != electrons(pbe):
        return 2
    if recovery_moves(rbe, pbe) is None:
        return 3
    moves = decompose(ids, rbe, pbe)
    if moves is None:
        return 4
    return 5 + all(in_sector(s, ids) for s in prefix_states(rbe, moves))


def own_path(task: tuple[str, list]) -> bool:
    """Whether every state of Arrow Flow Matching's own trajectory is a valid local state.

    A trajectory the model's fallback replaced by the reactant has no moves, and
    passes trivially.
    """
    reactant, moves = task
    ids, rbe, _ = step_matrices(reactant, reactant)
    return all(in_sector(s, ids.astype(np.int64)) for s in prefix_states(rbe, moves))


def compute() -> dict:
    """The level every top-1 and every ranked candidate of every model reaches."""
    truth = load_truth()
    keep = [i for i, s in enumerate(truth["steps"]) if random_part(s)]
    reactants = [truth["steps"][i][0] for i in keep]
    out, raw = {}, {}
    for model in TABLE_MODELS:
        dump = load_dump(model)
        records = [dump[i] for i in keep]
        raw[model] = float(np.mean([r["valid"] for r in records]))
        if model not in MAPPED_MODELS:
            out[model] = {"top1": np.array([int(bool(r["ranked"])) for r in records]), "all": None}
            continue
        tasks = [(reactants[i], m) for i, r in enumerate(records) for m in r["mapped"]]
        levels = pmap(account, tasks)
        owner = np.array([i for i, r in enumerate(records) for _ in r["mapped"]])
        first = np.array([k == 0 for r in records for k in range(len(r["mapped"]))])
        top1 = np.zeros(len(records), dtype=int)
        top1[owner[first]] = np.array(levels)[first]
        out[model] = {"top1": top1, "all": np.array(levels)}
    dump = load_dump("afm")
    afm = [dump[i] for i in keep]
    own = pmap(own_path, [(reactants[i], [] if r["trace"][0]["fallback"] else r["trace"][0]["moves"])
                          for i, r in enumerate(afm) if r["ranked"]])
    return {"levels": out, "afm_own_path": float(np.mean(own)), "n": len(reactants), "raw_valid": raw}


def shares(levels: np.ndarray) -> list[float]:
    """Share of candidates reaching each level, in %."""
    return [100 * float(np.mean(levels >= k + 1)) for k in range(len(LEVELS))]


def all_shares(results: dict, model: str) -> list[float]:
    """Levels over all candidates: raw validity over the ten draws, then shares of the valid ones.

    The ranked list keeps valid candidates only, so the first level is read from
    the fraction of valid draws the dump stores, and every further level is the
    share of those valid candidates that reach it, times that fraction.
    """
    valid = results["raw_valid"][model]
    return [100 * valid] + [valid * v for v in shares(results["levels"][model]["all"])[1:]]


def report(results: dict) -> None:
    """Lines of the share reaching each level, for the top-1 and for all ranked candidates."""
    ticks = ",".join(f"{{{t}}}" for t in LEVELS)
    panels = []
    for p, (key, title) in enumerate((("top1", "(a) Top-1 candidates"), ("all", "(b) All ten candidates"))):
        plots = []
        for model in TABLE_MODELS:
            levels = results["levels"][model][key]
            if levels is None and key == "all":
                plots.append(rf"\addplot[color={color(model)}, mark={mark(model)}, mark size=2pt, thick] coordinates "
                             rf"{{(0,{100 * results['raw_valid'][model]:.3f})}};")
                continue
            values = (shares(levels) if key == "top1" else all_shares(results, model))[: 6 if model in MAPPED_MODELS else 1]
            coords = " ".join(f"({k},{v:.3f})" for k, v in enumerate(values))
            plots.append(rf"\addplot[color={color(model)}, mark={mark(model)}, mark size=2pt, thick] coordinates {{{coords}}};"
                         + (rf"\addlegendentry{{{DISPLAY_NAMES[model]}}}" if p == 0 else ""))
        legend = (r", legend style={font=\scriptsize, draw=none, fill=none, at={(1.08,-0.42)}, anchor=north, "
                  r"cells={anchor=west}}, legend columns=5" if p == 0 else "")
        shift = "" if p == 0 else r", at={(a.east)}, anchor=west, xshift=1.4cm"
        panels.append(
            rf"\begin{{axis}}[name={'ab'[p]}{shift}, width=8.6cm, height=6.4cm, ymin=0, ymax=102, "
            rf"xtick={{0,...,5}}, xticklabels={{{ticks}}}, xticklabel style={{rotate=30, anchor=east, font=\scriptsize}}, "
            rf"ylabel={{share reaching the level (\%)}}, title={{{title}}}, title style={{font=\small}}, "
            r"ymajorgrids=true, xmajorgrids=true, grid style={dashed,opacity=0.3}, label style={font=\small}, "
            rf"tick label style={{font=\scriptsize}}{legend}]" + "".join(plots) + r"\end{axis}"
        )
    body = r"\begin{tikzpicture}" + "".join(panels) + r"\end{tikzpicture}"
    caption = (
        rf"How far each candidate on the {results['n']:,} steps of the random part of the analysis subset can be explained by "
        r"curly arrows. Each level requires the ones on its left: a valid molecule, the reactant's atoms, "
        r"the reactant's electrons, a factorisation into curly arrows or pairs of half-arrows (the neutral "
        r"recovery), a path of moves of the alphabet that ends in a state Arrow Flow Matching's table accepts, "
        r"and a path whose every intermediate is a valid local state. Levels one to four ask the same of every "
        r"model; levels five and six ask for Arrow Flow Matching's own construction. The two string models stop "
        r"at the first level, since their SMILES carry no atom map. In (b) the first level is the share of the "
        r"ten sampled candidates that are valid, and each further level is that share times the fraction of the "
        r"distinct valid candidates that reach it. Every candidate of Arrow Flow Matching comes with its own path "
        r"of moves, which the recovery need not find. The last level asks more than the model: of its own "
        rf"top-1 trajectories, {100 * results['afm_own_path']:.1f}\% pass only through valid local states, "
        r"the others through intermediates such as a hydrogen bonded to two atoms."
    )
    save_figure(ROOT / "outputs" / NAME / "arrow_account", body, "I3. Can a candidate be explained by curly arrows?",
                caption, "18cm")
    cells = {}
    for key in ("top1", "all"):
        grid = []
        for model in TABLE_MODELS:
            levels = results["levels"][model][key]
            values = [100 * results["raw_valid"][model]] if levels is None else (
                shares(levels) if key == "top1" else all_shares(results, model))
            grid.append([(v,) if k == 0 or model in MAPPED_MODELS else "--" for k, v in enumerate(values)]
                        + ["--"] * (len(LEVELS) - len(values)))
        cells[key] = ranked_cells(grid, [True] * len(grid), show=lambda s: f"{s[0]:.2f}")
    rows = [f"{DISPLAY_NAMES[model] if key == 'top1' else ''} & {name} & " + " & ".join(cells[key][m]) + r" \\"
            for m, model in enumerate(TABLE_MODELS) for key, name in (("top1", "top-1"), ("all", "all"))]
    table = (r"\begin{tabular}{@{}llrrrrrr@{}}\toprule model & candidates & " + " & ".join(LEVELS)
             + r" \\ \midrule " + " ".join(rows) + r"\bottomrule\end{tabular}")
    save_figure(ROOT / "outputs" / NAME / "arrow_account_table", table, "I3. The arrow account in numbers",
                r"Share of candidates (\%) reaching each level of the account. For all ten candidates the first "
                r"level is the share of valid draws, and each further level that share times the fraction of the "
                r"distinct valid candidates that reach the level. The first three places of each column are "
                r"coloured as in the paper's table, among the top-1 rows and among the rows of all candidates "
                r"apart.", "17cm")


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU)
