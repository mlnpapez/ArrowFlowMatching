"""Shared input: the prediction dump every analysis experiment reads.

It writes no figure or table of the paper.  Experiments 3, 7, 8, 10 and 14 read
its predictions, and ``experiment_4`` adds the dump of every fine-tuned run.

Every model of the table predicts the analysis subset of the test split
(:func:`scripts.utils.analysis_subset`): a seeded random sample of test steps,
plus every step FlowER took from PMechDB and RMechDB.  Each model decodes under
the protocol of Table 2 of the paper, ten candidates sampled from the
model and ranked by how often each product arrived, so that the analyses read
exactly the predictions the table scores.  Per step the dump keeps the ranked
canonical products, the same products with the reactant's atom map where the
model keeps one, and the fraction of valid candidates.

Three models also keep what they compute on the way.

* Arrow Flow Matching is sampled by :func:`scripts.utils.afm_trace`, the model's
  own sampler with every trajectory recorded, and its candidates pass through the
  model's own fallback (:func:`models.afm._emit`), which replaces a state RDKit
  cannot read back by the reactant.  Each ranked product comes with the moves of
  the trajectory that made it and the state of the move head before each move.
* ELECTRO keeps the electron path of every ranked product.
* Discrete FlowER keeps, for the chain behind its top-1 candidate, the entropy of
  its entry heads at every Euler step and the share of it on the reaction
  centre.  On the chemist-arrow test steps it and Continuous FlowER also keep the
  states of that chain.

The report caches the ground truth of the subset (:func:`scripts.utils.load_truth`),
checks the dump against the metrics of the full test split under the same
protocol, and counts why the training bridge cannot write the steps it cannot.

Run from the repository root::

    python -m scripts.dump                  # one GPU job per model, then the report
    python -m scripts.dump --after 123      # the same, once job 123 has succeeded
    python -m scripts.dump --run afm        # one model, inside a job
    python -m scripts.dump afm_finetuned_polar  # a fine-tuned run, then the report
    python -m scripts.dump --report-only    # the checks
"""
import json
import sys
from collections import Counter

import numpy as np
import torch
from pylatex import NoEscape

from arrow_flow_matching.chem import canonical_match_smiles, product_mapped_smiles_from_be
from models.afm import _emit
from arrow_flow_matching.ranking import Score
from arrow_flow_matching.recon import rank_mapped, reconstruct
from scripts.utils import (
    AFTER_FLAG, ANALYSIS_CPU, ANALYSIS_GPU, ANALYSIS_MEM, ANALYSIS_SIZE, BUDGET, DISPLAY_NAMES,
    FILTER, GPU, MAPPED_MODELS, PAPER_PROTOCOL, REPORT_ONLY_FLAG, ROOT, RUN_FLAG, TABLE_MODELS,
    TABLE_RULE,
    afm_trace, analysis_subset, autocast, batches, bootstrap, captioned, chain_uncertainty, colored,
    compile_pdf, document, electro_candidates, family, load_dump, load_model, load_results, load_truth, places,
    pmap, random_part, result_record, save_results, submit, top_chain, why_inexpressible,
)

NAME = "dump"


def afm_candidates(batch: dict, traces: list[list[dict]]) -> list[list[tuple[str, Score]]]:
    """Rebuild the product of every traced hypothesis exactly as the model emits it.

    The states are rebuilt by the model's reconstruction and then passed through
    its fallback, so a candidate RDKit cannot read back becomes the reactant, as
    in :meth:`models.afm.ArrowFlowMatching.mapped_candidates`.  A hypothesis that
    fell back is flagged, since its moves no longer lead to its candidate.
    """
    candidates = reconstruct(
        batch["reactant_mols"],
        [[h["state"].astype(float) for h in hyps] for hyps in traces],
        [[Score(h["score"], len(h["moves"]) + 1) for h in hyps] for hyps in traces],
        product_mapped_smiles_from_be,
    )
    raw = [[m for m, _ in group] for group in candidates]
    lengths = batch["lengths"]
    n = batch["src"].shape[1]
    node = torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]
    source = batch["src"].masked_fill(~(node[:, None] & node[:, :, None]), 0.0).cpu().numpy()
    emitted = _emit(batch["reactant_mols"], source, lengths, candidates)
    for hyps, before, group in zip(traces, raw, emitted):
        for hyp, old, (new, _) in zip(hyps, before, group):
            hyp["fallback"] = old != new
    return emitted


def mapped_record(candidates: list[tuple[str, Score]], ranked: list[tuple[str, float]]) -> dict:
    """The dump record of one step of a model that keeps the atom map."""
    return {
        "ranked": [canonical_match_smiles(m) for m, _ in ranked],
        "mapped": [m for m, _ in ranked],
        "scores": [float(s) for _, s in ranked],
        "valid": float(np.mean([bool(m) and bool(canonical_match_smiles(m)) for m, _ in candidates])),
    }


def best_of(extras: list, candidates: list[tuple[str, Score]], ranked: list[str]) -> list:
    """For each ranked product, the extra record of the best-scored candidate that made it."""
    return [extras[top_chain(candidates, product)] for product in ranked]


def dump(name: str) -> list[dict]:
    """Predict the analysis subset with one model under the paper's protocol.

    Parameters
    ----------
    name : str
        Model key, or the key of a fine-tuned run (:func:`scripts.utils.finetuned`),
        which is dumped exactly like the model it was fine-tuned from, either possibly
        ending in :data:`scripts.utils.FILTER` for a filtered FlowER model.

    Returns
    -------
    list of dict
        One record per step of the subset, in subset order.
    """
    network, collate, cfg = load_model(name, overrides=PAPER_PROTOCOL)
    model = family(name)
    # A filtered FlowER model keeps the chains its filter passes, whose states the analyses of the chains do not read.
    chained = not name.endswith(FILTER)
    steps = analysis_subset()
    chemist = load_results("chemist_arrows")["test"]
    size = cfg.model.get("eval_batch_size", cfg.eval_batch_size)
    records: list[dict] = [{} for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, size):
            if not chained:
                candidates = network.candidates(batch, BUDGET)
            elif model == "afm":
                traces = afm_trace(network, batch, BUDGET)
                candidates = afm_candidates(batch, traces)
            elif model == "electro":
                start = network._node_mask(batch["lengths"], batch["atom_index"].size(1))
                candidates, paths = electro_candidates(network, batch, BUDGET, start)
            elif model == "flower_discrete":
                matrices, scores, chains = network.sample_chains(batch, BUDGET)
                candidates = reconstruct(batch["reactant_mols"], matrices, scores, product_mapped_smiles_from_be)
            elif model == "flower":
                matrices, chains = network.sample_chains(batch, BUDGET)
                scores = [[Score(0.0, 1)] * BUDGET for _ in matrices]
                candidates = reconstruct(batch["reactant_mols"], matrices, scores, product_mapped_smiles_from_be)
            elif model in MAPPED_MODELS:
                candidates = network.mapped_candidates(batch, BUDGET)
            if model in MAPPED_MODELS:
                ranked = rank_mapped(candidates, network.aggregate, network.hparams.rank_length_penalty)
                for k, i in enumerate(group):
                    records[i] = mapped_record(candidates[k], ranked[k])
            else:
                for i, result in zip(group, network.predict(batch, BUDGET)):
                    records[i] = result_record(result, steps[i][0])
            if model == "afm":
                for k, i in enumerate(group):
                    records[i]["trace"] = [
                        {key: v for key, v in hyp.items() if key != "state"}
                        for hyp in best_of(traces[k], candidates[k], records[i]["ranked"])
                    ]
            if model == "electro":
                for k, i in enumerate(group):
                    records[i]["paths"] = best_of(paths[k], candidates[k], records[i]["ranked"])
            if model in ("flower", "flower_discrete") and chained:
                tops = [top_chain(candidates[k], records[i]["ranked"][0]) if records[i]["ranked"] else 0
                        for k, i in enumerate(group)]
                chosen = torch.stack([chains[k][c] for k, c in enumerate(tops)])
                sizes = [int(v) for v in batch["lengths"].tolist()]
                for k, i in enumerate(group):
                    kept = steps[i][:2] in chemist
                    records[i]["states"] = chosen[k, :, : sizes[k], : sizes[k]].float().cpu().numpy() if kept else None
            if model == "flower_discrete" and chained:
                entropy, share = chain_uncertainty(network, batch, chosen)
                for k, i in enumerate(group):
                    records[i]["entropy"], records[i]["centre_entropy"] = entropy[k], share[k]
            print(f"{name}: {sum(bool(r) for r in records)}/{len(steps)}", flush=True)
    return records


def summarise() -> dict:
    """Accuracy of every dump beside the full-split metrics, and why steps are inexpressible."""
    truth = load_truth()
    steps = truth["steps"]
    tagged = np.array([not random_part(s) for s in steps])
    rows = {}
    for model in TABLE_MODELS:
        records = load_dump(model)
        top1 = [bool(r["ranked"]) and r["ranked"][0] == g for r, g in zip(records, truth["product"])]
        top10 = [g in r["ranked"][:10] for r, g in zip(records, truth["product"])]
        full = json.loads((ROOT / "outputs" / "runs" / f"{model}_{ANALYSIS_SIZE}" /
                           "metrics_sample_frequency.json").read_text())
        rows[model] = {
            "top1_random": bootstrap(np.array(top1)[~tagged]),
            "top10_random": bootstrap(np.array(top10)[~tagged]),
            "top1_tagged": bootstrap(np.array(top1)[tagged]),
            "valid": float(np.mean(np.array([r["valid"] for r in records])[~tagged])),
            "full_top1": full["step_accuracy"][0], "full_top10": full["step_accuracy"][9],
            "full_valid": full["validity_macro_meank"],
        }
    missing = [i for i, ref in enumerate(truth["reference"]) if ref is None]
    reasons = pmap(why_inexpressible, [steps[i][:2] for i in missing], chunksize=4)
    part = ["random part" if random_part(s) else f"tagged {s[2]}" for s in steps]
    return {"rows": rows, "n_random": int((~tagged).sum()), "n_tagged": int(tagged.sum()),
            "reasons": Counter((part[i], reason) for i, reason in zip(missing, reasons)), "parts": Counter(part)}


def report(summary: dict) -> None:
    """Table of the dump against the full-split metrics, and table of the inexpressible steps."""
    rows_of = summary["rows"]
    outside = [DISPLAY_NAMES[m] for m in TABLE_MODELS
               if not rows_of[m]["top1_random"][1] <= rows_of[m]["full_top1"] <= rows_of[m]["top1_random"][2]]
    keys = ("top1_random", "full_top1", "top10_random", "full_top10", "top1_tagged", "valid", "full_valid")
    value = lambda r, key: r[key][0] if isinstance(r[key], tuple) else r[key]
    ranks = {key: places([value(rows_of[m], key) for m in TABLE_MODELS], precision=4) for key in keys}
    rows = []
    for k, model in enumerate(TABLE_MODELS):
        r = rows_of[model]
        m1, lo1, hi1 = r["top1_random"]
        mark = r"\textcolor{okc}{\checkmark}" if lo1 <= r["full_top1"] <= hi1 else r"\textcolor{nogo}{$\times$}"
        cell = {key: colored(f"{value(r, key):.4f}", ranks[key][k]) for key in keys}
        rule = r"\midrule " if k == TABLE_RULE else ""
        rows.append(
            f"{rule}{DISPLAY_NAMES[model]} & {cell['top1_random']} {{\\scriptsize [{lo1:.3f}, {hi1:.3f}]}} & "
            f"{cell['full_top1']} & {mark} & {cell['top10_random']} & {cell['full_top10']} & "
            f"{cell['top1_tagged']} & {cell['valid']} & {cell['full_valid']} \\\\"
        )
    body = (
        r"\begin{tabular}{@{}lrrcrrrrr@{}}\toprule "
        r"& \multicolumn{3}{c}{top-1} & \multicolumn{2}{c}{top-10} & top-1 & \multicolumn{2}{c}{validity} \\"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){8-9}"
        r"model & subset & full split & in CI & subset & full split & tagged & subset & full split \\ \midrule "
        + " ".join(rows) + r"\bottomrule\end{tabular}"
    )
    caption = (
        rf"Every model predicted {summary['n_random']:,} random test steps and the {summary['n_tagged']:,} test "
        r"steps FlowER took from PMechDB and RMechDB (tags PM, PC, RS, RC), under the protocol of the paper's "
        r"table: ten candidates sampled from the model and ranked by frequency. On the random part its top-1, "
        r"top-10 and validity must equal what \texttt{eval.py} measured on the full test split under the same "
        r"protocol, up to sampling error. The bracket is the 95\% bootstrap interval of the subset top-1 over "
        r"steps, and the tick says that the full-split value lies inside it. "
        + (rf"{', '.join(outside)} fall outside it; a sampling decoder draws new candidates on every run, and "
           r"the interval covers the choice of steps only. " if outside else "")
        + r"Both validities are the mean over the ten candidates of a step (the \emph{macro} validity). The "
        r"tagged column is the top-1 on the curated steps. The first three places of each column are coloured "
        r"as in the paper's table."
    )
    doc = document(tikz=False)
    doc.append(NoEscape(captioned(body, caption, "18cm")))
    compile_pdf(doc, ROOT / "outputs" / NAME / "dump_check")

    parts = summary["parts"]
    reasons = sorted({reason for _, reason in summary["reasons"]})
    groups = sorted(parts)
    table = (
        r"\begin{tabular}{@{}l" + "r" * len(groups) + r"@{}}\toprule reason & "
        + " & ".join(rf"\rotatebox{{60}}{{{g} ({parts[g]:,})}}" for g in groups) + r" \\ \midrule "
        + " ".join(reason + " & " + " & ".join(str(summary["reasons"][(g, reason)]) for g in groups) + r" \\"
                   for reason in reasons)
        + r" \midrule all & " + " & ".join(str(sum(summary["reasons"][(g, r)] for r in reasons)) for g in groups)
        + r" \\ \bottomrule\end{tabular}"
    )
    caption = (
        r"The steps of the analysis subset that the training bridge cannot write as moves, by the first test of "
        r"\texttt{decompose} they fail. The product must be a state the stop gate accepts. The change must "
        r"factor into moves: a step that changes a lone-pair count by an odd amount into homolyses and "
        r"colligations, together with pair arrows where it also moves an electron pair, and any other step into "
        r"pair arrows. Some order of the moves must keep every prefix admissible. Training drops every such step, and the "
        r"experiments that need the reference path leave them out. Each column head gives the size of its part."
    )
    doc = document(tikz=False)
    doc.append(NoEscape(captioned(table, caption, "16cm")))
    compile_pdf(doc, ROOT / "outputs" / NAME / "inexpressible")


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == [RUN_FLAG]:
        save_results(NAME, dump(args[1]), f"{args[1]}.pkl")
    elif args[:1] == [REPORT_ONLY_FLAG]:
        load_truth()
        summary = summarise()
        save_results(NAME, summary, "summary.pkl")
        report(summary)
    else:
        after = args[args.index(AFTER_FLAG) + 1] if AFTER_FLAG in args else ""
        models = [m for m in args if m.startswith(TABLE_MODELS)] or list(TABLE_MODELS)
        jobs = [
            submit(f"{NAME}_{m}", ANALYSIS_GPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {m}\n", gres=GPU,
                   after=after)
            for m in models
        ]
        last = submit(f"{NAME}_report", ANALYSIS_CPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                      after=":".join(jobs), kind="afterany")
        print(f"Submitted {len(jobs)} dump jobs ({' '.join(jobs)}) and the report {last}")


if __name__ == "__main__":
    main()
