"""What conservation itself buys: Arrow Flow Matching over an alphabet that does not conserve electrons.

Paper outputs
-------------
* Table 31, the two alphabets on the whole test split.
* Table 32, their recursive pathway search.

The ablation keeps everything of the paper's nano model and changes its elementary
event alone.  The chain takes unit changes of one matrix entry
(:data:`models.afm.INCREMENTS`), one lone-pair electron of an atom or one bond order
up or down, in place of the four moves (:data:`models.afm.ARROWS`).  The training
path of a step is the path of its moves with each move written as its three unit
changes (:func:`models.afm.increments`), so both models see the same steps, the same
orders and the same products.  The backbone, the head, the loss, the stop gated by
the validity table, the exact probability, the training recipe and the seed are
those of ``configs/model/afm.yaml``, and the roll-out budget is three times its 40
moves.  The chain can then stop at a valid molecule that has lost or gained
electrons, so the model can break conservation and needs the filter that the
FlowER models need.

Three rows are measured, the paper's checkpoint ``afm``, the ablation
:data:`KEY`, and the ablation with the filter and resampling of Table 2.

1. Accuracy, validity and conservation over the seeds of :data:`EVAL_SEEDS`, as ``experiment_1``
   measures them, on the whole test split.
2. Network evaluations and time per step on an H200, as ``experiment_9``
   measures them, in one job for both alphabets.  The filtered row costs the chains
   a sequential sampler draws until ten pass, as in Table 2.
3. The recursive pathway search of ``experiment_13`` with its counters, on a V100.

Run from the repository root::

    python -m scripts.experiment_16                 # every missing job
    python -m scripts.experiment_16 --run timing    # the timing job (inside a job)
    python -m scripts.experiment_16 --report-only   # the table

Outputs in ``outputs/experiment_16``: one run directory per evaluation pass,
``timing.pkl`` and ``tables.md``.
"""
import json
import sys
import time

import numpy as np
import torch

from arrow_flow_matching.recon import passes
from scripts.experiment_9 import POOL, TIMING_BATCH, TIMING_STEPS, clock, steps_of
from scripts.experiment_5 import AFM_CONFIG
from scripts.experiment_13 import NAME as SEARCH_NAME, jobs, merged
from scripts.utils import (
    ANALYSIS_MEM, BUDGET, EVAL, FILTER, FILTER_DRAWS, GPU, INCREMENT, MEM, PAPER_PROTOCOL, REPORT_ONLY_FLAG, ROOT,
    RUN_FLAG, SEARCH, TIMED, autocast, batches, load_model, load_results, markdown, model_overrides, output_dir,
    queued, run_name, save_markdown, save_results, submit, submit_multi_gpu,
)

NAME = "experiment_16"
#: The ablation's key, its run directory ``outputs/runs/afm_nano_increments``.
KEY = f"afm{INCREMENT}"
#: The rows, the paper's model first.
ROWS = ("afm", KEY, f"{KEY}{FILTER}")
LABELS = {"afm": "Arrow Flow Matching, moves", KEY: "Arrow Flow Matching, unit increments",
          f"{KEY}{FILTER}": "Arrow Flow Matching, unit increments + filter + resample"}
#: Evaluation seeds of each row, each one pass over the test split.  A pass of the filtered row draws three times
#: the chains of a pass of the others, so it runs one seed.
EVAL_SEEDS = {"afm": (0, 1, 2), KEY: (0, 1, 2), f"{KEY}{FILTER}": (0,)}
OUTPUTS = f"outputs/{NAME}"
#: The name of the timing job.
TIMING = "timing"
#: Columns of the accuracy table, read from one pass's metrics as in ``experiment_1``.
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
)


def metrics_path(key: str, seed: int):
    """The metrics file of one evaluation pass of a row."""
    return ROOT / OUTPUTS / "runs" / f"{key}_e{seed}" / "metrics_sample_frequency.json"


def evaluation(key: str, seed: int) -> str:
    """The ``eval.py`` command of one pass of a row, on the checkpoint of its model."""
    model = key.removesuffix(FILTER)
    return (f"python eval.py {model_overrides(model)} model_name={key}_e{seed} seed={seed} "
            f"ckpt_path=outputs/runs/{run_name(model)}/checkpoints/best.ckpt outputs_dir={OUTPUTS} "
            f"{' '.join(PAPER_PROTOCOL)}" + f" model.filter_draws={FILTER_DRAWS}" * key.endswith(FILTER) + "\n")


@torch.no_grad()
def timing() -> dict:
    """Evaluations and time per step of both alphabets, and the draws and checks the filter of the ablation needs.

    The ablation draws :data:`scripts.experiment_9.POOL` chains per step, and
    a sequential sampler would have drawn them until ``BUDGET`` pass the checks of
    the paper's metrics, all of them where fewer pass.
    """
    steps = steps_of("afm")[0][:TIMING_STEPS]
    out = {"gpu": torch.cuda.get_device_name(),
           "decoders": {key: clock(key, steps, (TIMING_BATCH,))[0][TIMING_BATCH] for key in ROWS[:2]}}
    network, collate, _ = load_model(KEY, overrides=PAPER_PROTOCOL)
    needed, seconds, checked = [], 0.0, 0
    with autocast():
        for _, batch in batches(steps, collate, TIMING_BATCH):
            groups = network.mapped_candidates(batch, POOL)
            start = time.perf_counter()
            passing = [np.flatnonzero(passes(r, g)) for r, g in zip(batch["reactants"], groups)]
            seconds += time.perf_counter() - start
            checked += POOL * len(groups)
            needed += [int(p[BUDGET - 1]) + 1 if len(p) >= BUDGET else POOL for p in passing]
    out["draws"] = float(np.mean(needed))
    out["check_ms"] = 1000 * seconds / checked
    return out


def costs(result: dict) -> dict:
    """Evaluations and milliseconds per step of every row, the filtered row as in Table 2."""
    rows = {key: (d["rows"], d["ms"]) for key, d in result["decoders"].items()}
    plain = result["decoders"][KEY]
    share = result["draws"] / BUDGET
    rows[f"{KEY}{FILTER}"] = (plain["rows"] * share, plain["ms"] * share + result["check_ms"] * result["draws"])
    return rows


def report() -> None:
    """The accuracy, cost and pathway-search table of the rows on disk."""
    cost = costs(load_results(NAME, f"{TIMING}.pkl")) if (output_dir(NAME) / f"{TIMING}.pkl").exists() else {}
    rows = []
    for key in ROWS:
        found = [json.loads(metrics_path(key, s).read_text()) for s in EVAL_SEEDS[key] if metrics_path(key, s).exists()]
        values = [np.array([read(m) for m in found]) for _, read in COLUMNS]
        rows.append([LABELS[key], str(len(found))]
                    + [f"{v.mean():.4f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.4f}" if len(v) else "" for v in values]
                    + ([f"{cost[key][0]:.1f}", f"{cost[key][1]:.2f}"] if key in cost else ["", ""]))
    text = "### Accuracy, validity, conservation and cost per step\n\n" + markdown(
        ["model", "passes", *(h for h, _ in COLUMNS), "evaluations per step", "ms per step"], rows)
    searched = {key: merged([load_results(SEARCH_NAME, f"{j}.pkl") for j in jobs(key)]) for key in ROWS
                if all((output_dir(SEARCH_NAME) / f"{j}.pkl").exists() for j in jobs(key))}
    lines = []
    for key, r in searched.items():
        expansions = np.array(r["rollout_expansions"])
        cost_top1 = np.array(r["rollout_cost_top1"])
        solved = cost_top1 >= 0
        lines.append([LABELS[key], f"{r['pathway_accuracy'][0]:.4f}"]
                     + [f"{np.mean(solved & (cost_top1 <= b)):.4f}" for b in (10, 20)]
                     + [f"{expansions.mean():.1f}", f"{np.sum(r['rollout_flawed_expansions']) / expansions.sum():.4f}",
                        f"{r['rollout_evaluations'] / expansions.sum():.1f}",
                        f"{1000 * r['rollout_seconds'] / expansions.sum():.1f}", r["gpu"]])
    text += "\n\n### Recursive pathway search on 3000 test pathways\n\n" + markdown(
        ["model", "path@1", "within 10", "within 20", "expansions per pathway", "below a broken step",
         "evaluations per expansion", "ms per expansion", "GPU"], lines)
    save_markdown(NAME, "tables.md", text)
    print(text)


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        save_results(NAME, timing(), f"{TIMING}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    waiting = queued()
    run = run_name(KEY)
    trained = ""
    if not (ROOT / "outputs" / "runs" / run / "checkpoints" / "best.ckpt").exists() and f"{run}_train" not in waiting:
        trained = submit_multi_gpu(f"{run}_train", f"python train.py {model_overrides(KEY)} model_name={run} seed=0",
                                   AFM_CONFIG.devices)
    for key in ROWS:
        after = "" if key == "afm" else trained
        for seed in EVAL_SEEDS[key]:
            job = f"{NAME}_{key}_e{seed}"
            if not metrics_path(key, seed).exists() and job not in waiting:
                print(f"Submitted {job} as job {submit(job, EVAL, MEM, evaluation(key, seed), gres=GPU, after=after)}")
        for part in jobs(key) * (key != "afm"):
            job = f"{SEARCH_NAME}_{part}"
            if not (output_dir(SEARCH_NAME) / f"{part}.pkl").exists() and job not in waiting:
                command = f"python -m scripts.{SEARCH_NAME} {RUN_FLAG} {part}\n"
                print(f"Submitted {job} as job {submit(job, SEARCH, ANALYSIS_MEM, command, gres=GPU, after=after)}")
    job = f"{NAME}_{TIMING}"
    if not (output_dir(NAME) / f"{TIMING}.pkl").exists() and job not in waiting:
        command = f"python -m scripts.{NAME} {RUN_FLAG} {TIMING}\n"
        print(f"Submitted {job} as job {submit(job, TIMED, ANALYSIS_MEM, command, gres=GPU, after=trained)}")


if __name__ == "__main__":
    main()
