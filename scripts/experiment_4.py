"""Fine-tuning the four arrow-reading models on curated training steps.

Paper outputs
-------------
* Table 18, top-1 step accuracy before and after fine-tuning, on the random and on the curated test steps.

The fine-tuned checkpoints are also the ``yes`` columns of Table 3, which
``experiment_3`` reads.

The chemist-arrow experiment (``experiment_3``) compares the models' own arrows with the
arrows PMechDB and RMechDB curators drew.  The curated steps are under 1% of the
training split, so a model sees them rarely.  Fine-tuning shows how much of the
gap to the curators is this rarity.  Each model whose own process gives arrows
(ELECTRO, Continuous FlowER, Discrete FlowER and Arrow Flow Matching) continues
from its nano checkpoint in four runs (:data:`scripts.utils.FINETUNE_SETS`): on
the curated PMechDB steps alone or on the curated steps of both databases, each
with and without replay of untagged training steps, which keeps the original
task in view.  One recipe serves all runs, with the learning rate chosen per run
from :data:`RATES`, since the four models were trained at different rates.  A
seeded tenth of the curated steps, in whole mechanisms, is held out, and the
checkpoint and the rate with the best top-1 accuracy on all of it are kept, so
no test step is used.  The fine-tuned runs are dumped like the others
(``dump``) and enter the chemist-arrow experiments beside the runs
they started from.

The report lists the top-1 accuracy of each run on the random part of the
analysis subset (what fine-tuning costs elsewhere) and on each tagged part (what
it gains), and draws the trade-off between the two.

Run from the repository root::

    python -m scripts.experiment_4                          # fine-tune, dump and report every run
    python -m scripts.experiment_4 polar_replay --after 1   # some runs, once job 1 has ended
    python -m scripts.experiment_4 curated_replay s1 s2      # those runs with seeds 1 and 2
    python -m scripts.experiment_4 --select afm_finetuned_polar  # keep the best rate of one run
    python -m scripts.experiment_4 --report-only            # the table

Outputs in ``outputs/experiment_4``: ``finetune_accuracy``.
"""
import re
import sys

import numpy as np
import torch

from scripts.utils import (
    AFTER_FLAG, ANALYSIS_CPU, ANALYSIS_GPU, ANALYSIS_MEM, FINETUNE_MODELS, FINETUNE_SETS, FINETUNED, GPU,
    NATIVE_RUNS, PLACES_NOTE, REPLAY, REPORT_ONLY_FLAG, ROOT, base_model, bootstrap, colored, finetuned, group_rule,
    interval, load_dump, load_truth, model_overrides, output_dir, places, random_part, run_name, save_figure,
    save_results, seeded, split_seed, submit, table_label,
)

NAME = "experiment_4"
#: The learning rates tried for every run, the one with the best held-out top-1 kept.
RATES = (1.0e-4,)
#: The flag that keeps the best rate of one run.
SELECT_FLAG = "--select"
#: One recipe for all runs: a warmup and cosine decay over enough epochs for a
#: few thousand updates, and a single-GPU batch.  The checkpoint and the early
#: stop follow the top-1 accuracy on the whole held-out part (the loss, with its
#: random time or prefix, is too noisy to choose by), so the probe decodes every
#: validation batch.
RECIPE = ("++model.warmup_steps=200", "++model.max_epochs=30", "++model.patience=8",
          "++model.devices=1", "++model.batch_size=96", "++model.monitor=val_top1", "++model.monitor_mode=max",
          "++model.val_predict_batches=1000")
#: The source tags of the curated steps.
CURATED_TAGS = ("PM", "RS", "RC")
#: The parts of the analysis subset the report scores, as ``(label, test)``.
PARTS = (("random part", random_part),) + tuple(
    (rf"\texttt{{{tag}}}", lambda step, tag=tag: step[2] == tag) for tag in CURATED_TAGS) + (
    ("curated", lambda step: step[2] in CURATED_TAGS),)


def trial(key: str, rate: float) -> str:
    """The run directory of the fine-tuning ``key`` at learning rate ``rate``."""
    return f"{run_name(key)}_lr{rate:g}"


def command(key: str, rate: float) -> str:
    """The command of the fine-tuning ``key`` at learning rate ``rate``, its seed choosing the held-out and replayed steps."""
    model = base_model(key)
    unseeded, seed = split_seed(key)
    tags, replay = FINETUNE_SETS[unseeded.removeprefix(f"{model}{FINETUNED}_")]
    return (f"python train.py {model_overrides(model)} model_name={trial(key, rate)} seed={seed} "
            f"+finetune_from=outputs/runs/{run_name(model)}/checkpoints/best.ckpt "
            f"+data.tags={tags} +data.replay={replay} ++model.lr={rate:g} {' '.join(RECIPE)}\n")


def best_score(run: str) -> float:
    """The held-out top-1 accuracy of the checkpoint a run kept."""
    checkpoint = torch.load(ROOT / "outputs" / "runs" / run / "checkpoints" / "best.ckpt", map_location="cpu",
                            weights_only=False)
    return next(float(v["best_model_score"]) for k, v in checkpoint["callbacks"].items()
                if k.startswith("ModelCheckpoint"))


def select(key: str) -> None:
    """Link the run of the best learning rate under the fine-tuned key the experiments read, and record it."""
    scores = {rate: best_score(trial(key, rate)) for rate in RATES}
    rate = max(scores, key=scores.get)
    link = ROOT / "outputs" / "runs" / run_name(key)
    link.unlink(missing_ok=True)
    link.symlink_to(trial(key, rate))
    save_results(NAME, {"scores": scores, "rate": rate}, f"{key}.pkl")


def report() -> None:
    """Top-1 accuracy of every model before and after each fine-tuning, per part of the analysis subset."""
    truth = load_truth()
    steps, product = truth["steps"], truth["product"]
    names = list(NATIVE_RUNS)
    columns = [[i for i, s in enumerate(steps) if test(s)] for _, test in PARTS]
    stats = {}
    for name in names:
        records = load_dump(name)
        hits = np.array([bool(r["ranked"]) and r["ranked"][0] == g for r, g in zip(records, product)])
        stats[name] = [bootstrap(hits[c]) for c in columns]
    ranks = [places([stats[n][k][0] for n in names]) for k in range(len(PARTS))]
    rows = " ".join(
        f"{table_label(n)} & "
        + " & ".join(colored(interval(stats[n][k]), ranks[k][r]) for k in range(len(PARTS)))
        + r" \\" + group_rule(names, r)
        for r, n in enumerate(names)
    )
    header = " & ".join(f"{label} ({len(c):,})" for (label, _), c in zip(PARTS, columns))
    body = (r"\begin{tabular}{@{}l" + "c" * len(PARTS) + r"@{}}\toprule model & " + header
            + r" \\ \midrule " + rows + r"\bottomrule\end{tabular}")
    caption = (
        r"Top-1 accuracy of the four models whose mechanism gives arrows, each as trained and fine-tuned on "
        r"curated training steps, either the PMechDB steps alone (\texttt{PM}) or the PMechDB and RMechDB steps "
        r"(\texttt{PM}, \texttt{RS}, \texttt{RC}), each with and without replay of "
        rf"{REPLAY:,} untagged training steps, "
        r"under the protocol of the paper's table, with 95\% bootstrap intervals. The random part of the analysis "
        r"subset shows what fine-tuning costs on the rest of the test split, and the tagged parts, alone and "
        r"together (\emph{curated}), show what it gains on the curated steps. All runs were fine-tuned with one "
        r"recipe, and the top-1 accuracy on a held-out tenth of the step set, in whole mechanisms, chose the "
        r"checkpoint. " + PLACES_NOTE
    )
    save_figure(output_dir(NAME) / "finetune_accuracy", body, caption, "16cm")


def main() -> None:
    args = sys.argv[1:]
    if REPORT_ONLY_FLAG in args:
        report()
        return
    if SELECT_FLAG in args:
        select(args[args.index(SELECT_FLAG) + 1])
        return
    after = args[args.index(AFTER_FLAG) + 1] if AFTER_FLAG in args else ""
    models = [m for m in args if m.startswith(FINETUNE_MODELS)] or list(FINETUNE_MODELS)
    variants = [v for v in args if v in FINETUNE_SETS] or list(FINETUNE_SETS)
    seeds = [int(a[1:]) for a in args if re.fullmatch(r"s\d+", a)] or [0]
    dumps = []
    for key in (seeded(finetuned(m, v), s) for m in models for v in variants for s in seeds):
        trials = [submit(f"{NAME}_{key}_lr{rate:g}", ANALYSIS_GPU, ANALYSIS_MEM, command(key, rate), gres=GPU,
                         after=after, kind="afterany") for rate in RATES]
        chosen = submit(f"{NAME}_{key}_select", ANALYSIS_CPU, ANALYSIS_MEM,
                        f"python -m scripts.{NAME} {SELECT_FLAG} {key}\n", after=":".join(trials))
        dumps.append(submit(f"dump_{key}", ANALYSIS_GPU, ANALYSIS_MEM,
                            f"python -m scripts.dump --run {key}\n", gres=GPU, after=chosen))
        print(f"Submitted the fine-tuning of {key} ({' '.join(trials)}), its selection ({chosen}) "
              f"and its dump ({dumps[-1]})")
    last = submit(f"{NAME}_report", ANALYSIS_CPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                  after=":".join(dumps), kind="afterany")
    print(f"Submitted the report ({last})")


if __name__ == "__main__":
    main()
