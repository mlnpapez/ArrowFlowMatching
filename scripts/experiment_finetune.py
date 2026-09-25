"""Fine-tuning the four arrow-reading models on curated training steps.

The chemist-arrow experiment (I1) compares the models' own arrows with the
arrows PMechDB and RMechDB curators drew.  The curated steps are under 1% of the
training split, so a model sees them rarely.  Fine-tuning shows how much of the
gap to the curators is this rarity.  Each model whose own process gives arrows
(ELECTRO, Continuous FlowER, Discrete FlowER and Arrow Flow Matching) continues
from its nano checkpoint on two step sets (:data:`scripts.utils.FINETUNE_TAGS`):
the curated PMechDB steps alone, and the curated steps of both databases.  One
recipe serves all eight runs, with the learning rate chosen per run from
:data:`RATES`, since the four models were trained at different rates.  A seeded
tenth of each step set, in whole mechanisms, is held out, and the checkpoint
and the rate with the best top-1 accuracy on all of it are kept, so no test
step is used.  The fine-tuned runs are dumped like the
others (``experiment_dump``) and enter the chemist-arrow experiments beside the
runs they started from.

The report lists the top-1 accuracy of each run on the random part of the
analysis subset (what fine-tuning costs elsewhere) and on each tagged part (what
it gains).

Run from the repository root::

    python -m scripts.experiment_finetune                    # fine-tune, dump and report all eight runs
    python -m scripts.experiment_finetune afm --after 123    # one model, once job 123 has ended
    python -m scripts.experiment_finetune --select afm polar  # keep the best rate of one run
    python -m scripts.experiment_finetune --report-only      # the table

Outputs in ``outputs/experiment_finetune``: ``finetune_accuracy``.
"""
import sys

import numpy as np
import torch

from scripts.utils import (
    AFTER_FLAG, ANALYSIS_CPU, ANALYSIS_GPU, ANALYSIS_MEM, ANALYSIS_SIZE, FINETUNE_MODELS, FINETUNE_TAGS, GPU,
    NATIVE_RUNS, NATIVE_SOURCES, PLACES_NOTE, REPORT_ONLY_FLAG, ROOT, SIZES, bootstrap, colored, finetuned, group_rule,
    interval, load_dump, load_results, load_truth, output_dir, places, random_part, save_figure, save_results, submit,
    table_label,
)

NAME = "experiment_finetune"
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
#: The parts of the analysis subset the report scores, as ``(label, test)``.
PARTS = (("random part", random_part),) + tuple(
    (rf"\texttt{{{tag}}}", lambda step, tag=tag: step[2] == tag) for tag in ("PM", "RS", "RC"))


def trial(model: str, variant: str, rate: float) -> str:
    """The run directory of ``model`` fine-tuned on the step set ``variant`` at learning rate ``rate``."""
    return f"{finetuned(f'{model}_{ANALYSIS_SIZE}', variant)}_lr{rate:g}"


def command(model: str, variant: str, rate: float) -> str:
    """The command that fine-tunes ``model`` on the step set ``variant`` at learning rate ``rate``."""
    run = f"{model}_{ANALYSIS_SIZE}"
    return (f"python train.py model={model} model_name={trial(model, variant, rate)} "
            f"{' '.join(SIZES[model][ANALYSIS_SIZE])} +finetune_from=outputs/runs/{run}/checkpoints/best.ckpt "
            f"+data.tags={FINETUNE_TAGS[variant]} ++model.lr={rate:g} {' '.join(RECIPE)}\n")


def best_score(run: str) -> float:
    """The held-out top-1 accuracy of the checkpoint a run kept."""
    checkpoint = torch.load(ROOT / "outputs" / "runs" / run / "checkpoints" / "best.ckpt", map_location="cpu",
                            weights_only=False)
    return next(float(v["best_model_score"]) for k, v in checkpoint["callbacks"].items()
                if k.startswith("ModelCheckpoint"))


def select(model: str, variant: str) -> None:
    """Link the run of the best learning rate under the fine-tuned key the experiments read, and record it."""
    scores = {rate: best_score(trial(model, variant, rate)) for rate in RATES}
    rate = max(scores, key=scores.get)
    link = ROOT / "outputs" / "runs" / finetuned(f"{model}_{ANALYSIS_SIZE}", variant)
    link.unlink(missing_ok=True)
    link.symlink_to(trial(model, variant, rate))
    save_results(NAME, {"scores": scores, "rate": rate}, f"{finetuned(model, variant)}.pkl")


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
    rates = {n: "--" if n in NATIVE_SOURCES else f"{load_results(NAME, f'{n}.pkl')['rate']:.0e}" for n in names}
    rows = " ".join(
        f"{table_label(n)} & {rates[n]} & "
        + " & ".join(colored(interval(stats[n][k]), ranks[k][r]) for k in range(len(PARTS)))
        + r" \\" + group_rule(names, r)
        for r, n in enumerate(names)
    )
    header = " & ".join(f"{label} ({len(c):,})" for (label, _), c in zip(PARTS, columns))
    body = (r"\begin{tabular}{@{}lc" + "c" * len(PARTS) + r"@{}}\toprule model & rate & " + header
            + r" \\ \midrule " + rows + r"\bottomrule\end{tabular}")
    caption = (
        r"Top-1 accuracy of the four models whose mechanism gives arrows, each as trained and fine-tuned on "
        r"curated training steps, either the PMechDB steps alone (\texttt{PM}) or the PMechDB and RMechDB steps "
        r"(\texttt{PM}, \texttt{RS}, \texttt{RC}), under the protocol of the paper's table, with 95\% bootstrap "
        r"intervals. The random part of the analysis subset shows what fine-tuning costs on the rest of the test "
        r"split, and the tagged parts show what it gains on the curated steps. All runs were fine-tuned with one "
        r"recipe, and the top-1 accuracy on a held-out tenth of the step set, in whole mechanisms, chose the "
        r"checkpoint and the learning rate (\emph{rate}). " + PLACES_NOTE
    )
    save_figure(output_dir(NAME) / "finetune_accuracy", body, caption, "16cm")


def main() -> None:
    args = sys.argv[1:]
    if REPORT_ONLY_FLAG in args:
        report()
        return
    if SELECT_FLAG in args:
        select(*args[args.index(SELECT_FLAG) + 1:][:2])
        return
    after = args[args.index(AFTER_FLAG) + 1] if AFTER_FLAG in args else ""
    models = [m for m in args if m in FINETUNE_MODELS] or list(FINETUNE_MODELS)
    dumps = []
    for model in models:
        for variant in FINETUNE_TAGS:
            key = finetuned(model, variant)
            trials = [submit(f"{NAME}_{key}_lr{rate:g}", ANALYSIS_GPU, ANALYSIS_MEM, command(model, variant, rate),
                             gres=GPU, after=after, kind="afterany") for rate in RATES]
            chosen = submit(f"{NAME}_{key}_select", ANALYSIS_CPU, ANALYSIS_MEM,
                            f"python -m scripts.{NAME} {SELECT_FLAG} {model} {variant}\n", after=":".join(trials))
            dumps.append(submit(f"experiment_dump_{key}", ANALYSIS_GPU, ANALYSIS_MEM,
                                f"python -m scripts.experiment_dump --run {key}\n", gres=GPU, after=chosen))
            print(f"Submitted the fine-tuning of {key} ({' '.join(trials)}), its selection ({chosen}) "
                  f"and its dump ({dumps[-1]})")
    last = submit(f"{NAME}_report", ANALYSIS_CPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                  after=":".join(dumps), kind="afterany")
    print(f"Submitted the report ({last})")


if __name__ == "__main__":
    main()
