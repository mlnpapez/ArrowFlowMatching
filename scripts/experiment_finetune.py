"""Fine-tuning the three flow models on the curated PMechDB training steps.

The chemist-arrow experiments (I4, I6, I9) compare predicted arrows with the
arrows PMechDB and RMechDB curators drew.  The curated PMechDB steps are 0.6% of
the training split, so a model sees them rarely.  Fine-tuning shows how much of
the gap to the curators is this rarity: each flow model (Continuous FlowER,
Discrete FlowER and Arrow Flow Matching) continues from its nano checkpoint on the
``PM`` training steps alone, with one recipe for all three.  A seeded tenth of
those steps is held out for model selection, so no test step is used.  The
fine-tuned runs are dumped like the others (``experiment_dump``) and enter the
chemist-arrow experiments as rows of their own.

The report lists the top-1 accuracy of each model before and after fine-tuning
on the random part of the analysis subset (what fine-tuning costs elsewhere) and
on each tagged part (what it gains).

Run from the repository root::

    python -m scripts.experiment_finetune                    # fine-tune, dump and report all three
    python -m scripts.experiment_finetune afm --after 123    # one model, once job 123 has ended
    python -m scripts.experiment_finetune --report-only      # the table

Outputs in ``outputs/experiment_finetune``: ``finetune_accuracy``.
"""
import sys

import numpy as np

from scripts.utils import (
    AFTER_FLAG, ANALYSIS_CPU, ANALYSIS_GPU, ANALYSIS_MEM, ANALYSIS_SIZE, DISPLAY_NAMES, FINETUNE_MODELS,
    FINETUNED, GPU, REPORT_ONLY_FLAG, SIZES, bootstrap, colored, interval, load_dump, load_truth, output_dir,
    places, random_part, save_figure, submit,
)

NAME = "experiment_finetune"
#: The source tag fine-tuned on.
TAGS = "[PM]"
#: One recipe for the three models: a low constant-after-warmup rate, few epochs,
#: early stopping on the held-out curated steps, and the single-GPU batch all
#: three were trained with.
RECIPE = ("++model.lr=1.0e-4", "++model.warmup_steps=100", "++model.max_epochs=20", "++model.patience=5",
          "++model.devices=1", "++model.batch_size=96", "++model.min_lr_ratio=1.0")
#: The parts of the analysis subset the report scores, as ``(label, test)``.
PARTS = (("random part", random_part),) + tuple(
    (rf"\texttt{{{tag}}}", lambda step, tag=tag: step[2] == tag) for tag in ("PM", "RS", "RC"))


def command(model: str) -> str:
    """The fine-tuning command of one model."""
    run = f"{model}_{ANALYSIS_SIZE}"
    return (f"python train.py model={model} model_name={run}{FINETUNED} {' '.join(SIZES[model][ANALYSIS_SIZE])} "
            f"+finetune_from=outputs/runs/{run}/checkpoints/best.ckpt +data.tags={TAGS} {' '.join(RECIPE)}\n")


def report() -> None:
    """Top-1 accuracy before and after fine-tuning, on the random part and on each tagged part."""
    truth = load_truth()
    steps, product = truth["steps"], truth["product"]
    names = [m + suffix for m in FINETUNE_MODELS for suffix in ("", FINETUNED)]
    columns = [[i for i, s in enumerate(steps) if test(s)] for _, test in PARTS]
    stats = {}
    for name in names:
        records = load_dump(name)
        hits = np.array([bool(r["ranked"]) and r["ranked"][0] == g for r, g in zip(records, product)])
        stats[name] = [bootstrap(hits[c]) for c in columns]
    ranks = [places([stats[n][k][0] for n in names]) for k in range(len(PARTS))]
    rows = " ".join(
        f"{DISPLAY_NAMES[n.removesuffix(FINETUNED)]}{', fine-tuned' if n.endswith(FINETUNED) else ''} & "
        + " & ".join(colored(interval(stats[n][k]), ranks[k][r]) for k in range(len(PARTS))) + r" \\"
        + (r" \midrule" if n.endswith(FINETUNED) and n != names[-1] else "")
        for r, n in enumerate(names)
    )
    header = " & ".join(f"{label} ({len(c):,})" for (label, _), c in zip(PARTS, columns))
    body = (r"\begin{tabular}{@{}l" + "c" * len(PARTS) + r"@{}}\toprule model & " + header + r" \\ \midrule "
            + rows + r"\bottomrule\end{tabular}")
    caption = (
        r"Top-1 accuracy of the three flow models before and after fine-tuning on the curated PMechDB training "
        r"steps (tag \texttt{PM}), under the protocol of the paper's table, with 95\% bootstrap intervals. The "
        r"random part of the analysis subset shows what fine-tuning costs on the rest of the test split, and "
        r"the tagged parts show what it gains on the curated steps (\texttt{PM}) and on the RMechDB steps "
        r"(\texttt{RS}, \texttt{RC}), which were not fine-tuned on. All three models were fine-tuned with one "
        r"recipe, and a held-out tenth of the \texttt{PM} training steps chose the checkpoint. The first three "
        r"places of each column are coloured as in the paper's table."
    )
    save_figure(output_dir(NAME) / "finetune_accuracy", body, "Fine-tuning on curated steps", caption, "16cm")


def main() -> None:
    args = sys.argv[1:]
    if REPORT_ONLY_FLAG in args:
        report()
        return
    after = args[args.index(AFTER_FLAG) + 1] if AFTER_FLAG in args else ""
    models = [m for m in args if m in FINETUNE_MODELS] or list(FINETUNE_MODELS)
    dumps = []
    for model in models:
        trained = submit(f"{NAME}_{model}", ANALYSIS_GPU, ANALYSIS_MEM, command(model), gres=GPU, after=after,
                         kind="afterany")
        dumps.append(submit(f"experiment_dump_{model}{FINETUNED}", ANALYSIS_GPU, ANALYSIS_MEM,
                            f"python -m scripts.experiment_dump --run {model}{FINETUNED}\n", gres=GPU, after=trained))
        print(f"Submitted the fine-tuning of {model} ({trained}) and its dump ({dumps[-1]})")
    last = submit(f"{NAME}_report", ANALYSIS_CPU, ANALYSIS_MEM, f"python -m scripts.{NAME} {REPORT_ONLY_FLAG}\n",
                  after=":".join(dumps), kind="afterany")
    print(f"Submitted the report ({last})")


if __name__ == "__main__":
    main()
