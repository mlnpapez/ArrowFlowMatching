"""The filter, the cost of a candidate, and where the entrywise head leaves the sheet.

Paper outputs
-------------
* Table 19, the filter in distribution.
* Table 20, the two models at equal evaluations per step.
* Table 25, one training order against random orders.
* Table 30, the chains of Discrete FlowER grouped by the probability its last head gives the matrix it
  emits.
* Table 35, the filter under the shifts and on longer steps.
* The ``evaluations per step`` and ``time per step`` columns of Table 2, from the timing jobs.

Three questions share one set of samples.

1. Does Discrete FlowER, or Continuous FlowER, with its candidates filtered for
   validity and conservation, match Arrow Flow Matching?  Each FlowER model draws
   :data:`POOL` independent chains per step.  The first :data:`BUDGET` of them are
   the protocol of Table 2.  *Filtered* keeps those of them that are valid and keep the
   reactant's electron, heavy-atom and proton counts.  *Resampled* keeps drawing
   from the pool until :data:`BUDGET` chains pass, which is rejection sampling with
   a cap of :data:`POOL` draws, and records how many draws it took.  Every variant
   ranks its candidates by frequency, as the paper does.
2. What does a candidate cost, and which model is better at equal compute?
   Discrete FlowER is also run with :data:`SWEEP` Euler updates.  A *matched* job
   gives Discrete FlowER, on every step, the backbone evaluations Arrow Flow
   Matching spent on that step, as many chains of :data:`MATCHED_STEPS` Euler
   updates as they pay for.  It keeps the chains that pass the filter and ranks
   their products by frequency.  One timing job per condition runs every decoder of that
   condition on its first :data:`TIMING_STEPS` steps, on an H200, at a batch of
   :data:`TIMING_BATCH` steps, after a warm-up pass.  It records the wall-clock time
   of the generation, the states the network evaluated, the rounds of the backbone
   it ran one after another, and the time the filter's check takes per candidate.
3. Theorem 1 of the paper says that an entrywise head leaves the conservation sheet only where
   it spreads its mass.  Every chain of Discrete FlowER is binned by the
   probability its last head gives to the emitted candidate, and the share of
   chains that break conservation is read per bin.

The conditions are those of Table 4: the random part of the
analysis subset for the checkpoints trained on all data, the held-out part of
the move-signature split for the checkpoints trained without those signatures
and fine-tuned on ten examples of each, and its seen part for the checkpoints
trained on 1% of the data.  A fifth condition, :data:`LENGTH`, holds the test
steps longer than any training step, for the pair retrained on the short steps
(``extra_runs``).  The keys of :data:`ORDERS` are Arrow Flow Matching
trained with a random admissible ordering (``extra_runs``), one per seed.

Run from the repository root::

    python -m scripts.experiment_9                 # every missing job, then the report
    python -m scripts.experiment_9 --run afm_g8    # one job (inside a job)
    python -m scripts.experiment_9 --report-only   # the tables

Outputs in ``outputs/experiment_9``: one pickle per job and ``tables.md``.
"""
import math
import sys
import time

import numpy as np
import torch

from arrow_flow_matching.ranking import Score, rank_candidates
from arrow_flow_matching.recon import canonicalize
from models.recon import MappedCandidates
from scripts.experiment_5 import AFM_CONFIG, FAST_ANY
from scripts.utils import (
    ANALYSIS_MEM, BUDGET, DISPLAY_NAMES, GPU, PAPER_PROTOCOL, REPORT_ONLY_FLAG, RUN_FLAG, TABLE_MODELS, TIMED,
    autocast, batches, candidate_flags, count_rows, family, lewis_table, load_model, load_results, load_truth,
    markdown, output_dir, pmap, queued, random_part, save_markdown, save_results, submit,
)

NAME = "experiment_9"
#: Chains each FlowER model draws per step, the cap of the resampled variant.
POOL = 30
#: Euler updates of Discrete FlowER besides the paper's ten.
SWEEP = (1, 2, 3, 5, 20)
#: Suffix of a job that runs Discrete FlowER with another number of Euler updates.
EULER = "_euler"
#: Suffix of Arrow Flow Matching decoded with its table restricted to the Lewis rules.
LEWIS = "_lewis"
#: Suffix of a job that draws, on every step, the chains that Arrow Flow Matching's evaluations pay for.
MATCHED = "_matched"
#: Euler updates of the matched jobs, in every condition.
MATCHED_STEPS = (2, 3, 5, 10)
#: Steps of a timing job, the first of its condition, and the steps per batch of every timed decoder.
TIMING_STEPS = 2000
TIMING_BATCH = 32
TIMING = "timing"
#: Suffix of the checkpoints trained on the short steps (``extra_runs``), and that experiment.
LENGTH = "_len"
#: Suffix of a job of Arrow Flow Matching that decodes by beam search and ranks its products by marginal probability.
BEAM = "_beam"
BEAM_PROTOCOL = ("model.decode=beam", "model.ranking=marginal")
LENGTH_EXPERIMENT = "extra_runs"
#: The jobs per condition, each a checkpoint key, and the condition's label.
CONDITIONS = {
    "": "all data",
    "_g8": "unseen combination",
    "_g8_k1": "one example",
    "_g8_k10": "ten examples",
    "_g8_k100": "100 examples",
    "_g4_1": "1% of the data",
    LENGTH: "longer steps",
}
FAMILIES = ("afm", "flower_discrete", "flower")
#: The models with a checkpoint of each condition; Continuous FlowER is not retrained on the short steps.
MODELS_OF = {**{c: FAMILIES for c in CONDITIONS}, LENGTH: FAMILIES[:2]}
#: Arrow Flow Matching trained with a random admissible ordering, one key per training seed.
ORDERS = ("afm_order", "afm_order1", "afm_order2")
JOBS = ([f"{m}{c}" for c in CONDITIONS for m in MODELS_OF[c]] + [f"flower_discrete{EULER}{s}" for s in SWEEP]
        + [f"afm{LEWIS}"] + [f"flower_discrete{c}{EULER}{s}{MATCHED}" for c in CONDITIONS for s in MATCHED_STEPS]
        + [f"afm{c}{BEAM}" for c in CONDITIONS])
#: The bins of the probability the last head gives the emitted candidate.
BINS = (0.0, 0.5, 0.9, 0.99, 1.0 + 1e-9)


def parse(key: str) -> tuple[str, tuple[str, ...]]:
    """The checkpoint key of a job and its decoding overrides."""
    model, _, steps = key.removesuffix(LEWIS).removesuffix(MATCHED).removesuffix(BEAM).partition(EULER)
    return model, (f"model.flow_steps={steps}",) * bool(steps)


def protocol(key: str) -> tuple[str, ...]:
    """The decoding and ranking overrides of a job: beam search for a key ending in :data:`BEAM`, else the paper's."""
    return BEAM_PROTOCOL if key.endswith(BEAM) else PAPER_PROTOCOL


def condition(key: str) -> str:
    """The condition suffix of a job's checkpoint key."""
    return next(c for c in sorted(CONDITIONS, key=len, reverse=True) if parse(key)[0].endswith(c))


def steps_of(key: str) -> tuple[list, list[str]]:
    """The steps a job predicts and the canonical recorded product of each."""
    suffix = condition(key)
    if not suffix:
        truth = load_truth()
        index = [i for i, s in enumerate(truth["steps"]) if random_part(s)]
        return [truth["steps"][i] for i in index], [truth["product"][i] for i in index]
    if suffix == LENGTH:
        split = load_results(LENGTH_EXPERIMENT, "split.pkl")
        return split["test"], split["product"]
    split = load_results("experiment_5", "split.pkl")
    seen = len(split["parts"]["seen"])
    part = slice(0, seen) if suffix == "_g4_1" else slice(seen, None)
    return split["test"][part], split["product"][part]


def evaluations(result: dict) -> np.ndarray:
    """Backbone evaluations an Arrow Flow Matching job spends on each step, one per move and one per stop."""
    return np.array([sum(min(k, AFM_CONFIG.max_moves) for k in l) for l in result["length"]])


def chains_of(key: str) -> np.ndarray:
    """Chains a job draws on each step: the budget for Arrow Flow Matching, the pool for a FlowER model, and
    for a matched job the chains that Arrow Flow Matching's evaluations on the step pay for."""
    if key.endswith(MATCHED):
        return evaluations(load_results(NAME, f"afm{condition(key)}.pkl")) // updates(key)
    return np.full(len(steps_of(key)[0]), BUDGET if family(parse(key)[0]) == "afm" else POOL)


@torch.no_grad()
def generate(key: str) -> dict:
    """Draw every chain of one job and check its candidate as the paper's metrics do."""
    model, overrides = parse(key)
    network, collate, cfg = load_model(model, overrides=(*protocol(key), *overrides))
    if key.endswith(LEWIS):
        network.table = torch.as_tensor(lewis_table(), device=network.table.device)
    steps, products = steps_of(key)
    chains = chains_of(key)
    candidates = [[] for _ in steps]
    with autocast():
        for group, batch in batches(steps, collate, cfg.model.get("eval_batch_size", cfg.eval_batch_size)):
            for i, found in zip(group, network.mapped_candidates(batch, int(chains[group].max()))):
                candidates[i] = found[:chains[i]]
            print(f"{key}: {sum(bool(c) for c in candidates)}/{len(steps)}", flush=True)
    canonical = canonicalize([[m for m, _ in c] for c in candidates])
    return {
        "product": products, "canonical": canonical,
        "flags": pmap(candidate_flags, [(s[0], c) for s, c in zip(steps, canonical)], 16),
        "logp": [[s.logp for _, s in c] for c in candidates],
        "length": [[s.length for _, s in c] for c in candidates],
    }


#: The run each row of Table 2 reports where its key names another, the Reactron of the
#: published arrow model at the smallest width.
TABLE_RUNS = {"reactron": "reactron_faithful"}


def timed_keys(suffix: str) -> list[str]:
    """The decoders a timing job of one condition runs."""
    sweep = [f"flower_discrete{suffix}{EULER}{s}" for s in sorted({*MATCHED_STEPS, *SWEEP * (not suffix)} - {10})]
    return [f"{m}{suffix}" for m in MODELS_OF[suffix]] + sweep + list(ORDERS) * (not suffix)


@torch.no_grad()
def clock(key: str, steps: list, sizes: tuple[int, ...]) -> tuple[dict[int, dict], list]:
    """Time, evaluations and rounds of one decoder at every batch size of ``sizes``, each after a warm-up pass.

    Returns
    -------
    tuple
        Per batch size, ``ms``, ``rows`` and ``calls`` per step and ``batches``, and the
        candidates of the last pass.
    """
    model, overrides = parse(key)
    network, collate, _ = load_model(model, overrides=(*protocol(key), *overrides))
    counter = count_rows(network, model)
    generate = network.mapped_candidates if isinstance(network, MappedCandidates) else network.predict
    out = {}
    with autocast():
        for size in sizes:
            for _ in range(2):
                counter[:], seconds, found = [0, 0], 0.0, [[] for _ in steps]
                for group, batch in batches(steps, collate, size):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    candidates = generate(batch, BUDGET)
                    torch.cuda.synchronize()
                    seconds += time.perf_counter() - start
                    for i, c in zip(group, candidates):
                        found[i] = c
            out[size] = {"ms": 1000 * seconds / len(steps), "rows": counter[0] / len(steps),
                         "calls": counter[1] / len(steps), "batches": math.ceil(len(steps) / size)}
            print(key, size, out[size], flush=True)
    return out, found


def timing(suffix: str) -> dict:
    """Wall-clock time, network evaluations and rounds per step of every decoder of a condition, as :func:`clock_all`."""
    steps = steps_of(f"afm{suffix}")[0][:TIMING_STEPS]
    return clock_all(steps, timed_keys(suffix))


def clock_all(steps: list, keys: list[str]) -> dict:
    """Time, evaluations and rounds per step of every decoder of ``keys``, as :func:`clock`, at :data:`TIMING_BATCH`.

    The time of the filter's check per candidate is measured on the candidates of
    Discrete FlowER, in one process.
    """
    out = {"gpu": torch.cuda.get_device_name(), "decoders": {}}
    for key in keys:
        times, found = clock(TABLE_RUNS.get(key, key), steps, (TIMING_BATCH,))
        out["decoders"][key] = times[TIMING_BATCH]
        model, overrides = parse(key)
        if family(model) == "flower_discrete" and not overrides:
            start = time.perf_counter()
            for step, group in zip(steps, found):
                candidate_flags((step[0], [m for m, _ in group]))
            out["check_ms"] = 1000 * (time.perf_counter() - start) / (len(steps) * BUDGET)
    return out


def beam_timing(suffix: str) -> dict:
    """Wall-clock time and network evaluations per step of Arrow Flow Matching sampling and beam search, as :func:`timing`."""
    steps = steps_of(f"afm{suffix}")[0][:TIMING_STEPS]
    return {"gpu": torch.cuda.get_device_name(),
            "decoders": {key: clock(key, steps, (TIMING_BATCH,))[0][TIMING_BATCH] for key in (f"afm{suffix}",
                                                                                           f"afm{suffix}{BEAM}")}}


def order_timing(suffix: str) -> dict:
    """Wall-clock time and network evaluations per step of Arrow Flow Matching trained along random orders, as
    :func:`timing`, under a shift."""
    steps = steps_of(f"afm{suffix}")[0][:TIMING_STEPS]
    key = f"{ORDERS[0]}{suffix}"
    return {"gpu": torch.cuda.get_device_name(), "decoders": {key: clock(key, steps, (TIMING_BATCH,))[0][TIMING_BATCH]}}


def table_timing(suffix: str) -> dict:
    """Wall-clock time and network evaluations per step of the models of Table 2 that :func:`timing`
    leaves out, as :func:`timing`."""
    steps = steps_of(f"afm{suffix}")[0][:TIMING_STEPS]
    return clock_all(steps, [m for m in TABLE_MODELS if m not in FAMILIES])


def repeat_timing(_: str) -> dict:
    """One of :data:`REPEATS` timings of every decoder of Table 2 in distribution, as :func:`clock_all`."""
    return clock_all(steps_of("afm")[0][:TIMING_STEPS], [*TABLE_MODELS, *ORDERS])


def updates(key: str) -> int:
    """Network evaluations of one chain of a FlowER job, its Euler or ODE updates; zero for Arrow Flow Matching."""
    model, overrides = parse(key)
    return 0 if family(model) == "afm" else int(overrides[0].split("=")[1]) if overrides else 10


def passes(result: dict, key: str, picked: list[dict]) -> float:
    """Network evaluations per step that the drawn chains need, each chain retired once it has stopped.

    A FlowER chain runs all its updates.  A chain of Arrow Flow Matching needs one
    evaluation per move and one for its stop, and the move budget at most.
    """
    return float(np.mean([p["draws"] * updates(key) for p in picked]) if updates(key)
                 else evaluations(result).mean())


def ranked(names: list[str], logp: list[float], length: list[int], aggregate: str = "frequency") -> list[str]:
    """Distinct products of some chains, ranked by ``aggregate``, frequency as in the paper or the marginal of a beam."""
    items = [(n, n, Score(v, k)) for n, v, k in zip(names, logp, length)]
    return [name for name, _ in rank_candidates(items, aggregate, 0.6)]


def kinds(key: str) -> tuple[str, ...]:
    """The variants of a job: the paper's protocol, the filter and resampling of a pool, or the matched filter."""
    if key.endswith(MATCHED):
        return ("matched",)
    return ("raw",) if family(parse(key)[0]) == "afm" else ("raw", "filtered", "resampled")


def variants(result: dict, key: str) -> dict[str, dict]:
    """Per step, the candidates each variant keeps, the products it ranks and the draws it spent.

    ``raw`` is the paper's protocol, the first :data:`BUDGET` chains.  For a pool,
    ``filtered`` keeps the passing ones among them and ``resampled`` draws until
    :data:`BUDGET` pass or the pool is spent.  ``matched`` keeps every passing chain.
    """
    out = {"raw": [], "filtered": [], "resampled": [], "matched": []}
    aggregate = BEAM_PROTOCOL[1].split("=")[1] if key.endswith(BEAM) else "frequency"
    for names, flags, logp, length in zip(result["canonical"], result["flags"], result["logp"], result["length"]):
        passing = [k for k in range(len(names)) if all(flags[k])]
        accepted = passing[:BUDGET]
        spent = accepted[-1] + 1 if len(accepted) == BUDGET else len(names)
        for variant, kept, draws in (("raw", list(range(min(BUDGET, len(names)))), min(BUDGET, len(names))),
                                     ("filtered", [k for k in passing if k < BUDGET], min(BUDGET, len(names))),
                                     ("resampled", accepted, spent), ("matched", passing, len(names))):
            out[variant].append({"kept": kept, "draws": draws, "full": len(kept) >= BUDGET,
                                 "ranked": ranked([names[k] for k in kept], [logp[k] for k in kept],
                                                  [length[k] for k in kept], aggregate)})
    return {v: out[v] for v in kinds(key)}


def summary(result: dict, picked: list[dict]) -> dict:
    """Top-k, validity, electron conservation, draws and full budgets of one variant."""
    hits = [p["ranked"].index(g) if g in p["ranked"] else math.inf for p, g in zip(picked, result["product"])]
    flags = [result["flags"][i][k] for i, p in enumerate(picked) for k in p["kept"]]
    return {**{f"top{k}": float(np.mean([h < k for h in hits])) for k in (1, 3, 5, 10)},
            "valid": float(np.mean([f[0] for f in flags])), "electron": float(np.mean([f[1] for f in flags])),
            "all": float(np.mean([all(f) for f in flags])),
            "draws": float(np.mean([p["draws"] for p in picked])), "full": float(np.mean([p["full"] for p in picked]))}


def milliseconds(clock: dict, key: str, variant: str, draws: float) -> float:
    """Time per step of a variant: its chains, scaled to the draws it spent, and the filter's check of each draw."""
    found = clock["decoders"].get(key.removesuffix(MATCHED), {"ms": math.nan})["ms"]
    return found if variant == "raw" else found * draws / BUDGET + clock["check_ms"] * draws


def head_bins(result: dict, raw: list[dict]) -> list[dict]:
    """Per bin of the probability the last head gives the emitted candidate: share of chains, broken and invalid.

    The chains are those of the paper's protocol, and the last two rows split them
    into those that gave the top-1 product and the others.
    """
    p = np.exp([result["logp"][i][k] for i, r in enumerate(raw) for k in r["kept"]])
    flags = np.array([result["flags"][i][k] for i, r in enumerate(raw) for k in r["kept"]])
    top = np.array([[result["canonical"][i][k]] == r["ranked"][:1] for i, r in enumerate(raw) for k in r["kept"]])
    groups = [(f"{low:.2f}-{min(high, 1.0):.2f}", (p >= low) & (p < high)) for low, high in zip(BINS[:-1], BINS[1:])]
    return [{"bin": name, "share": float(inside.mean()), "electron": float(1 - flags[inside, 1].mean()),
             "invalid": float(1 - flags[inside, 0].mean())}
            for name, inside in groups + [("top-1 product", top), ("other products", ~top)] if inside.any()]


LABELS = {"afm_lewis": "Arrow Flow Matching, table under the Lewis rules",
          **{key: f"Arrow Flow Matching, random order, seed {seed}" for seed, key in enumerate(ORDERS)},
          "afm": "Arrow Flow Matching", "flower_discrete": "Discrete FlowER", "flower": "Continuous FlowER"}


def label(key: str, variant: str = "raw") -> str:
    """The row label of a job's variant."""
    model, overrides = parse(key)
    name = LABELS.get(key, LABELS.get(model, LABELS[family(model)]))
    steps = "".join(f", S={o.split('=')[1]}" for o in overrides)
    extra = {"raw": "", "filtered": " + filter", "resampled": " + filter + resample",
             "matched": " + filter, at the evaluations of Arrow Flow Matching"}[variant]
    return name + steps + ", beam search" * key.endswith(BEAM) + extra


def f(value: float, digits: int = 4) -> str:
    """A table cell."""
    return "--" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def timing_key(suffix: str) -> str:
    """The key of the timing job of a condition."""
    return f"{TIMING}{suffix}"


#: The job of each kind that times decoders, by the prefix of its key.
BEAM_TIMING = "beamtiming"
#: The timing job of the models of Table 2 besides the flow models, in distribution only.
TABLE_TIMING = "tabletiming"
#: The timing job of Arrow Flow Matching trained along random orders, under the shifts it is trained for.
ORDER_TIMING = "ordertiming"
ORDER_CONDITIONS = ("_g8", "_g8_k10", "_g4_1")
#: The timing jobs of every decoder of Table 2, one per repeat, each key ending in its repeat.
REPEAT_TIMING = "repeattiming"
REPEATS = 10
CLOCKS = {TIMING: timing, BEAM_TIMING: beam_timing, TABLE_TIMING: table_timing,
          ORDER_TIMING: order_timing, REPEAT_TIMING: repeat_timing}


def cost_table(folder) -> str:
    """The evaluations and the time per step of every model of Table 2, over the repeats.

    Each repeat times every decoder of the table on the same steps, one after
    another on one H200, so a row is the mean over :data:`REPEATS` passes with
    their standard deviation.  A model the repeats leave out is read from the
    timing job of the table.

    Parameters
    ----------
    folder : Path
        The experiment's output folder.

    Returns
    -------
    str
        The Markdown table, empty when no timing job has finished.
    """
    clocks = [load_results(NAME, path.name) for path in sorted(folder.glob(f"{REPEAT_TIMING}_*.pkl"))]
    spare = load_results(NAME, f"{TABLE_TIMING}.pkl") if (folder / f"{TABLE_TIMING}.pkl").exists() else {"decoders": {}}
    if not clocks:
        clocks = [spare]
    timed = {key: [clock["decoders"][key] for clock in clocks if key in clock["decoders"]]
             for key in dict.fromkeys(key for clock in clocks for key in clock["decoders"])}
    timed |= {key: [value] for key, value in spare["decoders"].items() if key not in timed}
    rows = [[LABELS.get(key, DISPLAY_NAMES[family(key)]), str(len(values)), f(np.mean([v["rows"] for v in values]), 1),
             f(np.mean([v["ms"] for v in values]), 2), f(np.std([v["ms"] for v in values]), 2)]
            for key, values in timed.items()]
    return (f"\n### The cost columns of Table 2, over the repeats on {clocks[0]['gpu']}\n\n"
            + markdown(["model", "repeats", "evaluations per step", "ms per step", "spread of ms per step"], rows))


def report() -> None:
    """The tables of the three questions, from every job on disk."""
    folder = output_dir(NAME)
    done = {key: load_results(NAME, f"{key}.pkl") for key in [*JOBS, *ORDERS] if (folder / f"{key}.pkl").exists()}
    clocks = {c: load_results(NAME, f"{timing_key(c)}.pkl") for c in CONDITIONS
              if (folder / f"{timing_key(c)}.pkl").exists()}
    text = f"GPUs of the timing jobs: {sorted({c['gpu'] for c in clocks.values()})}.\n"
    for suffix, name in CONDITIONS.items():
        clock = clocks.get(suffix, {"decoders": {}, "check_ms": math.nan})
        # The beam search is timed by a job of its own, whose decoder joins those of the condition.
        beams = folder / f"{BEAM_TIMING}{suffix}.pkl"
        clock["decoders"].update({k: v for k, v in (load_results(NAME, beams.name)["decoders"].items()
                                                    if beams.exists() else ()) if k.endswith(BEAM)})
        rows = []
        for key in [k for k in done if condition(k) == suffix]:
            for variant, picked in variants(done[key], key).items():
                s = summary(done[key], picked)
                rows.append([label(key, variant)] + [f(s[c]) for c in ("top1", "top3", "top5", "top10", "valid",
                                                                         "electron", "all")]
                            + [f(s["draws"], 1), f(s["full"], 3), f(passes(done[key], key, picked), 1),
                               f(milliseconds(clock, key, variant, s["draws"]), 1)])
        text += f"\n### {name}\n\n" + markdown(
            ["model", "top-1", "top-3", "top-5", "top-10", "valid", "electron", "all four", "draws/step",
             "10 accepted", "passes/step", "ms/step"], rows)
        text += "\n" + markdown(["timed decoder", "network rows/step", "ms/step"],
                                [[label(k), f(v["rows"], 1), f(v["ms"], 1)] for k, v in clock["decoders"].items()])
        text += f"\nCheck of one candidate by the filter: {f(clock['check_ms'], 3)} ms.\n"
    text += cost_table(folder)
    for key in [k for k in done if family(k) == "flower_discrete" and not parse(k)[1]]:
        raw = variants(done[key], key)["raw"]
        text += (f"\n### Theorem 1, {CONDITIONS[condition(key)]}: chains of Discrete FlowER by the probability its "
                 f"last head gives the emitted candidate\n\n"
                 + markdown(["p(candidate)", "share of chains", "breaks electrons", "invalid"],
                            [[b["bin"], f(b["share"]), f(b["electron"]), f(b["invalid"])]
                             for b in head_bins(done[key], raw)]))
    save_markdown(NAME, "tables.md", text)
    print(text)


def submit_missing() -> None:
    """Submit every job whose pickle is missing, the timing jobs on an H200 and the rest on any fast GPU.

    The jobs of :data:`LENGTH` wait on their trainings, so ``extra_runs`` submits them.
    """
    folder = output_dir(NAME)
    waiting = queued()
    only = {TABLE_TIMING: ("",), ORDER_TIMING: ORDER_CONDITIONS, REPEAT_TIMING: [f"_{k}" for k in range(REPEATS)]}
    timers = [f"{kind}{c}" for kind in CLOCKS for c in only.get(kind, CONDITIONS)]
    for key in [k for k in [*timers, *JOBS] if condition(k) != LENGTH]:
        if (folder / f"{key}.pkl").exists() or f"{NAME}_{key}" in waiting:
            continue
        queue = TIMED if key in timers else FAST_ANY
        job = submit(f"{NAME}_{key}", queue, ANALYSIS_MEM, f"python -m scripts.{NAME} {RUN_FLAG} {key}\n", gres=GPU)
        print(f"Submitted {key} as job {job}")


def main() -> None:
    flag = sys.argv[1] if len(sys.argv) > 1 else ""
    if flag == RUN_FLAG:
        key = sys.argv[2]
        kind = key.split("_")[0]
        result = CLOCKS[kind](key.removeprefix(kind)) if kind in CLOCKS else generate(key)
        save_results(NAME, result, f"{key}.pkl")
        return
    if flag == REPORT_ONLY_FLAG:
        report()
        return
    submit_missing()


if __name__ == "__main__":
    main()
