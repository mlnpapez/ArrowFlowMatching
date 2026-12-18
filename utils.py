"""Training utilities: seed, Lightning callbacks, evaluation metrics.

The metrics come in two families.  :func:`compute_metrics` scores a single
teacher-forced pass over the split -- step accuracy, the teacher-forced pathway
conjunction, validity and the three conservation checks.  :func:`rollout_accuracy`
scores the recursive rollout FlowER reports as pathway accuracy, which needs the
model in the loop and is measured separately.
"""

from __future__ import annotations

import operator
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from rdkit import Chem

from chem import canonical_match_smiles


def ignore_warnings() -> None:
    """Suppress known noisy deprecation warnings."""
    warnings.filterwarnings("ignore", message=r".*The `srun` command is available.*")
    warnings.filterwarnings("ignore", message=r".*enable_nested_tensor.*")
    warnings.filterwarnings("ignore", message=r".*pkg_resources.*")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_callbacks(monitor: str, patience: int, ckpt_dir: Path, mode: str = "min") -> list:
    """Create standard Lightning callbacks for training.

    Parameters
    ----------
    monitor : str
        Metric name to monitor for early stopping and checkpointing.
    patience : int
        Early stopping patience (epochs without improvement).
    ckpt_dir : Path
        Directory where checkpoints are saved.
    mode : str
        Whether the metric improves downwards ("min", a loss) or upwards ("max", an accuracy).

    Returns
    -------
    list
        ``[RichProgressBar, ModelCheckpoint, EarlyStopping]``
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return [
        TQDMProgressBar(refresh_rate=10000),
        # enable_version_counter=False makes the callback overwrite best.ckpt /
        # last.ckpt every run.  With the default counter a re-run whose directory
        # already held a best.ckpt wrote best-v1.ckpt instead, leaving the *stale*
        # best.ckpt in place — and eval.py always loads the fixed name best.ckpt,
        # so it silently evaluated an earlier run's model (catastrophic once the
        # MechLM vocab changed char->atom level between runs).
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best",
            monitor=monitor,
            mode=mode,
            save_last=True,
            enable_version_counter=False,
        ),
        EarlyStopping(monitor=monitor, patience=patience, mode=mode),
    ]


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

_PERIODIC_TABLE = Chem.GetPeriodicTable()


@dataclass
class StepEval:
    """A model's prediction for one elementary step, paired with ground truth.

    Attributes
    ----------
    seq_idx : str
        Raw dataset sequence tag.  This is *not* a pathway identifier on its own
        -- see :func:`pathway_ids`.
    reactant : str
        Atom-mapped reactant SMILES.
    gt_product : str
        Canonical ground-truth product SMILES.
    ranked : list of str
        Ranked unique valid predicted products.
    attempts : list of str
        Every generated candidate in generation order, ``""`` when unparseable.
    """

    seq_idx: str
    reactant: str
    gt_product: str
    ranked: list[str]
    attempts: list[str]


class _UnionFind:
    """Minimal union-find over hashable keys, used to group a pathway's states."""

    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, key):
        """Return the representative of ``key``'s set, creating it if unseen."""
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a, b) -> None:
        """Merge the sets of ``a`` and ``b``."""
        ra, rb = self.find(a), self.find(b)
        self.parent[ra] = rb


def pathway_ids(evals: list[StepEval]) -> list[tuple]:
    """Assign each step the identifier of the pathway it belongs to.

    The dataset's ``seq_idx`` tag is not a pathway identifier by itself: the
    mechanism files reuse it, most visibly for the non-numeric tags ``PC``,
    ``RS``, ``PM`` and ``RC``, which between them label 2429 unrelated test steps
    with only four distinct values.  Grouping on the raw tag therefore welds
    thousands of independent one- and two-step mechanisms into four enormous
    "pathways" that no model can ever complete, and the pathway metrics inherit
    that as a systematic loss.

    A mechanism is instead recovered as a connected component of its own state
    graph: a step is an edge from its reactant to its product, and two steps
    belong to the same pathway exactly when their states are linked by a chain of
    such edges.  Components are scoped to ``seq_idx`` so unrelated mechanisms that
    happen to share a state are never merged.  On the test split this recovers
    31517 pathways from the 28971 raw tags.

    Parameters
    ----------
    evals : list of StepEval
        Per-step prediction records over a whole evaluation split.

    Returns
    -------
    list of tuple
        One ``(seq_idx, component)`` pathway identifier per entry of ``evals``.

    Notes
    -----
    States are linked on the map-free canonical SMILES, the same form the ground
    truth is compared in, so a step's product matches the next step's reactant
    regardless of how either was written.
    """
    canonical: dict[str, str] = {}
    for ev in evals:
        if ev.reactant not in canonical:
            canonical[ev.reactant] = canonical_match_smiles(ev.reactant)

    union = _UnionFind()
    for ev in evals:
        union.union((ev.seq_idx, canonical[ev.reactant]), (ev.seq_idx, ev.gt_product))
    return [union.find((ev.seq_idx, canonical[ev.reactant])) for ev in evals]


def composition(smiles: str) -> tuple[Counter, Counter, int] | None:
    """Return ``(heavy_counter, all_atom_counter, electron_count)`` for a SMILES.

    Parameters
    ----------
    smiles : str
        Any SMILES string.

    Returns
    -------
    tuple or None
        Heavy-atom multiset, all-atom multiset and total valence electrons, or
        ``None`` if ``smiles`` is unparseable.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    with_h = Chem.AddHs(mol)
    heavy = Counter(atom.GetSymbol() for atom in with_h.GetAtoms() if atom.GetAtomicNum() > 1)
    all_atoms = Counter(atom.GetSymbol() for atom in with_h.GetAtoms())
    valence = sum(_PERIODIC_TABLE.GetNOuterElecs(atom.GetAtomicNum()) for atom in with_h.GetAtoms())
    charge = sum(atom.GetFormalCharge() for atom in with_h.GetAtoms())
    return heavy, all_atoms, valence - charge


#: Rank returned for a target the model never produced.  Larger than any ``k``
#: the curves are read at, so it fails every one of them.
_MISSING = 10 ** 6


def _rank_of(ranked: list[str], target: str) -> int:
    """Return the 0-based rank of ``target`` in ``ranked`` (or a large sentinel)."""
    return ranked.index(target) if target in ranked else _MISSING


def _curve(ranks: list[int], max_k: int) -> list[float]:
    """Fraction of ``ranks`` within each ``k``, for ``k = 1 .. max_k``."""
    return [sum(r < k for r in ranks) / len(ranks) for k in range(1, max_k + 1)]


def branch_targets(evals: list["StepEval"]) -> dict[str, frozenset]:
    """Every product the split records for each mapped reactant.

    The dataset's ground truth is set-valued and the default metric reads it as if
    it were single-valued.  Mechanism pathways branch: one and the same
    intermediate is carried forward to different products in different recorded
    reactions, and 20.2% of test steps sit on a reactant that some other step
    resolves differently.  A deterministic decoder answers such a reactant once,
    so at most one of its recorded continuations can ever be scored correct --
    which is what puts a ceiling below 1 on the default metric
    (:func:`step_ceiling`).

    Grouping the recorded products by reactant is what lets the same predictions
    be scored the other way: a step counts as correct when the model returns *a*
    product the split records for that reactant, rather than the particular one
    this row happens to record.  That is the branch-aware reading, and it is the
    only one under which a perfect model scores 1.

    Parameters
    ----------
    evals : list of StepEval
        Per-step prediction records over a whole evaluation split.

    Returns
    -------
    dict
        Mapped reactant SMILES -> the canonical products recorded for it.
    """
    targets: dict[str, set] = {}
    for ev in evals:
        targets.setdefault(ev.reactant, set()).add(ev.gt_product)
    return {reactant: frozenset(products) for reactant, products in targets.items()}


def step_ceiling(evals: list["StepEval"]) -> float:
    """Highest Top-1 step accuracy any deterministic reactant -> product map can reach.

    A deterministic decoder is a function of its input, so on a reactant carrying
    several recorded products it can score only the most frequent one.  Summing
    that best case over the split gives the exact ceiling of the default metric --
    0.8840 on the test split, against which a measured 0.868 is 98% of what is
    achievable rather than 87% of what is reported.

    Parameters
    ----------
    evals : list of StepEval
        Per-step prediction records over a whole evaluation split.

    Returns
    -------
    float
        The ceiling, in ``[0, 1]``.
    """
    counts: dict[str, Counter] = {}
    for ev in evals:
        counts.setdefault(ev.reactant, Counter())[ev.gt_product] += 1
    return sum(c.most_common(1)[0][1] for c in counts.values()) / len(evals)


def forced_pathway_ceiling(evals: list["StepEval"], ids: list[tuple]) -> float:
    """Upper bound on the Top-1 teacher-forced pathway accuracy.

    The conjunction requires every step of a pathway to be answered correctly at
    once, so a pathway that itself contains two steps sharing a reactant and
    recording different products is lost whatever the model does: one function
    cannot return both.  The fraction of pathways free of such an internal
    conflict bounds the metric from above -- 0.6035 on the test split.

    The bound is not tight, because conflicts also run *between* pathways and are
    only counted here when they fall inside one; resolving a shared reactant in
    favour of one pathway can still cost another.  It is reported as the bound it
    is, and the branch-aware conjunction is what removes the cap outright.

    Parameters
    ----------
    evals : list of StepEval
        Per-step prediction records over a whole evaluation split.
    ids : list of tuple
        The pathway identifier of each entry of ``evals``, from
        :func:`pathway_ids`.

    Returns
    -------
    float
        The bound, in ``[0, 1]``.
    """
    seen: dict[tuple, dict[str, str]] = {}
    conflicted: set[tuple] = set()
    for ev, pid in zip(evals, ids):
        recorded = seen.setdefault(pid, {})
        if recorded.setdefault(ev.reactant, ev.gt_product) != ev.gt_product:
            conflicted.add(pid)
    return 1.0 - len(conflicted) / len(seen)


#: The four scored properties of a single prediction, in reporting order.  They
#: share one denominator wherever they are aggregated, so a bar group is always
#: internally consistent: conservation can never exceed validity.
METRICS = ("validity", "electron", "heavy_atom", "proton")
#: How a step's per-prediction flags are pooled into a split-level number.
#: ``micro`` weights every prediction equally (FlowER's baseline scoring script);
#: ``macro`` weights every step equally (FlowER's own scoring script).  The two
#: differ only where steps contribute unequal numbers of predictions.
AGGREGATIONS = ("micro", "macro")
#: Which of a step's predictions are scored: all of them, or the reported one.
SELECTIONS = ("meank", "top1")

_FAILED = (False, False, False, False)


def _flags(reactant: tuple, product: tuple | None) -> tuple[bool, bool, bool, bool]:
    """Score one prediction as ``(validity, electron, heavy_atom, proton)`` flags.

    Following FlowER's protocol an unparseable prediction fails every metric
    rather than being dropped, which is what keeps the four flags on a common
    denominator.

    Parameters
    ----------
    reactant : tuple
        Reactant composition from :func:`composition`.
    product : tuple or None
        Predicted product composition, ``None`` when unparseable.

    Returns
    -------
    tuple of bool
        One flag per entry of :data:`METRICS`.
    """
    return _FAILED if product is None else (
        True, reactant[2] == product[2], reactant[0] == product[0], reactant[1] == product[1]
    )


def _pool(groups: list[list[tuple]]) -> dict[str, list[float]]:
    """Pool per-step flag groups into one fraction per entry of :data:`METRICS`.

    Parameters
    ----------
    groups : list of list of tuple
        Per step, the flags of the predictions scored for that step.

    Returns
    -------
    dict
        One list of fractions in :data:`METRICS` order per entry of
        :data:`AGGREGATIONS`.
    """
    flat = [flags for group in groups for flags in group]
    columns = range(len(METRICS))
    return {
        "micro": [sum(f[i] for f in flat) / len(flat) for i in columns],
        "macro": [
            sum(sum(f[i] for f in g) / len(g) for g in groups) / len(groups) for i in columns
        ],
    }


#: The four pillars the overall score balances.  They are deliberately grouped
#: rather than averaged flat: the three conservation checks move together (a model
#: that drops an atom usually drops its electrons too), so scoring them
#: individually would weight conservation three times as heavily as accuracy.
COMPOSITE_PILLARS = ("step", "pathway", "validity", "conservation")


def composite_score(metrics: dict, suffix: str = "") -> float:
    """Rank a model across every metric at once, as one number in ``[0, 1]``.

    The score is the geometric mean of four equally weighted pillars: top-1 step
    accuracy, top-1 rollout pathway accuracy, validity, and conservation (itself
    the mean of the electron, heavy-atom and proton checks).  All four are
    fractions in ``[0, 1]`` where larger is better, so they combine without
    rescaling.

    The geometric mean, not the arithmetic one, is what makes the ranking fair
    here.  An arithmetic mean lets a model buy back a catastrophic pillar with
    surplus on the others -- a generator that is accurate but conserves nothing
    would still place mid-table.  The geometric mean is dominated by a model's
    *weakest* pillar and goes to zero if any pillar does, which matches what
    "best across all metrics" has to mean for a mechanistic model: being right
    about the product is worth nothing if the molecule is unphysical.

    Parameters
    ----------
    metrics : dict
        One run's metrics, as written by ``eval.py``.
    suffix : str
        Which reading of the two accuracy pillars to score: ``""`` for the
        recorded product, ``"_branch"`` for any product the split records for the
        step's reactant.  Validity and conservation are properties of a molecule
        rather than of the ground truth, so they are the same under both.

    Returns
    -------
    float
        The composite score.

    Notes
    -----
    Validity and conservation are read at the ``macro``/``meank`` protocol -- every
    step weighted equally, every candidate in the budget scored.  At ``top1`` these
    checks saturate near 1.0 for every model and carry no ranking information.
    """
    conservation = sum(
        metrics[f"{name}_macro_meank"] for name in ("electron", "heavy_atom", "proton")
    ) / 3.0
    pillars = (
        metrics[f"step_accuracy{suffix}"][0],
        metrics[f"pathway_accuracy{suffix}"][0],
        metrics["validity_macro_meank"],
        conservation,
    )
    product = 1.0
    for value in pillars:
        product *= value
    return product ** (1.0 / len(pillars))


def compute_metrics(evals: list[StepEval], max_k: int = 10) -> dict:
    """Aggregate per-step predictions into the FlowER benchmark metrics.

    Parameters
    ----------
    evals : list of StepEval
        Per-step prediction records over a whole evaluation split.
    max_k : int
        Largest ``k`` for the top-k curves.

    Returns
    -------
    dict
        Keys: ``step_accuracy`` and ``forced_pathway_accuracy`` (lists, len=max_k),
        plus one scalar ``{metric}_{aggregation}_{selection}`` for every combination
        of :data:`METRICS`, :data:`AGGREGATIONS` and :data:`SELECTIONS`.  The
        rollout pathway accuracy FlowER actually reports is a separate, far more
        expensive measurement produced by :mod:`rollout`.

    Notes
    -----
    Scoring follows FlowER's protocol: every generated prediction is scored, an
    unparseable one fails all four metrics, and validity and conservation share a
    denominator.  ``meank`` scores all of a step's predictions, ``top1`` only the
    reported one -- the highest-ranked *valid* candidate, matching how the top-1
    accuracy above is defined, so a step whose predictions are all invalid fails
    every metric.
    """
    ids = pathway_ids(evals)
    targets = branch_targets(evals)
    # Two readings of the same predictions, differing only in what counts as the
    # answer: the particular product this row records, or any product the split
    # records for this row's reactant.  Both are scored off one ranked list, so
    # the branch-aware numbers cost nothing beyond a second pass over the ranks.
    ranks = {
        "": [_rank_of(ev.ranked, ev.gt_product) for ev in evals],
        "_branch": [
            min(_rank_of(ev.ranked, t) for t in targets[ev.reactant]) for ev in evals
        ],
    }
    # A pathway is correct at k iff its worst (largest-rank) step is within k.
    # Reuse the per-step ranks computed above instead of re-scanning ``ranked``
    # ``max_k`` times per pathway, and group on the recovered pathway identity
    # rather than on the dataset's reused ``seq_idx`` tag.
    curves: dict[str, list[float]] = {}
    for suffix, per_step in ranks.items():
        curves[f"step_accuracy{suffix}"] = _curve(per_step, max_k)
        worst: dict[tuple, int] = {}
        for pid, rank in zip(ids, per_step):
            worst[pid] = max(worst.get(pid, -1), rank)
        curves[f"forced_pathway_accuracy{suffix}"] = _curve(list(worst.values()), max_k)

    # Parse each molecule's composition at most once across the whole split
    # (reactants and products recur heavily within a pathway), and reuse the
    # reactant composition across all of a step's predictions instead of
    # re-parsing it per prediction.  An empty SMILES marks a candidate the model
    # failed to produce at all, which scores as unparseable.
    comp_cache: dict[str, tuple | None] = {}

    def _comp(smiles: str) -> tuple | None:
        if smiles not in comp_cache:
            comp_cache[smiles] = composition(smiles) if smiles else None
        return comp_cache[smiles]

    meank: list[list[tuple]] = []
    top1: list[list[tuple]] = []
    for ev in evals:
        reactant = _comp(ev.reactant)
        meank.append([_flags(reactant, _comp(smiles)) for smiles in ev.attempts])
        top1.append([_flags(reactant, _comp(ev.ranked[0])) if ev.ranked else _FAILED])

    pooled = {"meank": _pool(meank), "top1": _pool(top1)}
    return {
        **curves,
        "step_ceiling": step_ceiling(evals),
        "forced_pathway_ceiling": forced_pathway_ceiling(evals, ids),
        **{
            f"{metric}_{aggregation}_{selection}": pooled[selection][aggregation][i]
            for selection in SELECTIONS
            for aggregation in AGGREGATIONS
            for i, metric in enumerate(METRICS)
        },
    }


# ---------------------------------------------------------------------------
# Rollout pathway accuracy
#
# ``compute_metrics`` scores a pathway by teacher forcing: every step is given the
# *recorded* reactant, and the pathway counts as correct at ``k`` when every one of
# its steps ranks the recorded product within ``k``.  That is not what FlowER
# measures.  FlowER rolls the model out recursively -- it predicts a step, feeds
# the prediction back in as the next reactant, and asks whether the chain reaches
# the recorded final product -- so any mechanistically distinct route to the same
# product counts and only the endpoint has to match.
#
# The difference is not cosmetic.  Mechanism pathways branch: 12367 of the 31189
# test pathways record two or more different products for one and the same mapped
# reactant.  Under teacher forcing those branches are mutually exclusive at
# ``k = 1`` -- a deterministic decoder answers one input with one top-1 product --
# so every branching pathway is wrong at ``k = 1`` however good the model is,
# capping the teacher-forced number at 0.6035 by the dataset's own structure
# (:func:`forced_pathway_ceiling`, which recomputes it from the split rather than
# quoting it).  That is most of why it reads so much lower than the 88.8% FlowER
# reports.  The same branching caps Top-1 step accuracy at 0.8840
# (:func:`step_ceiling`), which is the number a step-accuracy figure has to be
# read against; it barely touches the rollout, whose ceiling is 1.0000, because a
# rollout has only its endpoint to match.
#
# The cap binds only for a deterministic decoder.  A sampling decoder draws each
# step independently, so it answers two occurrences of one reactant with two
# different top-1 products and can exceed 0.6035 -- by being *inconsistent* on
# identical inputs, which is not a property worth rewarding.  That is a further
# reason to read the rollout number below as the pathway metric.
#
# The other way out is to stop reading a set-valued ground truth as if it were
# single-valued.  Every metric here is therefore also computed against the set of
# products the split records for a step's reactant (:func:`branch_targets`), under
# the ``_branch`` key suffix.  Those numbers answer a different question -- did the
# model produce a continuation the data endorses, rather than the one this row
# happens to hold -- and they are the only ones a perfect model scores 1 on.
#
# Rolling out feeds a predicted product back in as the next reactant, so the
# prediction has to carry the atom map every reactant consumer indexes through.
# The edit-based models rebuild their product from the reactant template and keep
# that map for free; the map-free SMILES generators have theirs assigned by
# :func:`chem.remap_smiles`, which is lossless because a step is determined by how
# electrons move over its own reactant and never refers to the previous step's
# map.  Every model is therefore rolled out on equal terms.
# ---------------------------------------------------------------------------

#: Frontier width per pathway.  The search keeps the states reachable with the
#: smallest worst-rank, so widening it past the largest ``k`` scored cannot change
#: the answer, only the cost.
WIDTH = 10
#: Hard cap on rollout depth.  The longest recovered test pathway is 71 steps, but
#: a mechanism that has not terminated within this many predicted steps has left
#: the recorded route regardless.
MAX_DEPTH = 15
#: States pushed through the model in one collated batch.  Kept small because a
#: rollout frontier holds intermediate mechanism states, which run larger than the
#: recorded reactants the test loader is bucketed on: at 64 the padded (B, N, N)
#: graph tensors exhausted the device for the per-molecule beam decoders.  The
#: decoders that loop over the batch anyway lose nothing to a smaller one.
BATCH = 16


@dataclass
class Pathway:
    """One mechanism to roll out, and the products that count as reaching its end.

    Attributes
    ----------
    reactant : str
        Atom-mapped SMILES of the pathway's initial state.
    targets : frozenset of str
        Canonical map-free SMILES of the states that terminate the recorded
        mechanism.  Reaching any of them counts as reconstructing the pathway,
        which is what makes the metric indifferent to which branch was taken.
    branch_targets : frozenset of str
        The same, unioned over every pathway the split starts from this reactant.
        A deterministic rollout leaves one initial state along one trajectory, so
        two recorded mechanisms sharing a start are mutually exclusive under
        ``targets`` however good the model is; scoring against the union instead
        asks whether the model reached *a* terminus the data records for this
        reactant, which is the reading with no ceiling below 1.
    """

    reactant: str
    targets: frozenset
    branch_targets: frozenset


def build_pathways(steps: list[tuple[str, str, str]], limit: int, seed: int) -> list[Pathway]:
    """Recover rollout pathways from a split's raw ``(reactant, product, seq_idx)`` steps.

    A pathway is a connected component of the state graph within one ``seq_idx``
    (see :func:`utils.pathway_ids`).  Its initial state is the component's unique
    source -- a state that is some step's reactant but never any step's product --
    and its targets are the component's sinks, the states with no outgoing
    non-identity step.  Components without exactly one source are ambiguous about
    where the mechanism starts and are dropped.

    Parameters
    ----------
    steps : list of (reactant, product, seq_idx)
        Raw dataset steps, as returned by ``data.read_steps``.
    limit : int
        Maximum number of pathways to keep.  The rollout costs roughly one full
        single-pass evaluation per ``WIDTH`` states expanded, so it is measured on
        a random subsample rather than on all 31517 test pathways.
    seed : int
        Seed for the subsample, so every model is scored on the same pathways.

    Returns
    -------
    list of Pathway
        The sampled pathways, in a deterministic order.

    Notes
    -----
    States are linked on the raw dataset strings rather than on canonical SMILES.
    The mechanism files are generated programmatically, so a step's product is
    written byte-identically to the next step's reactant, and linking on the raw
    string reproduces the canonical linkage exactly while avoiding an RDKit parse
    of all ~440000 endpoints in every evaluation job.  Only the states that
    actually leave the graph -- each pathway's sinks, which the rollout compares
    its predictions against -- are canonicalised.
    """
    union = _UnionFind()
    for reactant, product, seq_idx in steps:
        union.union((seq_idx, reactant), (seq_idx, product))

    components: dict[tuple, list[tuple[str, str]]] = {}
    for reactant, product, seq_idx in steps:
        components.setdefault(union.find((seq_idx, reactant)), []).append((reactant, product))

    raw: list[tuple[str, set]] = []
    for group in components.values():
        # Identity steps mark termination and carry no transition, so the graph is
        # built from the productive steps alone.
        edges = [(r, p) for r, p in group if r != p]
        reactants = {r for r, _ in edges}
        products = {p for _, p in edges}
        sources = reactants - products
        sinks = products - reactants
        if len(sources) != 1 or not sinks:
            continue
        raw.append((next(iter(sources)), sinks))

    # Which termini the split records for a start is a property of the whole
    # split, so the union is taken over every recovered pathway and not over the
    # subsample that happens to be rolled out.
    shared: dict[str, set] = {}
    for start, sinks in raw:
        shared.setdefault(start, set()).update(sinks)

    # Subsample before canonicalising, so the RDKit work is paid only on the
    # pathways actually rolled out.
    raw.sort(key=operator.itemgetter(0))
    if len(raw) > limit:
        raw = random.Random(seed).sample(raw, limit)
    canonical: dict[str, str] = {}

    def _canon(state: str) -> str:
        if state not in canonical:
            canonical[state] = canonical_match_smiles(state)
        return canonical[state]

    return [
        Pathway(
            reactant=start,
            targets=frozenset(_canon(s) for s in sinks),
            branch_targets=frozenset(_canon(s) for s in shared[start]),
        )
        for start, sinks in raw
    ]


def pathway_ceiling(pathways: list[Pathway]) -> float:
    """Highest Top-1 rollout pathway accuracy any deterministic model can reach.

    A rollout is a function of the initial state, so pathways that start from one
    and the same reactant are answered with one and the same endpoint: only those
    whose target set contains it can be scored correct.  The best case per shared
    start is the endpoint covering the most of them, and summing that over the
    scored pathways gives the ceiling of the default rollout metric.  Under
    ``branch_targets`` the ceiling is 1 by construction, so it is not reported.

    Parameters
    ----------
    pathways : list of Pathway
        The pathways actually scored, from :func:`build_pathways`.

    Returns
    -------
    float
        The ceiling, in ``[0, 1]``.
    """
    groups: dict[str, list[frozenset]] = {}
    for pathway in pathways:
        groups.setdefault(pathway.reactant, []).append(pathway.targets)
    covered = sum(
        max(sum(endpoint in sinks for sinks in group) for endpoint in set().union(*group))
        for group in groups.values()
    )
    return covered / len(pathways)


@dataclass
class _Node:
    """A live rollout state: where the search is, and what it cost to get there.

    ``canonical`` is carried rather than recomputed: the search compares every
    expansion against its parent to detect a step that changes nothing, and
    re-canonicalising the parent once per child would dominate the rollout.
    ``composition`` is the state's composition, against which its children are
    checked, and ``clean`` says that every step from the initial state to this one
    kept the composition of its parent.
    """

    pathway: int
    state: str
    canonical: str
    worst: int
    score: float
    composition: tuple
    clean: bool


def _expand(model, collate, nodes: list[_Node], width: int) -> list[list[tuple[str, float]]]:
    """Run the model on every live state and return its ranked mapped products.

    Parameters
    ----------
    model : BaseMechModel
        A model exposing ``predict_mapped``.
    collate : callable
        The evaluation collate, applied to ``(reactant, product, seq_idx)`` tuples.
    nodes : list of _Node
        The live states.
    width : int
        Candidates to request per state.

    Returns
    -------
    list of list of (str, float)
        Ranked ``(mapped_smiles, score)`` candidates, one list per node.
    """
    out: list[list[tuple[str, float]]] = []
    for start in range(0, len(nodes), BATCH):
        chunk = nodes[start : start + BATCH]
        # The rollout has no ground-truth product for an intermediate state; the
        # collate only needs the reactant slot to featurise, so the state stands in
        # for the product it does not know.
        batch = collate([(node.state, node.state, "") for node in chunk])
        batch = {
            key: value.to(model.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        out.extend(model.predict_mapped(batch, width))
    return out


@torch.no_grad()
def rollout_accuracy(model, collate, pathways: list[Pathway], max_k: int = 10) -> dict[str, list[float]]:
    """Measure top-k pathway accuracy by recursive rollout.

    Every pathway is searched from its initial reactant, expanding each live state
    into the model's ranked predictions and feeding those back in as the next
    reactant.  A branch records the worst rank it has ever used, so one search at
    ``WIDTH`` yields the whole ``k = 1 … max_k`` curve at once: a pathway is
    correct at ``k`` exactly when some branch reaching a target used no rank
    beyond ``k``.  Ordering the frontier by that worst rank makes the search a
    uniform-cost search on it, so the cheapest successful branch is found first.

    Parameters
    ----------
    model : BaseMechModel
        A model exposing ``predict_mapped``.
    collate : callable
        The evaluation collate.
    pathways : list of Pathway
        Pathways to score, from :func:`build_pathways`.
    max_k : int
        Largest ``k`` for the curve.

    Returns
    -------
    dict
        ``pathway_accuracy`` and ``pathway_accuracy_branch``: the Top-k curves for
        ``k = 1 … max_k`` under the pathway's own termini and under every terminus
        the split records for its start.  Both come out of one search, since the
        exact targets are a subset of the branch-aware ones and a branch reaching
        either is on the same trajectory.  ``pathway_accuracy_clean`` counts only
        the branches whose every step keeps the composition of its parent, read off
        the same search.  ``rollout_expansions`` and ``rollout_flawed_expansions``
        count, per pathway, the states the search expanded and those among them
        that broke the composition of their parent; ``rollout_cost_top1`` is the
        number of expansions after which the pathway was first solved at rank one,
        and -1 for a pathway never solved so.  ``rollout_candidates`` and
        ``rollout_flawed_candidates`` count every candidate the model returned and
        those that broke the composition of the state they were predicted from.
    """
    best = {"": [max_k] * len(pathways), "_branch": [max_k] * len(pathways)}
    clean = [max_k] * len(pathways)
    expansions = [0] * len(pathways)
    flawed_expansions = [0] * len(pathways)
    cost = [-1] * len(pathways)
    counts = Counter()
    compositions: dict[str, tuple | None] = {}

    def _composition(canonical: str) -> tuple | None:
        if canonical not in compositions:
            compositions[canonical] = composition(canonical)
        return compositions[canonical]

    live = [
        _Node(
            pathway=i,
            state=p.reactant,
            canonical=canonical_match_smiles(p.reactant),
            worst=0,
            score=0.0,
            composition=composition(p.reactant),
            clean=True,
        )
        for i, p in enumerate(pathways)
    ]
    for _ in range(MAX_DEPTH):
        if not live:
            break
        for node in live:
            expansions[node.pathway] += 1
            flawed_expansions[node.pathway] += not node.clean
        predictions = _expand(model, collate, live, WIDTH)
        grown: dict[int, list[_Node]] = {}
        for node, candidates in zip(live, predictions):
            for rank, (mapped, score) in enumerate(candidates[:max_k]):
                canonical = canonical_match_smiles(mapped)
                child = _composition(canonical)
                kept = all(_flags(node.composition, child))
                counts["candidates"] += 1
                counts["flawed"] += not kept
                worst = max(node.worst, rank)
                pathway = pathways[node.pathway]
                if canonical in pathway.branch_targets:
                    best["_branch"][node.pathway] = min(best["_branch"][node.pathway], worst)
                if canonical in pathway.targets:
                    best[""][node.pathway] = min(best[""][node.pathway], worst)
                    clean[node.pathway] = min(clean[node.pathway], worst if node.clean and kept else max_k)
                    if worst == 0 and cost[node.pathway] < 0:
                        cost[node.pathway] = expansions[node.pathway]
                    continue
                # Prune only where neither reading can still improve: a branch too
                # deep for the exact targets may yet be the cheapest route to one
                # of the branch-aware ones, and vice versa.
                if all(worst >= column[node.pathway] for column in best.values()):
                    continue
                # A prediction that changes nothing is the mechanism's own
                # termination signal; it can never reach a target from here.
                if canonical == node.canonical:
                    continue
                grown.setdefault(node.pathway, []).append(
                    _Node(node.pathway, mapped, canonical, worst, node.score + score, child, node.clean and kept)
                )
        live = []
        for pathway, nodes in grown.items():
            nodes.sort(key=lambda n: (n.worst, -n.score))
            live.extend(nodes[:WIDTH])
    return {
        **{f"pathway_accuracy{suffix}": _curve(column, max_k) for suffix, column in best.items()},
        "pathway_accuracy_clean": _curve(clean, max_k),
        "rollout_expansions": expansions,
        "rollout_flawed_expansions": flawed_expansions,
        "rollout_cost_top1": cost,
        "rollout_candidates": counts["candidates"],
        "rollout_flawed_candidates": counts["flawed"],
    }
