"""Shared process pool for the CPU-bound RDKit product reconstruction.

Rebuilding a product molecule from a predicted bond-electron matrix (RWMol
construction, sanitization, canonical SMILES) dominates evaluation wall-clock
for every matrix/graph model.  The work is GIL-bound, so a thread pool gives no
speedup; this module runs it across all allocated cores with a persistent
process pool and memoizes identical candidate matrices per molecule, so
collapsed beams/samples are rebuilt only once.
"""

from __future__ import annotations

import math
import operator
import os
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from chem import canonical_match_smiles
from models.base import StepResult, make_step_result

_POOL: ProcessPoolExecutor | None = None


def _pool() -> ProcessPoolExecutor:
    """Return the lazily-created, run-persistent reconstruction pool."""
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1))
    return _POOL


def _reconstruct_molecule(args: tuple) -> list[tuple[str, float]]:
    """Reconstruct every candidate matrix for one molecule, memoizing duplicates.

    Parameters
    ----------
    args : tuple
        ``(mol, matrices, scores, builder)`` for a single molecule.

    Returns
    -------
    list of (str, float)
        Per-candidate ``(smiles, score)`` pairs.
    """
    mol, matrices, scores, builder = args
    cache: dict[bytes, str] = {}
    out: list[tuple[str, float]] = []
    for matrix, score in zip(matrices, scores):
        key = matrix.tobytes()
        smiles = cache.get(key)
        if smiles is None:
            smiles = builder(mol, matrix)
            cache[key] = smiles
        out.append((smiles, score))
    return out


def reconstruct(
    mols: list,
    matrices: list[list[np.ndarray]],
    scores: list[list[float]],
    builder: Callable[..., str],
) -> list[list[tuple[str, float]]]:
    """Reconstruct ranked ``(smiles, score)`` candidates for a batch of molecules.

    Parameters
    ----------
    mols : list
        Per-molecule RDKit template (reactant) molecules.
    matrices : list of list of np.ndarray
        ``matrices[i]`` are the candidate product BE matrices for molecule ``i``.
    scores : list of list of float
        ``scores[i]`` are the matching candidate scores.
    builder : Callable
        Top-level ``(mol, matrix) -> str`` reconstruction function.

    Returns
    -------
    list of list of (str, float)
        Per molecule, the ``(smiles, score)`` candidates (``""`` if invalid).
    """
    tasks = list(zip(mols, matrices, scores, [builder] * len(mols)))
    return list(_pool().map(_reconstruct_molecule, tasks, chunksize=8))


def _canonicalize_group(smiles_list: list[str]) -> list[str]:
    """Canonicalize one input's decoded SMILES, memoizing duplicates."""
    cache: dict[str, str] = {}
    out: list[str] = []
    for smiles in smiles_list:
        canonical = cache.get(smiles)
        if canonical is None:
            canonical = canonical_match_smiles(smiles)
            cache[smiles] = canonical
        out.append(canonical)
    return out


def canonicalize(groups: list[list[str]]) -> list[list[str]]:
    """Canonicalize per-input groups of decoded SMILES across the process pool.

    The SMILES decoders canonicalize every beam candidate for equality testing,
    which is GIL-bound RDKit work; running it in the shared process pool removes
    it from the eval critical path.

    Parameters
    ----------
    groups : list of list of str
        ``groups[i]`` are the decoded candidate SMILES for input ``i``.

    Returns
    -------
    list of list of str
        Canonical map-free SMILES (``""`` if unparseable), same shape as input.
    """
    return list(_pool().map(_canonicalize_group, groups, chunksize=8))


#: How duplicate candidates combine.  ``"frequency"`` counts arrivals, so each
#: occurrence contributes 1.0 and the model's own score is ignored; ``"score"``
#: keeps the best score the model gave the candidate.  Summing the scores instead
#: of counting would be a frequency count only where every score is 1.0.
_MERGE: dict[str, Callable[[float, float], float]] = {"frequency": operator.add, "score": max}
_WEIGHT: dict[str, Callable[[float], float]] = {"frequency": lambda _: 1.0, "score": lambda s: s}


def rank_samples(
    candidates: list[list[tuple[str, float]]], aggregate: str, budget: int
) -> list[StepResult]:
    """Canonicalise a sampler's per-step candidates and rank them.

    Parameters
    ----------
    candidates : list of list of (str, float)
        Per step, the ``(mapped_smiles_or_empty, score)`` pairs one per sample.
    aggregate : str
        A key of :data:`_MERGE`, how duplicate candidates combine.
    budget : int
        Candidate budget to pad short attempt lists up to; see
        :func:`models.base.make_step_result`.

    Returns
    -------
    list of StepResult
        One result per step.
    """
    canon = canonicalize([[smiles for smiles, _ in group] for group in candidates])
    return [
        make_step_result(
            [(name, score) for name, (_, score) in zip(names, group)],
            aggregate=aggregate,
            budget=budget,
        )
        for names, group in zip(canon, candidates)
    ]


def select_hypotheses(
    per_live: list[list[tuple]], live: list[tuple], width: int, sampling: bool
) -> list[tuple]:
    """Advance a sequential decoder by one step, by search or by sampling.

    The two decoders differ only here.  Beam search pools every live hypothesis'
    continuations and keeps the ``width`` best overall, so hypotheses compete for
    slots and the surviving set is the highest-scoring frontier.  Sampling draws
    one continuation per hypothesis from that hypothesis' own distribution, so the
    chains never interact and the returned set is an unbiased draw from the model
    rather than its mode.

    Parameters
    ----------
    per_live : list of list of tuple
        ``per_live[i]`` are the ``(cumulative_logprob, payload, finished)``
        continuations of ``live[i]``.
    live : list of tuple
        The live hypotheses, each ``(payload, cumulative_logprob)``; only the
        running log-probability is read, to recover each continuation's
        incremental probability.
    width : int
        Beam width.  Ignored when sampling, which keeps one chain per hypothesis.
    sampling : bool
        Whether to sample instead of searching.

    Returns
    -------
    list of tuple
        The surviving ``(payload, score, finished)`` hypotheses.
    """
    if not sampling:
        pooled = sorted(
            (option for options in per_live for option in options),
            key=operator.itemgetter(0),
            reverse=True,
        )
        return [(payload, score, done) for score, payload, done in pooled[:width]]
    survivors = []
    for (_, running), options in zip(live, per_live):
        weights = [math.exp(score - running) for score, _, _ in options]
        score, payload, done = random.choices(options, weights=weights, k=1)[0]
        survivors.append((payload, score, done))
    return survivors


class MappedCandidates:
    """Mixin for models that rebuild their product from the reactant template.

    Such a model applies a predicted electron redistribution to the reactant, so
    its product inherits the reactant's atom mapping for free.  That mapping is
    what recursive pathway rollout needs, since a predicted product has to be
    fed back in as the next step's reactant.

    A subclass implements :meth:`mapped_candidates` only; both prediction entry
    points follow from it, which keeps the ranking rule, the candidate budget and
    the reconstruction path identical across every model in the family.  The
    Molecular Transformer and Graph2SMILES are deliberately not in it: they emit
    map-free SMILES and so take the base class' remapping path instead, which
    costs one extra parse per candidate but keeps them rollout-capable all the
    same.
    """

    def mapped_candidates(
        self, batch: dict, num_samples: int
    ) -> list[list[tuple[str, float]]]:
        """Generate per-step ``(mapped_smiles_or_empty, score)`` candidates.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch.
        num_samples : int
            Candidate budget: beams to search or samples to draw.

        Returns
        -------
        list of list of (str, float)
            One candidate list per step, in generation order.
        """
        raise NotImplementedError

    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Ranked map-free product predictions, one result per step."""
        return rank_samples(
            self.mapped_candidates(batch, num_samples), self.aggregate, budget=num_samples
        )

    def predict_mapped(self, batch: dict, num_samples: int) -> list[list[tuple[str, float]]]:
        """Ranked atom-mapped product predictions, for recursive pathway rollout."""
        return rank_mapped(self.mapped_candidates(batch, num_samples), self.aggregate)


def rank_mapped(
    candidates: list[list[tuple[str, float]]], aggregate: str
) -> list[list[tuple[str, float]]]:
    """Rank the same candidates but keep them atom-mapped, for pathway generation.

    Recursive pathway generation re-feeds a predicted product as the next step's
    reactant, so it needs the mapped SMILES; the canonical form is used only to
    merge duplicates.

    Parameters
    ----------
    candidates : list of list of (str, float)
        Per step, the ``(mapped_smiles_or_empty, score)`` pairs one per sample.
    aggregate : str
        A key of :data:`_MERGE`, how duplicate candidates combine.

    Returns
    -------
    list of list of (str, float)
        Per step, the ranked ``(mapped_smiles, score)`` candidates.
    """
    merge, weigh = _MERGE[aggregate], _WEIGHT[aggregate]
    results: list[list[tuple[str, float]]] = []
    for group in candidates:
        best: dict[str, list] = {}
        for mapped, score in group:
            key = canonical_match_smiles(mapped) if mapped else ""
            if not key:
                continue
            weight = weigh(score)
            best[key] = ([merge(best[key][0], weight), mapped] if key in best
                         else [weight, mapped])
        ranked = sorted(best.values(), key=lambda v: v[0], reverse=True)
        results.append([(mapped, score) for score, mapped in ranked])
    return results
