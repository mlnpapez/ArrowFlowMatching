"""Shared process pool for the CPU-bound RDKit product reconstruction.

Rebuilding a product molecule from a predicted bond-electron matrix (RWMol
construction, sanitization, canonical SMILES) dominates evaluation wall-clock
for every matrix/graph model.  The work is GIL-bound, so a thread pool gives no
speedup; this module runs it across all allocated cores with a persistent
process pool and memoizes identical candidate matrices per molecule, so
collapsed beams/samples are rebuilt only once.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arrow_flow_matching.chem import canonical_match_smiles, composition, conservation_flags
from arrow_flow_matching.ranking import Score, StepResult, make_step_result, rank_candidates


_POOL: ProcessPoolExecutor | None = None


def _pool() -> ProcessPoolExecutor:
    """Return the lazily-created, run-persistent reconstruction pool."""
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1))
    return _POOL


def _reconstruct_molecule(args: tuple) -> list[tuple[str, Score]]:
    """Reconstruct every candidate matrix for one molecule, memoizing duplicates.

    Parameters
    ----------
    args : tuple
        ``(mol, matrices, scores, builder)`` for a single molecule.

    Returns
    -------
    list of (str, Score)
        Per-candidate ``(smiles, score)`` pairs.
    """
    mol, matrices, scores, builder = args
    cache: dict[bytes, str] = {}
    out: list[tuple[str, Score]] = []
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
    scores: list[list[Score]],
    builder: Callable[..., str],
) -> list[list[tuple[str, Score]]]:
    """Reconstruct ranked ``(smiles, score)`` candidates for a batch of molecules.

    Parameters
    ----------
    mols : list
        Per-molecule RDKit template (reactant) molecules.
    matrices : list of list of np.ndarray
        ``matrices[i]`` are the candidate product BE matrices for molecule ``i``.
    scores : list of list of Score
        ``scores[i]`` are the matching candidate scores.  They are carried through
        untouched, so what a decoder reports about a candidate is whatever the
        ranking rule later reads.
    builder : Callable
        Top-level ``(mol, matrix) -> str`` reconstruction function.

    Returns
    -------
    list of list of (str, Score)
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


def rank_samples(
    candidates: list[list[tuple[str, Score]]],
    aggregate: str,
    length_penalty: float,
    budget: int,
) -> list[StepResult]:
    """Canonicalise a sampler's per-step candidates and rank them.

    Parameters
    ----------
    candidates : list of list of (str, Score)
        Per step, the ``(mapped_smiles_or_empty, score)`` pairs one per sample.
    aggregate : str
        A key of :data:`arrow_flow_matching.ranking._MERGE`, how the trajectories of one product
        combine.
    length_penalty : float
        ``alpha`` of :func:`arrow_flow_matching.ranking._penalised`.
    budget : int
        Candidate budget to pad short attempt lists up to; see
        :func:`arrow_flow_matching.ranking.make_step_result`.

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
            length_penalty=length_penalty,
            budget=budget,
        )
        for names, group in zip(canon, candidates)
    ]


def passes(reactant: str, group: list[tuple[str, Score]]) -> list[bool]:
    """Whether each candidate of a step is valid and keeps the reactant's electron, heavy-atom and proton counts.

    The checks are those of the paper's metrics (:func:`utils.compute_metrics`),
    and an empty candidate fails them.  Each distinct candidate is parsed once.
    """
    source = composition(reactant)
    parsed = {m: composition(m) for m in {m for m, _ in group if m}}
    return [all(conservation_flags(source, parsed.get(m))) for m, _ in group]


def rank_mapped(
    candidates: list[list[tuple[str, Score]]], aggregate: str, length_penalty: float
) -> list[list[tuple[str, float]]]:
    """Rank the same candidates but keep them atom-mapped, for pathway generation.

    Recursive pathway generation re-feeds a predicted product as the next step's
    reactant, so it needs the mapped SMILES; the canonical form is used only to
    merge duplicates.

    Parameters
    ----------
    candidates : list of list of (str, Score)
        Per step, the ``(mapped_smiles_or_empty, score)`` pairs one per sample.
    aggregate : str
        A key of :data:`arrow_flow_matching.ranking._MERGE`, how the trajectories of one product
        combine.
    length_penalty : float
        ``alpha`` of :func:`arrow_flow_matching.ranking._penalised`.

    Returns
    -------
    list of list of (str, float)
        Per step, the ranked ``(mapped_smiles, score)`` candidates.
    """
    return [
        rank_candidates(
            [
                (canonical_match_smiles(mapped) if mapped else "", mapped, score)
                for mapped, score in group
            ],
            aggregate,
            length_penalty,
        )
        for group in candidates
    ]
