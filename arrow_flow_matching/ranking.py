"""How the candidates a decoder generates are merged, scored and ordered.

The protocol every model in the paper is held to: a candidate carries the
log-probability of the trajectory that produced it, trajectories reaching the
same product are merged by one of the rules of :data:`_MERGE`, and the budget
fixes a common denominator for validity and conservation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple


#: A ranked list of ``(product_smiles, score)`` candidates for one step.
Prediction = list[tuple[str, float]]


class Score(NamedTuple):
    """What a decoder reports about one candidate it generated.

    Attributes
    ----------
    logp : float
        Log-probability the model assigns the trajectory -- or, for a one-shot
        model, the joint assignment -- that produced this candidate.
    length : int
        How many per-decision log-probabilities were summed into ``logp``.  For a
        sequential decoder that is the trajectory's length, which varies between
        the candidates of one step; for an entrywise or one-shot model every
        candidate of a step sums the same number of factors, so the value is
        constant there and the length penalty below is exactly a no-op.
    """

    logp: float
    length: int


def _penalised(score: Score, alpha: float) -> float:
    """Length-penalised log-probability, in Wu et al.'s GNMT form.

    A trajectory's log-probability is a sum of one negative term per decision, so
    a search that ranks by it prefers short trajectories for no reason beyond
    their being short.  Dividing by ``((5 + L) / 6) ** alpha`` discounts that
    growth; ``alpha = 0`` leaves the raw log-probability untouched, and the
    normalisation is a no-op wherever a step's candidates share one length.
    """
    return score.logp / ((5.0 + score.length) / 6.0) ** alpha


def _logsumexp(values: list[float]) -> float:
    """Log of the summed exponentials, shifted by the largest term."""
    top = max(values)
    return top + math.log(sum(math.exp(value - top) for value in values))


#: How the scores of the trajectories that produced one and the same product
#: combine into that product's ranking statistic.
#:
#: ``"score"``
#:     the best single trajectory, which is what a beam search returns;
#: ``"frequency"``
#:     how many trajectories arrived at it, which ignores the model's own scores
#:     and is the only rule available to a decoder that computes none;
#: ``"marginal"``
#:     the log-sum-exp of their length-penalised scores.  A product is reachable
#:     by many trajectories -- most visibly by the orderings of one and the same
#:     multiset of moves -- and the probability the model puts on *the product* is
#:     the sum over them, not the largest one.  Taking the max instead discards
#:     the mass of every ordering but one, and systematically so: it discards more
#:     from the products with more routes into them.
_MERGE = {
    "score": lambda scores, alpha: max(s.logp for s in scores),
    "frequency": lambda scores, alpha: float(len(scores)),
    "marginal": lambda scores, alpha: _logsumexp([_penalised(s, alpha) for s in scores]),
}


def rank_candidates(
    items: list[tuple[str, str, Score]], aggregate: str, length_penalty: float
) -> Prediction:
    """Merge the candidates that are the same product and order them.

    Parameters
    ----------
    items : list of (key, payload, Score)
        One entry per generated candidate: the canonical form duplicates are
        merged on, the form to report, and the decoder's score.  An empty key
        marks a candidate that failed to parse, which is dropped.
    aggregate : str
        A key of :data:`_MERGE`.
    length_penalty : float
        ``alpha`` of :func:`_penalised`; read only by the ``"marginal"`` rule.

    Returns
    -------
    Prediction
        The distinct products, each with its merged score, best first.  Ties keep
        generation order, so the ranking is deterministic.
    """
    grouped: dict[str, list[Score]] = {}
    reported: dict[str, str] = {}
    for key, payload, score in items:
        if not key:
            continue
        grouped.setdefault(key, []).append(score)
        reported.setdefault(key, payload)
    merge = _MERGE[aggregate]
    ranked = [(reported[key], merge(scores, length_penalty)) for key, scores in grouped.items()]
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    return ranked


@dataclass
class StepResult:
    """Per-step prediction summary used by the evaluation engine.

    Attributes
    ----------
    ranked : list of (str, float)
        Unique valid product SMILES with aggregated scores, sorted descending.
    attempts : list of str
        One canonical SMILES per generated candidate, in generation order and
        before de-duplication, ``""`` where the candidate was unparseable.  The
        evaluation metrics score this list, so every attempt -- valid or not --
        carries the same weight in their shared denominator.
    """

    ranked: Prediction
    attempts: list[str]


def make_step_result(
    candidates: list[tuple[str, Score]], aggregate: str, length_penalty: float, budget: int
) -> StepResult:
    """Aggregate raw candidates into a StepResult.

    Parameters
    ----------
    candidates : list of (str, Score)
        Raw per-attempt ``(canonical_smiles, score)`` pairs, ``""`` for
        unparseable ones.
    aggregate : str
        A key of :data:`_MERGE`, how the trajectories of one product combine.
    length_penalty : float
        ``alpha`` of :func:`_penalised`.
    budget : int
        The candidate budget every model is held to.  A decoder that returns fewer
        attempts than this has its ``attempts`` padded with failures, so validity
        and conservation are divided by the same denominator for every model
        regardless of how many candidates its decoder happened to emit.

    Returns
    -------
    StepResult
        Aggregated, ranked result over the attempts actually generated.
    """
    ranked = rank_candidates(
        [(smiles, smiles, score) for smiles, score in candidates], aggregate, length_penalty
    )
    attempts = [s for s, _ in candidates]
    attempts.extend([""] * (budget - len(attempts)))
    return StepResult(ranked=ranked, attempts=attempts)
