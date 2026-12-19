"""Advancing a sequential decoder, and the prediction contract of the models that
rebuild their product from the reactant template.

The reconstruction itself, its process pool and the ranking rules live in
:mod:`arrow_flow_matching.recon`, which a released model uses without Lightning.
"""

from __future__ import annotations

import math
import operator
import random

from arrow_flow_matching.ranking import Score, StepResult
from arrow_flow_matching.recon import passes, rank_mapped, rank_samples


def select_hypotheses(
    per_live: list[list[tuple]], live: list[tuple], width: int, sampling: bool
) -> list[tuple]:
    """Advance a sequential decoder by one step, by search or by sampling.

    The two decoders differ only here.  Beam search pools every live hypothesis'
    continuations and keeps the ``width`` best overall, so hypotheses compete for
    slots and the surviving set is the highest-scoring frontier.  Sampling draws
    one continuation per hypothesis from that hypothesis' own distribution, so the
    chains never interact and the returned set is an unbiased draw from the
    model.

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
        Whether to draw the candidates by sampling, or to search for them.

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
    ) -> list[list[tuple[str, Score]]]:
        """Generate per-step ``(mapped_smiles_or_empty, Score)`` candidates.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch.
        num_samples : int
            Candidate budget: beams to search or samples to draw.

        Returns
        -------
        list of list of (str, Score)
            One candidate list per step, in generation order.
        """
        raise NotImplementedError

    def candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """The candidates both prediction entry points rank.

        With ``filter_draws`` set, the model draws that many chains per step and
        keeps the first ``num_samples`` that pass the checks of the paper's
        metrics, which a sampler drawing chains one at a time until
        ``num_samples`` pass would also return.
        """
        draws = self.hparams.filter_draws
        if not draws:
            return self.mapped_candidates(batch, num_samples)
        groups = self.mapped_candidates(batch, draws)
        return [
            [c for c, ok in zip(group, passes(reactant, group)) if ok][:num_samples]
            for reactant, group in zip(batch["reactants"], groups)
        ]

    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Ranked map-free product predictions, one result per step."""
        return rank_samples(
            self.candidates(batch, num_samples),
            self.aggregate,
            self.hparams.rank_length_penalty,
            budget=num_samples,
        )

    def predict_mapped(self, batch: dict, num_samples: int) -> list[list[tuple[str, float]]]:
        """Ranked atom-mapped product predictions, for recursive pathway rollout."""
        return rank_mapped(
            self.candidates(batch, num_samples),
            self.aggregate,
            self.hparams.rank_length_penalty,
        )


