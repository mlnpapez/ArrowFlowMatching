"""Base class for all mechanistic models, built on PyTorch Lightning.

Every model exposes a two-method contract (``training_loss``, ``predict``) and
inherits Lightning's training loop, early stopping, checkpointing, mixed
precision, and distributed strategy for free.  Collation (featurisation into
tensors) is handled by stateless ``Collate*`` callable objects configured
entirely via Hydra YAML and instantiated into the DataModule.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass
from typing import NamedTuple

import lightning.pytorch as pl
import torch
from torch import nn

from chem import remap_smiles
from utils import StepEval, compute_metrics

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


def noam_lambda(step: int, warmup: int) -> float:
    """Noam learning-rate multiplier: linear warmup then inverse-sqrt decay.

    Parameters
    ----------
    step : int
        Current optimizer step (1-based).
    warmup : int
        Number of warmup steps.

    Returns
    -------
    float
        Learning-rate multiplier.
    """
    step = max(step, 1)
    return min(step ** -0.5, step * warmup ** -1.5) * warmup ** 0.5


def warmup_cosine(step: int, warmup: int, total: int, min_ratio: float) -> float:
    """Linear-warmup then cosine-decay learning-rate multiplier.

    Unlike :func:`noam_lambda` (whose inverse-sqrt decay collapses the rate to a
    small fraction of its peak within a few warmup-lengths and keeps falling),
    this schedule holds the rate near its peak through the warmup, then decays
    smoothly to ``min_ratio`` of the peak exactly at the final step.  The slower
    mid-training decay is what accelerates convergence for the from-scratch
    transformers, and the fixed floor curbs the late-training divergence seen on
    ELECTRO.

    Parameters
    ----------
    step : int
        Current optimizer step (1-based).
    warmup : int
        Number of linear-warmup steps.
    total : int
        Total number of optimizer steps over the whole run.
    min_ratio : float
        Final multiplier as a fraction of the peak (the cosine floor).

    Returns
    -------
    float
        Learning-rate multiplier in ``[min_ratio, 1]``.
    """
    step = max(step, 1)
    if step < warmup:
        return step / warmup
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


class BaseMechModel(pl.LightningModule, abc.ABC):
    """Abstract LightningModule for all mechanistic step-prediction models.

    Subclasses implement ``collate``, ``training_loss``, and ``predict``.
    The base handles the Lightning training/validation/test loop, optimizer
    configuration (AdamW with Noam schedule), and checkpoint serialization.

    Parameters
    ----------
    lr : float
        Peak learning rate (after warmup).
    warmup_steps : int
        Number of warmup steps for the Noam schedule.
    weight_decay : float
        AdamW weight decay.
    eps : float
        AdamW epsilon.
    beta1, beta2 : float
        AdamW betas.
    num_eval_samples : int
        Samples / beams per step during ``test_step``.
    decode : str
        How the candidate list is produced: ``"beam"`` searches for the highest
        scoring candidates, ``"sample"`` draws them independently from the model's
        own distribution.  The two are different procedures, not different models,
        and holding one model to both is what makes a beam-search model comparable
        with a sampling model.  ``flower`` is sampling-only: its ODE is a one-shot
        map from noise to a bond-electron matrix, with no sequential factorisation
        to search over, so there is nothing for a beam to extend.
    ranking : str
        How the generated candidates are ordered; a key of :data:`_MERGE`.
        Independent of ``decode``, so generation and ordering can be varied
        separately.  ``flower`` is frequency-only: every ODE draw leaves
        indistinguishable from every other, so it has no per-candidate score to
        order by -- precisely the deficiency ``flower_discrete`` was built to
        remove.
    rank_length_penalty : float
        ``alpha`` of :func:`_penalised`, the length correction the ``"marginal"``
        rule applies before summing.  Read by that rule only.
    filter_draws : int
        Chains a model of :class:`models.recon.MappedCandidates` draws per step
        when it keeps only the candidates that pass the checks of the paper's
        metrics, and ``0`` for no filter.
    monitor : str
        Metric to monitor for early stopping and checkpointing.
    patience : int
        Early stopping patience in epochs.
    schedule : str
        Learning-rate schedule: ``"cosine"`` (linear warmup then cosine decay to
        ``min_lr_ratio``) or ``"noam"`` (warmup then inverse-sqrt decay).
    min_lr_ratio : float
        Cosine-schedule floor as a fraction of the peak learning rate.
    val_predict_batches : int
        Number of validation batches on which to run full ``predict`` each epoch
        to report validation Top-1 accuracy and validity in the progress bar.
        ``0`` disables it (only ``val_loss`` is shown).  Prediction is beam
        search / ODE integration, so it is capped to a handful of batches to keep
        validation cheap while still tracking the metric the run actually targets.
    val_predict_samples : int
        Beam width / number of samples used for the validation Top-1 probe.
    """

    def __init__(
        self,
        lr: float = 3e-4,
        warmup_steps: int = 4000,
        weight_decay: float = 1e-4,
        eps: float = 1e-8,
        beta1: float = 0.9,
        beta2: float = 0.98,
        num_eval_samples: int = 10,
        decode: str = "beam",
        ranking: str = "score",
        rank_length_penalty: float = 0.6,
        filter_draws: int = 0,
        monitor: str = "val_loss",
        patience: int = 10,
        schedule: str = "cosine",
        min_lr_ratio: float = 0.1,
        val_predict_batches: int = 8,
        val_predict_samples: int = 10,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()

    @property
    def model_name(self) -> str:
        """Subclasses set this to their registry key."""
        return "base"

    @property
    def aggregate(self) -> str:
        """How duplicate candidates combine, per the configured ranking rule.

        Under ``"score"`` duplicates keep their best score, so candidates are
        ordered by the model's own estimate of them.  Under ``"frequency"`` every
        candidate enters weighted 1.0 and duplicates sum, so candidates are ordered
        by how often the model produced them -- the rule FlowER uses, and the only
        one available to a model that scores no candidate individually.  Under
        ``"marginal"`` duplicates are summed in probability rather than maximised
        over, after each trajectory's log-probability is length-penalised: see
        :data:`_MERGE`.

        Ranking is deliberately independent of :attr:`decode`.  Tying the two
        would confound *how candidates are generated* with *how they are ordered*,
        and would force a model that computes a real per-candidate likelihood to
        throw it away and count draws instead.
        """
        return self.hparams.ranking

    def build_vocab(self, steps: list[tuple[str, str, str]]) -> None:
        """Optionally build a token vocabulary from training data.

        Sequence and language models override this; matrix/graph models leave
        it as a no-op.

        Parameters
        ----------
        steps : list of (reactant, product, seq_idx)
            Training steps to scan.
        """

    def extra_state(self) -> dict:
        """Return extra non-parameter state (e.g. vocabularies) to checkpoint."""
        return {}

    def load_extra_state(self, state: dict) -> None:
        """Restore extra non-parameter state from a checkpoint.

        Parameters
        ----------
        state : dict
            State dict previously returned by :meth:`extra_state`.
        """

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Inject extra state into the Lightning checkpoint."""
        checkpoint["extra_state"] = self.extra_state()

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Restore extra state from the Lightning checkpoint.

        Called before the state dict is applied, so HuggingFace models that
        need to be constructed first (MechLM subclasses) are ready in time.

        Parameters
        ----------
        checkpoint : dict
            Raw Lightning checkpoint dict.
        """
        if "extra_state" in checkpoint:
            self.load_extra_state(checkpoint["extra_state"])

    @abc.abstractmethod
    def training_loss(self, batch: dict) -> torch.Tensor:
        """Compute the scalar training loss for one batch.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """

    @abc.abstractmethod
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Generate ranked product predictions for each step in the batch.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch.
        num_samples : int
            Number of independent samples or beams to generate.

        Returns
        -------
        list of StepResult
            One result per step in the batch.
        """

    def predict_mapped(self, batch: dict, num_samples: int) -> list[list[tuple[str, float]]]:
        """Ranked atom-mapped product predictions, for recursive pathway rollout.

        A rollout feeds a predicted product back in as the next step's reactant, so
        the prediction has to carry the atom map every reactant consumer indexes
        through.  Models that rebuild their product from the reactant template
        inherit that map and override this with the cheaper path; a model that
        generates free SMILES has its output remapped, which costs one extra parse
        and is lossless because a step never refers to the previous step's map.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch.
        num_samples : int
            Candidate budget.

        Returns
        -------
        list of list of (str, float)
            Per step, the ranked ``(mapped_smiles, score)`` candidates.
        """
        return [
            [(remap_smiles(smiles), score) for smiles, score in result.ranked]
            for result in self.predict(batch, num_samples)
        ]

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Compute training loss on a pre-collated batch.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch from the DataLoader.
        batch_idx : int
            Batch index (unused).

        Returns
        -------
        torch.Tensor
            Scalar training loss.
        """
        return self.training_loss(batch)

    def on_validation_epoch_start(self) -> None:
        """Reset the per-epoch validation Top-1 / validity accumulators."""
        self._val_hits = 0
        self._val_valid = 0.0
        self._val_count = 0

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        """Log validation loss and, on a few batches, Top-1 accuracy and validity.

        ``val_loss`` (the early-stopping / checkpoint monitor) is computed on every
        batch.  On the first ``val_predict_batches`` batches the model additionally
        runs its full ``predict`` so the progress bar shows the validation Top-1
        accuracy and product validity — the metrics the run actually targets —
        alongside the loss, without paying the full test-set decode cost each epoch.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch.
        batch_idx : int
            Batch index; gates the (expensive) prediction probe.
        """
        loss = self.training_loss(batch)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True, on_epoch=True, on_step=False, batch_size=len(batch["reactants"]))
        if batch_idx < self.hparams.val_predict_batches:
            results = self.predict(batch, self.hparams.val_predict_samples)
            for canonical_product, result in zip(batch["canonical_products"], results):
                self._val_hits += int(bool(result.ranked) and result.ranked[0][0] == canonical_product)
                self._val_valid += sum(1 for s in result.attempts if s) / len(result.attempts)
                self._val_count += 1

    def on_validation_epoch_end(self) -> None:
        """Log the epoch's validation Top-1 accuracy and validity to the progress bar."""
        if self._val_count > 0:
            self.log("val_top1", self._val_hits / self._val_count, prog_bar=True, sync_dist=True)
            self.log("val_validity", self._val_valid / self._val_count, prog_bar=True, sync_dist=True)

    def on_test_epoch_start(self) -> None:
        """Initialize per-test-epoch accumulators."""
        self._test_evals: list[StepEval] = []

    def test_step(self, batch: dict, batch_idx: int) -> None:
        """Run predict and accumulate StepEval records for the full test split.

        Parameters
        ----------
        batch : dict
            Collated, on-device batch.
        batch_idx : int
            Batch index (unused).
        """
        results = self.predict(batch, self.hparams.num_eval_samples)
        for reactant, canonical_product, seq_idx, result in zip(
            batch["reactants"], batch["canonical_products"], batch["seq_idxs"], results
        ):
            self._test_evals.append(
                StepEval(
                    seq_idx=seq_idx,
                    reactant=reactant,
                    gt_product=canonical_product,
                    ranked=[smi for smi, _ in result.ranked],
                    attempts=result.attempts,
                )
            )

    def on_test_epoch_end(self) -> None:
        """Compute and log final metrics over the full test split."""
        metrics = compute_metrics(self._test_evals)
        self._test_metrics = metrics
        self.log("test_step_acc_top1", metrics["step_accuracy"][0], prog_bar=True)
        self.log("test_validity", metrics["validity_micro_meank"], prog_bar=True)
        self.log("test_electron", metrics["electron_micro_meank"], prog_bar=True)

    def configure_optimizers(self) -> dict:
        """Configure AdamW with the per-step warmup+cosine (or Noam) schedule.

        Returns
        -------
        dict
            Lightning optimizer+scheduler config with step-level updates.
        """
        hp = self.hparams
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=hp.lr,
            betas=(hp.beta1, hp.beta2),
            eps=hp.eps,
            weight_decay=hp.weight_decay,
        )
        total_steps = int(self.trainer.estimated_stepping_batches)
        lr_lambda = (
            (lambda step: warmup_cosine(step, hp.warmup_steps, total_steps, hp.min_lr_ratio))
            if hp.schedule == "cosine"
            else (lambda step: noam_lambda(step, hp.warmup_steps))
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
