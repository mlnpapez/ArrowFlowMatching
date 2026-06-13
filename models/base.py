"""Base class for all mechanistic models, built on PyTorch Lightning.

Every model exposes the same four-method contract (``collate``, ``training_loss``,
``predict``, ``build_vocab``) and inherits Lightning's training loop, early
stopping, checkpointing, mixed precision, and distributed strategy for free.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass
from typing import Callable

import lightning.pytorch as pl
import torch
from torch import nn

from data import MechStep
from utils import StepEval, compute_metrics, move_batch

#: A ranked list of ``(product_smiles, score)`` candidates for one step.
Prediction = list[tuple[str, float]]


@dataclass
class StepResult:
    """Per-step prediction summary used by the evaluation engine.

    Attributes
    ----------
    ranked : list of (str, float)
        Unique valid product SMILES with aggregated scores, sorted descending.
    n_total : int
        Number of candidates attempted.
    n_valid : int
        Number of valid attempts.
    """

    ranked: Prediction
    n_total: int
    n_valid: int


def make_step_result(
    candidates: list[tuple[str, float]], n_total: int, aggregate: str = "sum"
) -> StepResult:
    """Aggregate raw candidates into a StepResult.

    Parameters
    ----------
    candidates : list of (str, float)
        Raw per-attempt ``(smiles, score)`` pairs.
    n_total : int
        Total number of attempts.
    aggregate : str
        ``"sum"`` for sampling models or ``"max"`` for beam models.

    Returns
    -------
    StepResult
        Aggregated, ranked result.
    """
    valid = [(s, sc) for s, sc in candidates if s]
    scores: dict[str, float] = {}
    for smiles, score in valid:
        if smiles in scores:
            scores[smiles] = scores[smiles] + score if aggregate == "sum" else max(scores[smiles], score)
        else:
            scores[smiles] = score
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return StepResult(ranked=ranked, n_total=n_total, n_valid=len(valid))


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
    monitor : str
        Metric to monitor for early stopping and checkpointing.
    patience : int
        Early stopping patience in epochs.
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
        monitor: str = "val_loss",
        patience: int = 10,
    ):
        super().__init__()
        self.save_hyperparameters()

    @property
    def model_name(self) -> str:
        """Subclasses set this to their registry key."""
        return "base"

    def build_vocab(self, steps: list[MechStep]) -> None:
        """Optionally build a token vocabulary from training data.

        Sequence and language models override this; matrix/graph models leave
        it as a no-op.

        Parameters
        ----------
        steps : list of MechStep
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
    def collate(self, steps: list[MechStep]) -> dict:
        """Turn a list of MechStep objects into a batch of tensors.

        Parameters
        ----------
        steps : list of MechStep
            A batch of elementary steps.

        Returns
        -------
        dict
            Tensor batch ready for ``training_loss`` or ``predict``.
        """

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

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: list[MechStep], batch_idx: int) -> torch.Tensor:
        """Collate and compute training loss.

        Parameters
        ----------
        batch : list of MechStep
            Raw step list from the DataLoader (collate_fn=list).
        batch_idx : int
            Batch index (unused).

        Returns
        -------
        torch.Tensor
            Scalar training loss.
        """
        collated = move_batch(self.collate(batch), self.device)
        return self.training_loss(collated)

    def validation_step(self, batch: list[MechStep], batch_idx: int) -> None:
        """Log validation loss for early stopping.

        Parameters
        ----------
        batch : list of MechStep
            Raw step list.
        batch_idx : int
            Batch index (unused).
        """
        collated = move_batch(self.collate(batch), self.device)
        loss = self.training_loss(collated)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True, on_epoch=True, on_step=False, batch_size=len(batch))

    def on_test_epoch_start(self) -> None:
        """Initialize per-test-epoch accumulators."""
        self._test_evals: list[StepEval] = []

    def test_step(self, batch: list[MechStep], batch_idx: int) -> None:
        """Run predict and accumulate StepEval records for the full test split.

        Parameters
        ----------
        batch : list of MechStep
            Raw step list.
        batch_idx : int
            Batch index (unused).
        """
        from chem import canonical_match_smiles
        collated = move_batch(self.collate(batch), self.device)
        results = self.predict(collated, self.hparams.num_eval_samples)
        for step, result in zip(batch, results):
            self._test_evals.append(
                StepEval(
                    seq_idx=step.seq_idx,
                    reactant=step.reactant,
                    gt_product=canonical_match_smiles(step.product),
                    ranked=[smi for smi, _ in result.ranked],
                    n_total=result.n_total,
                    n_valid=result.n_valid,
                )
            )

    def on_test_epoch_end(self) -> None:
        """Compute and log final metrics over the full test split."""
        metrics = compute_metrics(self._test_evals)
        self._test_metrics = metrics
        self.log("test_step_acc_top1", metrics["step_accuracy"][0], prog_bar=True)
        self.log("test_validity", metrics["validity"], prog_bar=True)
        self.log("test_electron", metrics["electron"], prog_bar=True)

    def configure_optimizers(self) -> dict:
        """Configure AdamW optimizer with Noam learning-rate schedule.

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
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: noam_lambda(step, hp.warmup_steps),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
