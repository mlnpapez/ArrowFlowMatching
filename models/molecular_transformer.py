"""Molecular Transformer: SMILES-to-SMILES sequence baseline (Schwaller et al.)."""

from __future__ import annotations

import torch
from torch import nn

from chem import SmilesVocab, canonical_match_smiles, represent, tokenize_smiles
from data import MechStep
from models.base import BaseMechModel, StepResult, make_step_result
from models.layers import SmilesDecoder, TokenEmbedding, beam_search


def _pad(sequences: list[list[int]], pad_id: int) -> torch.Tensor:
    """Right-pad id sequences into a ``(B, L_max)`` long tensor."""
    length = max(len(s) for s in sequences)
    return torch.tensor([s + [pad_id] * (length - len(s)) for s in sequences], dtype=torch.long)


class MolecularTransformer(BaseMechModel):
    """Encoder-decoder SMILES transformer for single-step product prediction.

    Parameters
    ----------
    vocab_size : int
        Maximum vocabulary size.
    dim, heads, enc_layers, dec_layers, d_ff, dropout : int / float
        Transformer hyperparameters.
    max_len : int
        Maximum generated SMILES length at inference.
    """

    def __init__(
        self,
        vocab_size: int = 1024,
        dim: int = 256,
        heads: int = 8,
        enc_layers: int = 4,
        dec_layers: int = 4,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 512,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.vocab: SmilesVocab | None = None
        self.src_embedding = TokenEmbedding(vocab_size, dim, pad_id=0)
        enc_layer = nn.TransformerEncoderLayer(
            dim, heads, d_ff, dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers)
        self.decoder = SmilesDecoder(vocab_size, dim, heads, dec_layers, d_ff, dropout, pad_id=0)

    @property
    def model_name(self) -> str:
        return "molecular_transformer"

    def build_vocab(self, steps: list[MechStep]) -> None:
        """Build the SMILES token vocabulary from training data.

        Parameters
        ----------
        steps : list of MechStep
            Training steps to scan.
        """
        texts = []
        for step in steps:
            texts.append(represent(step.reactant))
            texts.append(represent(step.product))
        self.vocab = SmilesVocab.from_smiles_iter(t for t in texts if t)

    def extra_state(self) -> dict:
        return {"vocab_itos": self.vocab.itos}

    def load_extra_state(self, state: dict) -> None:
        self.vocab = SmilesVocab(state["vocab_itos"][4:])

    def collate(self, steps: list[MechStep]) -> dict:
        """Featurize steps into source and target SMILES token id tensors.

        Parameters
        ----------
        steps : list of MechStep
            Batch of elementary steps.

        Returns
        -------
        dict
            Batch with ``src`` and ``tgt`` token id tensors.
        """
        pad = self.vocab.pad_id
        src = [self.vocab.encode(represent(s.reactant), add_bos_eos=False) or [pad] for s in steps]
        tgt = [self.vocab.encode(represent(s.product)) for s in steps]
        return {"src": _pad(src, pad), "tgt": _pad(tgt, pad), "steps": steps}

    def _encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the encoder, returning ``(memory, memory_pad_mask)``."""
        pad_mask = src == self.vocab.pad_id
        memory = self.encoder(self.src_embedding(src), src_key_padding_mask=pad_mask)
        return memory, pad_mask

    def training_loss(self, batch: dict) -> torch.Tensor:
        """NLL loss over teacher-forced target SMILES.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar NLL loss.
        """
        src, tgt = batch["src"], batch["tgt"]
        memory, pad_mask = self._encode(src)
        logp = self.decoder(tgt[:, :-1], memory, pad_mask, tgt[:, :-1] == self.vocab.pad_id)
        return nn.functional.nll_loss(
            logp.reshape(-1, logp.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=self.vocab.pad_id
        )

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Beam-search SMILES decoding.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Beam width.

        Returns
        -------
        list of StepResult
            One result per step.
        """
        src = batch["src"]
        memory, pad_mask = self._encode(src)
        beam = num_samples
        memory_exp = memory.repeat_interleave(beam, dim=0)
        pad_exp = pad_mask.repeat_interleave(beam, dim=0)

        def step_fn(seqs: torch.Tensor) -> torch.Tensor:
            logits = self.decoder(seqs, memory_exp, pad_exp)
            logits[..., len(self.vocab):] = float("-inf")
            return logits

        beams = beam_search(
            step_fn, src.size(0), beam, self.vocab.bos_id, self.vocab.eos_id,
            self.vocab.pad_id, self.max_len, src.device,
        )
        results: list[StepResult] = []
        for per_input in beams:
            candidates = [(canonical_match_smiles(self.vocab.decode(tokens)), score) for tokens, score in per_input]
            results.append(make_step_result(candidates, beam, aggregate="max"))
        return results
