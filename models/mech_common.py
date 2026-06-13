"""Shared machinery for the MechSMILES language models (ChRIMP).

Both architectures (T5 encoder-decoder and LLaMa decoder) share input/target
construction, tokenization and decoding, which live here so each model file
only declares the HuggingFace backbone.
"""

from __future__ import annotations

import abc

import torch

from chem import (
    apply_changes,
    be_matrix_from_smiles,
    canonical_match_smiles,
    encode_moves,
    extract_changes,
    mol_from_mapped_smiles,
    parse_moves,
    product_from_be_matrix,
)
from data import MechStep
from models.base import BaseMechModel, StepResult, make_step_result

_VOCAB_SAMPLE = 20000  #: Number of steps scanned to build the char vocab.


class CharVocab:
    """Character-level vocabulary for mapped SMILES and move strings.

    Parameters
    ----------
    chars : list of str
        Sorted unique content characters.
    """

    PAD, BOS, EOS, SEP = "<pad>", "<bos>", "<eos>", "<sep>"

    def __init__(self, chars: list[str]):
        self.itos = [self.PAD, self.BOS, self.EOS, self.SEP, *chars]
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.sep_id = 0, 1, 2, 3

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def from_texts(cls, texts) -> "CharVocab":
        """Build a vocabulary from an iterable of strings."""
        chars: set[str] = set()
        for text in texts:
            chars.update(text)
        return cls(sorted(chars))

    def encode(self, text: str) -> list[int]:
        """Encode a string to character ids (no special tokens).

        Parameters
        ----------
        text : str
            Input string.

        Returns
        -------
        list of int
            Character ids for known characters.
        """
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        """Decode ids back to a string, dropping special tokens.

        Parameters
        ----------
        ids : list of int
            Character ids.

        Returns
        -------
        str
            Decoded string.
        """
        specials = {self.pad_id, self.bos_id, self.eos_id, self.sep_id}
        return "".join(self.itos[i] for i in ids if i not in specials)


class MechLM(BaseMechModel):
    """Base class for the MechSMILES sequence models.

    Subclasses implement :meth:`_init_hf` to create the HuggingFace backbone
    once the vocabulary size is known.

    Parameters
    ----------
    is_decoder_only : bool
        ``True`` for the LLaMa decoder, ``False`` for the T5 encoder-decoder.
    max_new_tokens : int
        Maximum number of move-string tokens to generate.
    """

    is_decoder_only: bool = False

    def __init__(self, max_new_tokens: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.max_new_tokens = max_new_tokens
        self.vocab: CharVocab | None = None
        self.model = None

    @abc.abstractmethod
    def _init_hf(self, vocab_size: int) -> None:
        """Create ``self.model`` (a HuggingFace model) for the given vocab size."""

    def build_vocab(self, steps: list[MechStep]) -> None:
        """Build the character vocabulary from training data.

        Parameters
        ----------
        steps : list of MechStep
            Training steps to scan.
        """
        sample = steps[:_VOCAB_SAMPLE]
        texts = []
        for step in sample:
            texts.append(step.reactant)
            texts.append(encode_moves(self._changes(step)))
        self.vocab = CharVocab.from_texts(texts)
        self._init_hf(len(self.vocab))

    def extra_state(self) -> dict:
        return {"vocab_itos": self.vocab.itos}

    def load_extra_state(self, state: dict) -> None:
        """Reconstruct the HuggingFace backbone with the saved vocabulary size.

        Parameters
        ----------
        state : dict
            State dict from :meth:`extra_state`.
        """
        self.vocab = CharVocab(state["vocab_itos"][4:])
        self._init_hf(len(self.vocab))

    @staticmethod
    def _changes(step: MechStep):
        """Electron movements of a step (empty for terminal steps)."""
        if step.is_terminal:
            return extract_changes(be_matrix_from_smiles(step.reactant), be_matrix_from_smiles(step.reactant))
        return extract_changes(be_matrix_from_smiles(step.reactant), be_matrix_from_smiles(step.product))

    def _pad(self, sequences: list[list[int]]) -> torch.Tensor:
        """Right-pad id sequences to a ``(B, L_max)`` long tensor."""
        length = max(len(s) for s in sequences)
        return torch.tensor(
            [s + [self.vocab.pad_id] * (length - len(s)) for s in sequences], dtype=torch.long
        )

    def collate(self, steps: list[MechStep]) -> dict:
        """Featurize steps into input/label id tensors.

        Parameters
        ----------
        steps : list of MechStep
            Batch of elementary steps.

        Returns
        -------
        dict
            Batch with ``input_ids`` and ``labels``.
        """
        sources = [self.vocab.encode(s.reactant) for s in steps]
        targets = [self.vocab.encode(encode_moves(self._changes(s))) for s in steps]
        if self.is_decoder_only:
            seqs = [
                [self.vocab.bos_id, *src, self.vocab.sep_id, *tgt, self.vocab.eos_id]
                for src, tgt in zip(sources, targets)
            ]
            prompt_lens = [len(src) + 2 for src in sources]
            input_ids = self._pad(seqs)
            labels = input_ids.clone()
            for k, plen in enumerate(prompt_lens):
                labels[k, :plen] = -100
            labels[input_ids == self.vocab.pad_id] = -100
            return {"input_ids": input_ids, "labels": labels, "prompt_lens": prompt_lens, "steps": steps}
        input_ids = self._pad([[*src, self.vocab.eos_id] for src in sources])
        label_seqs = [[*tgt, self.vocab.eos_id] for tgt in targets]
        labels = self._pad(label_seqs)
        labels[labels == self.vocab.pad_id] = -100
        return {"input_ids": input_ids, "labels": labels, "steps": steps}

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Cross-entropy via the HuggingFace model's built-in loss.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Scalar cross-entropy loss.
        """
        attention_mask = (batch["input_ids"] != self.vocab.pad_id).long()
        return self.model(
            input_ids=batch["input_ids"], attention_mask=attention_mask, labels=batch["labels"]
        ).loss

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        """Beam-search MechSMILES generation, then apply electron changes.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.
        num_samples : int
            Beam width / number of return sequences.

        Returns
        -------
        list of StepResult
            One result per step.
        """
        steps = batch["steps"]
        input_ids, attention_mask, prompt_width = self._generation_inputs(steps)
        generated = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_beams=num_samples,
            num_return_sequences=num_samples,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.vocab.pad_id,
            eos_token_id=self.vocab.eos_id,
        )
        generated = generated.view(len(steps), num_samples, -1)
        results: list[StepResult] = []
        for bi, step in enumerate(steps):
            reactant_mol = mol_from_mapped_smiles(step.reactant)
            reactant_be = be_matrix_from_smiles(step.reactant)
            size = reactant_be.shape[0]
            candidates: list[tuple[str, float]] = []
            for k in range(num_samples):
                ids = generated[bi, k].tolist()[prompt_width:]
                changes = parse_moves(self.vocab.decode(ids))
                changes.bonds = [(i, j, d) for i, j, d in changes.bonds if i < size and j < size]
                changes.lone = [(i, d) for i, d in changes.lone if i < size]
                smi, valid = product_from_be_matrix(reactant_mol, apply_changes(reactant_be, changes))
                key = canonical_match_smiles(smi) if valid else ""
                candidates.append((key, float(num_samples - k)))
            results.append(make_step_result(candidates, num_samples, aggregate="max"))
        return results

    def _generation_inputs(self, steps: list[MechStep]) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Build generation-time inputs.

        Parameters
        ----------
        steps : list of MechStep
            Steps to generate for.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor, int)
            ``(input_ids, attention_mask, prompt_width)``
        """
        sources = [self.vocab.encode(s.reactant) for s in steps]
        device = next(self.model.parameters()).device
        if self.is_decoder_only:
            prompts = [[self.vocab.bos_id, *src, self.vocab.sep_id] for src in sources]
            width = max(len(p) for p in prompts)
            input_ids = torch.tensor(
                [[self.vocab.pad_id] * (width - len(p)) + p for p in prompts], dtype=torch.long, device=device
            )
            attention_mask = (input_ids != self.vocab.pad_id).long()
            return input_ids, attention_mask, width
        width_src = max(len(src) for src in sources)
        input_ids = torch.tensor(
            [[*src, self.vocab.eos_id] + [self.vocab.pad_id] * (width_src - len(src)) for src in sources],
            dtype=torch.long,
            device=device,
        )
        attention_mask = (input_ids != self.vocab.pad_id).long()
        return input_ids, attention_mask, 0
