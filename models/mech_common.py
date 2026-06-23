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
    encode_moves,
    extract_changes,
    mol_from_mapped_smiles,
    parse_moves,
    product_smiles_from_be,
    tokenize_smiles,
)
from models.base import BaseMechModel, StepResult, make_step_result
from models.recon import reconstruct
from models.utils import _pad

_VOCAB_SAMPLE = 20000  #: Number of steps scanned to build the token vocab.
_EVAL_CHUNK = 32       #: Reactants per generate() call; limits beam×batch KV-cache memory.


class MechVocab:
    """Atom-level vocabulary for mapped SMILES reactants and move strings.

    Replaces the former character-level vocabulary.  Reactants are split with the
    Schwaller SMILES tokenizer (:func:`chem.tokenize_smiles`), so a whole mapped
    atom such as ``[C:39]`` is a single token instead of seven characters; this
    shortens reactant sequences ~3.3× (measured), which cuts the per-step encode
    cost and — for the eager-attention T5 whose memory grows with ``L²`` —
    collapses the attention footprint enough to drop gradient checkpointing.
    Move strings are whitespace-tokenised (``B 12 40 -1`` → four tokens) and
    reproduced verbatim by :meth:`decode_moves`, so :func:`chem.parse_moves`
    inverts them unchanged.

    Parameters
    ----------
    tokens : list of str
        Sorted unique content tokens.
    """

    PAD, BOS, EOS, SEP = "<pad>", "<bos>", "<eos>", "<sep>"

    def __init__(self, tokens: list[str]):
        self.itos = [self.PAD, self.BOS, self.EOS, self.SEP, *tokens]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.sep_id = 0, 1, 2, 3

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def from_steps(cls, reactants, move_strings) -> "MechVocab":
        """Build a vocabulary from reactant SMILES and move strings."""
        tokens: set[str] = set()
        for reactant in reactants:
            tokens.update(tokenize_smiles(reactant))
        for moves in move_strings:
            tokens.update(moves.split())
        return cls(sorted(tokens))

    def encode_tokens(self, tokens: list[str]) -> list[int]:
        """Map pre-split atom-level tokens to ids (no special tokens)."""
        return [self.stoi[t] for t in tokens if t in self.stoi]

    def encode_smiles(self, smiles: str) -> list[int]:
        """Encode a reactant SMILES to atom-level token ids (no special tokens)."""
        return self.encode_tokens(tokenize_smiles(smiles))

    def encode_moves(self, moves: str) -> list[int]:
        """Encode a move string to token ids (no special tokens)."""
        return [self.stoi[t] for t in moves.split() if t in self.stoi]

    def decode_moves(self, ids: list[int]) -> str:
        """Decode ids back to a space-joined move string, dropping special tokens.

        Parameters
        ----------
        ids : list of int
            Token ids.

        Returns
        -------
        str
            Decoded move string (whitespace-separated tokens).
        """
        specials = {self.pad_id, self.bos_id, self.eos_id, self.sep_id}
        return " ".join(self.itos[i] for i in ids if i not in specials)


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
    #: Hard cap on atom-level token sequence length. With the atom-level
    #: tokenizer the longest reactant is ~1600 tokens, so this cap effectively
    #: never truncates while still bounding the O(L) (Llama/SDPA) or O(L²)
    #: (T5/eager) attention cost of any outlier batch.
    max_seq_len: int = 2048

    def __init__(self, max_new_tokens: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.max_new_tokens = max_new_tokens
        self.vocab: MechVocab | None = None
        self.model = None

    @abc.abstractmethod
    def _init_hf(self, vocab_size: int) -> None:
        """Create ``self.model`` (a HuggingFace model) for the given vocab size."""

    def build_vocab(self, steps: list[tuple[str, str, str]]) -> None:
        sample = steps[:_VOCAB_SAMPLE]
        reactants, move_strings = [], []
        for reactant, product, _ in sample:
            reactants.append(reactant)
            rbe = be_matrix_from_smiles(reactant)
            pbe = rbe if reactant == product else be_matrix_from_smiles(product)
            move_strings.append(encode_moves(extract_changes(rbe, pbe)))
        self.vocab = MechVocab.from_steps(reactants, move_strings)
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
        self.vocab = MechVocab(state["vocab_itos"][4:])
        self._init_hf(len(self.vocab))

    def training_loss(self, batch: dict) -> torch.Tensor:
        sources = [self.vocab.encode_tokens(t) for t in batch["reactant_tokens"]]
        targets = [self.vocab.encode_moves(ms) for ms in batch["move_strings"]]
        limit = self.max_seq_len
        if self.is_decoder_only:
            # Truncate the reactant *source*, never the target: a reactant longer
            # than ``max_seq_len`` would otherwise push the whole target out of the
            # right-truncated window, leaving an all-``-100`` label row whose
            # cross-entropy is NaN. The bucket sampler groups the longest reactants
            # into the same batch, so such rows fill entire batches and the NaN
            # propagates to every weight.
            tgts = [tgt[: limit - 3] for tgt in targets]
            srcs = [src[: limit - len(tgt) - 3] for src, tgt in zip(sources, tgts)]
            seqs = [
                [self.vocab.bos_id, *src, self.vocab.sep_id, *tgt, self.vocab.eos_id]
                for src, tgt in zip(srcs, tgts)
            ]
            prompt_lens = [len(src) + 2 for src in srcs]
            input_ids = _pad(seqs, self.vocab.pad_id).to(self.device)
            labels = input_ids.clone()
            for k, plen in enumerate(prompt_lens):
                labels[k, :plen] = -100
            labels[input_ids == self.vocab.pad_id] = -100
        else:
            input_ids = _pad(
                [[*src[: limit - 1], self.vocab.eos_id] for src in sources], self.vocab.pad_id
            ).to(self.device)
            labels = _pad(
                [[*tgt[: limit - 1], self.vocab.eos_id] for tgt in targets], self.vocab.pad_id
            ).to(self.device)
            labels[labels == self.vocab.pad_id] = -100
        attention_mask = (input_ids != self.vocab.pad_id).long()
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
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
        reactants = batch["reactants"]
        results: list[StepResult] = []
        for start in range(0, len(reactants), _EVAL_CHUNK):
            chunk = reactants[start : start + _EVAL_CHUNK]
            input_ids, attention_mask, prompt_width = self._generation_inputs(chunk)
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=num_samples,
                num_return_sequences=num_samples,
                max_new_tokens=self.max_new_tokens,
                # Stop each beam group once ``num_beams`` finished hypotheses
                # exist instead of always running to ``max_new_tokens``: move
                # strings terminate early (EOS), so the default heuristic
                # (``early_stopping=False``) wastes most of the decode budget
                # padding already-complete beams.
                early_stopping=True,
                # KV-cache is the default but gradient_checkpointing_enable left
                # the warning path in play; make the fast decode path explicit.
                use_cache=True,
                pad_token_id=self.vocab.pad_id,
                eos_token_id=self.vocab.eos_id,
            )
            generated = generated.view(len(chunk), num_samples, -1)
            chunk_mols, chunk_matrices, chunk_scores = [], [], []
            for bi, reactant in enumerate(chunk):
                reactant_mol = mol_from_mapped_smiles(reactant)
                reactant_be = be_matrix_from_smiles(reactant)
                size = reactant_be.shape[0]
                matrices, scores = [], []
                for k in range(num_samples):
                    ids = generated[bi, k].tolist()[prompt_width:]
                    changes = parse_moves(self.vocab.decode_moves(ids))
                    # Generated move strings can name atom indices outside the
                    # reactant; keep only valid (non-negative, in-range) atoms so
                    # apply_changes never indexes the BE matrix out of bounds.
                    changes.bonds = [(i, j, d) for i, j, d in changes.bonds if 0 <= i < size and 0 <= j < size]
                    changes.lone = [(i, d) for i, d in changes.lone if 0 <= i < size]
                    matrices.append(apply_changes(reactant_be, changes))
                    scores.append(float(num_samples - k))
                chunk_mols.append(reactant_mol)
                chunk_matrices.append(matrices)
                chunk_scores.append(scores)
            for candidates in reconstruct(chunk_mols, chunk_matrices, chunk_scores, product_smiles_from_be):
                results.append(make_step_result(candidates, num_samples, aggregate="max"))
        return results

    def _generation_inputs(
        self, reactants: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        sources = [self.vocab.encode_smiles(r) for r in reactants]
        device = next(self.model.parameters()).device
        limit = self.max_seq_len
        if self.is_decoder_only:
            # Mirror training truncation: bos + src + sep + (<=max_new_tokens
            # generated) must stay within the trained window. Feeding the full
            # ~4000-char reactant runs the prompt past the trained positions
            # (RoPE degrades, the "exceeded max length" warning fires) and pays a
            # quadratic prefill on tokens the model never saw during training.
            sources = [src[: limit - self.max_new_tokens - 2] for src in sources]
            prompts = [[self.vocab.bos_id, *src, self.vocab.sep_id] for src in sources]
            width = max(len(p) for p in prompts)
            input_ids = torch.tensor(
                [[self.vocab.pad_id] * (width - len(p)) + p for p in prompts],
                dtype=torch.long,
                device=device,
            )
            attention_mask = (input_ids != self.vocab.pad_id).long()
            return input_ids, attention_mask, width
        # Mirror training truncation of the encoder source (src[: limit - 1] +
        # eos): the full reactant would otherwise drive an oversized O(L²) eager
        # encoder pass on tokens the model never saw at train time.
        sources = [src[: limit - 1] for src in sources]
        width_src = max(len(src) for src in sources)
        input_ids = torch.tensor(
            [
                [*src, self.vocab.eos_id] + [self.vocab.pad_id] * (width_src - len(src))
                for src in sources
            ],
            dtype=torch.long,
            device=device,
        )
        attention_mask = (input_ids != self.vocab.pad_id).long()
        return input_ids, attention_mask, 0
