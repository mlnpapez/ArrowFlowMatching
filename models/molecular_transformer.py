"""Molecular Transformer: SMILES-to-SMILES sequence baseline (Schwaller et al.).

https://arxiv.org/pdf/1811.02633
https://github.com/pschwllr/MolecularTransformer

"""

from __future__ import annotations

import torch
from torch import nn

from arrow_flow_matching.chem import SmilesVocab, represent
from arrow_flow_matching.ranking import Score, StepResult, make_step_result
from models.base import BaseMechModel
from arrow_flow_matching.recon import canonicalize
from models.utils import SmilesDecoder, TokenEmbedding, _pad, cached_beam_search

_EVAL_CHUNK = 64  #: inputs per cached beam-search call; bounds the KV-cache footprint
_VOCAB_SAMPLE = 50000  #: steps scanned to build the SMILES vocab (the token alphabet saturates long before this, so a sample replaces the multi-minute RDKit pass over all ~2M steps at startup)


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

    def build_vocab(self, steps: list[tuple[str, str, str]]) -> None:
        texts = []
        for reactant, product, _ in steps[:_VOCAB_SAMPLE]:
            texts.append(represent(reactant))
            texts.append(represent(product))
        self.vocab = SmilesVocab.from_smiles_iter(t for t in texts if t)

    def extra_state(self) -> dict:
        return {"vocab_itos": self.vocab.itos}

    def load_extra_state(self, state: dict) -> None:
        self.vocab = SmilesVocab(state["vocab_itos"][4:])

    def _encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the encoder, returning ``(memory, memory_pad_mask)``."""
        pad_mask = src == self.vocab.pad_id
        memory = self.encoder(self.src_embedding(src), src_key_padding_mask=pad_mask)
        return memory, pad_mask

    def _source_ids(self, reactants: list[str]) -> torch.Tensor:
        """Encode reactant SMILES into a padded ``(B, L)`` source tensor.

        A reactant that tokenises to nothing falls back to BOS.  A
        row of pure padding is masked at every position, so the decoder's
        cross-attention attends over an all-masked memory and yields NaN, which
        surfaces much later as a device-side assert inside ``multinomial``.  No
        recorded reactant is empty, but rollout states are model-generated and can
        represent to the empty string, so the case is reachable during pathway
        rollout even though it never arises in a single-step test pass.

        Parameters
        ----------
        reactants : list of str
            Reactant representations, one per step.

        Returns
        -------
        torch.Tensor
            ``(B, L)`` padded token ids on the model's device.
        """
        return _pad(
            [self.vocab.encode(r, add_bos_eos=False) or [self.vocab.bos_id] for r in reactants],
            self.vocab.pad_id,
        ).to(self.device)

    def training_loss(self, batch: dict) -> torch.Tensor:
        pad = self.vocab.pad_id
        src = self._source_ids(batch["repr_reactants"])
        tgt = _pad([self.vocab.encode(p) for p in batch["repr_products"]], pad).to(self.device)
        memory, pad_mask = self._encode(src)
        logp = self.decoder(tgt[:, :-1], memory, pad_mask, tgt[:, :-1] == pad)
        return nn.functional.nll_loss(
            logp.reshape(-1, logp.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=pad
        )

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int) -> list[StepResult]:
        src = self._source_ids(batch["repr_reactants"])
        memory, pad_mask = self._encode(src)
        beam = num_samples
        sampling = self.hparams.decode == "sample"
        vocab = self.vocab
        results: list[StepResult] = []
        for start in range(0, memory.size(0), _EVAL_CHUNK):
            mem = memory[start : start + _EVAL_CHUNK]
            pm = pad_mask[start : start + _EVAL_CHUNK]
            # Products share the reactant's atoms, so a product is never more than
            # ~1.4x the source token length, and capping generation there keeps the
            # decoder from running far past any realisable product.
            gen_len = min(self.max_len, int(1.5 * int((~pm).sum(-1).max())) + 16)
            beams = cached_beam_search(
                self.decoder, mem, pm, len(vocab), beam,
                vocab.bos_id, vocab.eos_id, vocab.pad_id, gen_len, sampling=sampling,
            )
            decoded = [[vocab.decode(tokens) for tokens, _ in per_input] for per_input in beams]
            # Both decoders accumulate a real sequence log-probability, so the
            # score is kept whichever one produced the candidate; the ranking rule
            # decides whether it is used, whether the duplicates are counted
            # instead, or whether the token count it is reported with normalises it.
            scores = [
                [Score(score, len(tokens)) for tokens, score in per_input]
                for per_input in beams
            ]
            for canon, scs in zip(canonicalize(decoded), scores):
                results.append(
                    make_step_result(
                        list(zip(canon, scs)),
                        aggregate=self.aggregate,
                        length_penalty=self.hparams.rank_length_penalty,
                        budget=num_samples,
                    )
                )
        return results
