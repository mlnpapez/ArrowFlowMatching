"""MechT5: a T5 encoder-decoder that predicts mechanisms as MechSMILES (ChRIMP).

Bug fix vs original: ``self.model.gradient_checkpointing_enable()`` is called in
``_init_hf``.  Without it the T5 self-attention OOMed on long move strings
(``torch.OutOfMemoryError`` in ``T5Attention.forward``).

https://arxiv.org/pdf/2512.05722
https://github.com/schwallergroup/ChRIMP

"""

from __future__ import annotations

from transformers.models.t5 import T5Config, T5ForConditionalGeneration

from models.mech_common import MechLM


class MechT5(MechLM):
    """T5 encoder-decoder MechSMILES model.

    Parameters
    ----------
    d_model, d_ff, num_heads, num_layers : int
        T5 architecture hyperparameters.
    max_new_tokens : int
        Maximum number of generated move-string tokens.
    """

    is_decoder_only = False
    #: 99% of reactants fit in 2048 chars; the default 1024 truncated a quarter
    #: of the encoder inputs, starving the model of reactant context. The
    #: length-budgeted bucket sampler keeps long-sequence batches small enough to
    #: afford the larger O(L²) eager-attention window.
    max_seq_len = 2048

    def __init__(
        self,
        d_model: int = 512,
        d_ff: int = 1024,
        num_heads: int = 6,
        num_layers: int = 4,
        max_new_tokens: int = 128,
        **kwargs,
    ):
        super().__init__(max_new_tokens=max_new_tokens, **kwargs)
        self._d_model = d_model
        self._d_ff = d_ff
        self._num_heads = num_heads
        self._num_layers = num_layers

    @property
    def model_name(self) -> str:
        return "mecht5"

    def _init_hf(self, vocab_size: int) -> None:
        """Instantiate the T5 backbone and enable gradient checkpointing.

        Parameters
        ----------
        vocab_size : int
            Character vocabulary size.
        """
        config = T5Config(
            d_model=self._d_model,
            d_ff=self._d_ff,
            num_heads=self._num_heads,
            num_layers=self._num_layers,
            vocab_size=vocab_size,
            pad_token_id=self.vocab.pad_id,
            eos_token_id=self.vocab.eos_id,
            decoder_start_token_id=self.vocab.bos_id,
            tie_word_embeddings=False,
        )
        self.model = T5ForConditionalGeneration(config)
        # Recompute activations during backward instead of storing them;
        # halves peak memory at the cost of one extra forward pass per layer.
        self.model.gradient_checkpointing_enable()
