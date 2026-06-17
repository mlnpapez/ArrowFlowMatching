"""MechLLaMa: a LLaMa decoder that predicts mechanisms as MechSMILES (ChRIMP).

Bug fix vs original: ``self.model.gradient_checkpointing_enable()`` is called in
``_init_hf``.  Without it the LLaMa SDPA attention OOMed on long sequences
(``torch.OutOfMemoryError`` in ``sdpa_attention_forward``).

https://arxiv.org/pdf/2512.05722
https://github.com/schwallergroup/ChRIMP

"""

from __future__ import annotations

from transformers.models.llama import LlamaConfig, LlamaForCausalLM

from models.mech_common import MechLM


class MechLlama(MechLM):
    """LLaMa decoder-only MechSMILES model.

    Parameters
    ----------
    hidden_size, intermediate_size, num_attention_heads, num_hidden_layers : int
        LLaMa architecture hyperparameters.
    rope_theta : float
        RoPE base frequency.
    max_new_tokens : int
        Maximum number of generated move-string tokens.
    """

    is_decoder_only = True
    #: SDPA flash attention makes attention memory O(L), so Llama tolerates a
    #: higher character cap than the eager-attention T5.
    max_seq_len = 2048

    def __init__(
        self,
        hidden_size: int = 512,
        intermediate_size: int = 512,
        num_attention_heads: int = 4,
        num_hidden_layers: int = 6,
        rope_theta: float = 8192.0,
        max_new_tokens: int = 128,
        **kwargs,
    ):
        super().__init__(max_new_tokens=max_new_tokens, **kwargs)
        self._hidden_size = hidden_size
        self._intermediate_size = intermediate_size
        self._num_attention_heads = num_attention_heads
        self._num_hidden_layers = num_hidden_layers
        self._rope_theta = rope_theta

    @property
    def model_name(self) -> str:
        return "mechllama"

    def _init_hf(self, vocab_size: int) -> None:
        """Instantiate the LLaMa backbone and enable gradient checkpointing.

        Parameters
        ----------
        vocab_size : int
            Character vocabulary size.
        """
        config = LlamaConfig(
            hidden_size=self._hidden_size,
            intermediate_size=self._intermediate_size,
            num_attention_heads=self._num_attention_heads,
            num_hidden_layers=self._num_hidden_layers,
            rope_theta=self._rope_theta,
            vocab_size=vocab_size,
            pad_token_id=self.vocab.pad_id,
            eos_token_id=self.vocab.eos_id,
        )
        # SDPA gives flash-attention kernels: O(L) memory and faster than eager.
        self.model = LlamaForCausalLM._from_config(config, attn_implementation="sdpa")
        # Recompute activations during backward instead of storing them;
        # halves peak memory at the cost of one extra forward pass per layer.
        self.model.gradient_checkpointing_enable()
