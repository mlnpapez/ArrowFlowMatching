"""MechT5: a T5 encoder-decoder that predicts mechanisms as MechSMILES (ChRIMP).

T5Attention.forward is replaced with an SDPA implementation at import time:
the four eager lines (Q×K^T, += bias, softmax, dropout, ×V) are fused into a
single ``scaled_dot_product_attention`` call.  T5 omits the 1/√d_kv scaling
(the relative-position bias subsumes it), so ``scale=1.0`` is passed explicitly.
SDPA's memory-efficient kernel keeps attention memory O(L) instead of O(L²),
eliminating the need for gradient checkpointing.

https://arxiv.org/pdf/2512.05722
https://github.com/schwallergroup/ChRIMP

"""

from __future__ import annotations

import torch
from transformers.cache_utils import EncoderDecoderCache
from transformers.models.t5 import T5Config, T5ForConditionalGeneration
from transformers.models.t5.modeling_t5 import T5Attention

from models.mech_common import MechLM


def _t5_sdpa_forward(
    self,
    hidden_states,
    mask=None,
    key_value_states=None,
    position_bias=None,
    past_key_values=None,
    query_length=None,
    use_cache=False,
    output_attentions=False,
    cache_position=None,
):
    """T5Attention forward using SDPA instead of explicit softmax attention."""
    batch_size, seq_length = hidden_states.shape[:2]
    is_cross_attention = key_value_states is not None

    query_states = self.q(hidden_states)
    query_states = query_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

    is_updated = False
    if isinstance(past_key_values, EncoderDecoderCache):
        is_updated = past_key_values.is_updated.get(self.layer_idx)
        curr_past_key_values = (
            past_key_values.cross_attention_cache
            if is_cross_attention
            else past_key_values.self_attention_cache
        )
    else:
        curr_past_key_values = past_key_values

    current_states = key_value_states if is_cross_attention else hidden_states
    if is_cross_attention and past_key_values is not None and is_updated:
        key_states = curr_past_key_values.layers[self.layer_idx].keys
        value_states = curr_past_key_values.layers[self.layer_idx].values
    else:
        key_states = self.k(current_states)
        value_states = self.v(current_states)
        key_states = key_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        if past_key_values is not None:
            kv_cache_pos = None if is_cross_attention else cache_position
            key_states, value_states = curr_past_key_values.update(
                key_states, value_states, self.layer_idx, {"cache_position": kv_cache_pos}
            )
            if is_cross_attention and isinstance(past_key_values, EncoderDecoderCache):
                past_key_values.is_updated[self.layer_idx] = True

    if position_bias is None:
        key_length = key_states.shape[-2]
        # cache_position is always a 1-D tensor here (set by T5Stack.forward);
        # cache_position[-1]+1 equals the full context length for both training
        # (full sequence) and decoding (prompt length + generated tokens so far).
        real_seq_length = query_length if query_length is not None else cache_position[-1] + 1
        if not self.has_relative_attention_bias:
            position_bias = torch.zeros(
                (1, self.n_heads, seq_length, key_length),
                device=query_states.device,
                dtype=query_states.dtype,
            )
        else:
            position_bias = self.compute_bias(
                real_seq_length, key_length, device=query_states.device, cache_position=cache_position
            )
            position_bias = position_bias[:, :, -seq_length:, :]
        if mask is not None:
            position_bias = position_bias + mask[:, :, :, : key_length]

    # Fused SDPA: adds position_bias before softmax and handles dropout internally.
    # scale=1.0: T5 omits 1/√d_kv; the relative-position bias absorbs the scale.
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_states, key_states, value_states,
        attn_mask=position_bias,
        dropout_p=self.dropout if self.training else 0.0,
        scale=1.0,
    )
    attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.inner_dim)
    return (self.o(attn_output), position_bias)


T5Attention.forward = _t5_sdpa_forward


class MechT5(MechLM):
    """T5 encoder-decoder MechSMILES model.

    Parameters
    ----------
    d_model, d_ff, num_heads, d_kv : int
        T5 width hyperparameters (``num_heads * d_kv`` is the attention inner dim).
    num_layers, num_decoder_layers : int
        Encoder and decoder depth.  Splitting them lets the budget be shifted onto
        the decoder, where generation happens, mirroring the decoder-only sibling.
    max_new_tokens : int
        Maximum number of generated move-string tokens.
    """

    is_decoder_only = False
    #: 99% of reactants fit in 2048 chars; the default 1024 truncated a quarter
    #: of the encoder inputs, starving the model of reactant context.
    max_seq_len = 2048

    def __init__(
        self,
        d_model: int = 512,
        d_ff: int = 1024,
        num_heads: int = 6,
        d_kv: int = 64,
        num_layers: int = 4,
        num_decoder_layers: int = 4,
        max_new_tokens: int = 128,
        **kwargs,
    ):
        super().__init__(max_new_tokens=max_new_tokens, **kwargs)
        self._d_model = d_model
        self._d_ff = d_ff
        self._num_heads = num_heads
        self._d_kv = d_kv
        self._num_layers = num_layers
        self._num_decoder_layers = num_decoder_layers

    @property
    def model_name(self) -> str:
        return "mecht5"

    def _init_hf(self, vocab_size: int) -> None:
        """Instantiate the T5 backbone.

        Parameters
        ----------
        vocab_size : int
            Character vocabulary size.
        """
        config = T5Config(
            d_model=self._d_model,
            d_ff=self._d_ff,
            num_heads=self._num_heads,
            d_kv=self._d_kv,
            num_layers=self._num_layers,
            num_decoder_layers=self._num_decoder_layers,
            vocab_size=vocab_size,
            pad_token_id=self.vocab.pad_id,
            eos_token_id=self.vocab.eos_id,
            decoder_start_token_id=self.vocab.bos_id,
            tie_word_embeddings=False,
        )
        self.model = T5ForConditionalGeneration(config)
        # Gradient checkpointing is intentionally NOT enabled.  The dense
        # (B,H,L,L) relative-position bias still forces SDPA's O(L²) math kernel,
        # but the atom-level tokenizer cut sequence length ~3.3× (and so the
        # attention footprint ~11×), which fits the un-checkpointed forward in
        # H200 memory.  Dropping checkpointing removes the backward-pass
        # recomputation that made T5 ~2× slower than the Llama decoder.
        # (torch.compile is not used: the bucketed dynamic shapes trip Inductor's
        # recompile limit, and the models are data-bound — the featurization cache,
        # not kernel fusion, is what removes the bottleneck.)
