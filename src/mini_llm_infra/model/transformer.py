"""The decoder-only transformer used as the project's reference model.

Path A (no cache): ``forward`` is called on the full prefix every step; this is
the ground truth for correctness.

Path B (KV cache): the same weights and the same forward code, but each step
writes the new token's K/V into a cache and reads the whole context back.  The
two paths must produce identical logits in float32.

Module naming mirrors Hugging Face so weight mapping stays a pure rename
(``model.layers.N.self_attn.q_proj`` etc.).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import cast

import torch
from torch import nn

from mini_llm_infra.cache.base import KVCache
from mini_llm_infra.config import ModelConfig
from mini_llm_infra.kernels import build_attention_backend
from mini_llm_infra.kernels.base import AttentionBackend
from mini_llm_infra.model.attention import DecoderLayer
from mini_llm_infra.model.layers import RMSNorm, num_parameters
from mini_llm_infra.model.metadata import AttentionMetadata, default_metadata
from mini_llm_infra.model.rope import RoPECache, build_rope_cache


class CausalLMModel(nn.Module):
    """A minimal Llama/Qwen2-style decoder-only transformer.

    Args:
        config: validated geometry.
        attention_backend: ``"eager"``, ``"sdpa"`` or ``"triton"``.
        device: parameter device.
        dtype: parameter dtype (float32 for reference paths).

    Forward shapes::

        input_ids:     [batch, seq] torch.long
        positions:     [batch, seq] torch.long
        logits:        [batch, seq, vocab_size]  (or [num_logits, vocab] when
                       ``logit_indices`` is given -- prefill only needs the last
                       token per request)
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        attention_backend: str | AttentionBackend = "eager",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.dtype = dtype if dtype is not None else torch.float32
        backend = (
            build_attention_backend(attention_backend)
            if isinstance(attention_backend, str)
            else attention_backend
        )
        self.attention_backend_name = backend.name
        self.rope = build_rope_cache(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            device=self.device,
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, device=self.device)
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    config,
                    layer_idx,
                    self.rope,
                    backend,
                    device=self.device,
                    dtype=self.dtype,
                )
                for layer_idx in range(config.num_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=self.device)
        if config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device=self.device)
            self.lm_head.weight = self.embed_tokens.weight
        else:
            self.lm_head = nn.Linear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                device=self.device,
                dtype=self.dtype,
            )
        self.to(device=self.device, dtype=self.dtype)
        self.apply(self._init_weights)
        self._scale_residual_projections()
        if config.tie_word_embeddings:
            # ``apply`` may have re-initialised the tied tensor through lm_head.
            self.lm_head.weight = self.embed_tokens.weight

    # -- initialisation ---------------------------------------------------
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _decoder_layers(self) -> Iterable[DecoderLayer]:
        """Typed view of ``self.layers`` (``nn.ModuleList`` erases the element type)."""
        return cast(Iterable[DecoderLayer], self.layers)

    def _scale_residual_projections(self) -> None:
        """GPT-2 style 1/sqrt(2N) scaling on output projections (training-free stability)."""
        scale = 1.0 / math.sqrt(2 * self.config.num_layers)
        with torch.no_grad():
            for layer in self._decoder_layers():
                layer.self_attn.o_proj.weight.mul_(scale)
                layer.mlp.down_proj.weight.mul_(scale)

    # -- inference --------------------------------------------------------
    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        cache: KVCache | None = None,
        metadata: AttentionMetadata | None = None,
        logit_indices: torch.Tensor | None = None,
        validate_inputs: bool = True,
        prepare_metadata: bool = True,
    ) -> torch.Tensor:
        """Run the transformer.

        Args:
            input_ids: ``[batch, seq]`` ``torch.long`` in ``[0, vocab_size)``.
            positions: ``[batch, seq]`` ``torch.long`` absolute positions.
            cache: optional KV cache (``None`` = full recompute path).
            metadata: batch geometry; defaults to "all tokens real, no cache".
            logit_indices: optional ``[N]`` indices into the flattened
                ``[batch * seq]`` token order; when given, only those positions
                are projected to vocabulary (prefill only needs the last token).
            validate_inputs: set ``False`` only for a CUDA-graph capture/replay
                path where host synchronisation is forbidden.  The values are
                still trusted because the engine built them.
            prepare_metadata: set ``False`` only when the caller already called
                ``metadata.prepare`` once and captured the graph.

        Returns:
            ``[batch, seq, vocab_size]`` or ``[N, vocab_size]`` logits.
        """
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [batch, seq], got {tuple(input_ids.shape)}")
        if input_ids.shape != positions.shape:
            raise ValueError(
                f"input_ids {tuple(input_ids.shape)} and positions {tuple(positions.shape)} differ"
            )
        if input_ids.dtype != torch.long:
            raise TypeError(f"input_ids must be torch.long, got {input_ids.dtype}")
        batch, seq = input_ids.shape
        if seq == 0:
            raise ValueError("cannot run an empty sequence")
        if validate_inputs and (int(input_ids.max()) >= self.config.vocab_size or int(input_ids.min()) < 0):
            raise ValueError(
                f"token id out of range [0, {self.config.vocab_size}): "
                f"min={int(input_ids.min())} max={int(input_ids.max())}"
            )
        if metadata is None:
            metadata = default_metadata(batch, seq, cache is not None, self.device)
        if prepare_metadata:
            if cache is not None:
                metadata.prepare(seq, cache=cache)
            else:
                metadata.prepare(seq)

        input_ids = input_ids.to(self.device)
        positions = positions.to(self.device)
        rope_tables = self.rope.tables(
            positions,
            self.dtype,
            validate=validate_inputs and not getattr(metadata, "skip_validation", False),
        )
        hidden = self.embed_tokens(input_ids).to(self.dtype)
        for layer in self._decoder_layers():
            hidden = layer(hidden, positions, cache, metadata, rope_tables=rope_tables)
        hidden = self.norm(hidden)

        if logit_indices is not None:
            if validate_inputs and logit_indices.numel() and int(logit_indices.max()) >= batch * seq:
                raise IndexError(f"logit_indices max {int(logit_indices.max())} >= batch*seq {batch * seq}")
            hidden = hidden.reshape(batch * seq, -1).index_select(0, logit_indices.to(self.device))
        return self.lm_head(hidden)

    # -- introspection ----------------------------------------------------
    def num_parameters(self) -> int:
        """Parameter count (tied embedding counted once)."""
        return num_parameters(self)

    def describe(self) -> dict[str, object]:
        """Small dict used by ``--debug`` logs and the architecture docs."""
        return {
            "attention_backend": self.attention_backend_name,
            "dtype": str(self.dtype).replace("torch.", ""),
            "device": str(self.device),
            "num_parameters": self.num_parameters(),
            "num_layers": self.config.num_layers,
            "hidden_size": self.config.hidden_size,
            "num_attention_heads": self.config.num_attention_heads,
            "num_kv_heads": self.config.num_kv_heads,
            "head_dim": self.config.head_dim,
            "vocab_size": self.config.vocab_size,
        }


def build_model(
    config: ModelConfig,
    *,
    attention_backend: str = "eager",
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> CausalLMModel:
    """Factory helper mirroring the adapters' ``build_model``."""
    return CausalLMModel(config, attention_backend=attention_backend, device=device, dtype=dtype)


__all__ = ["CausalLMModel", "build_model", "RoPECache"]
