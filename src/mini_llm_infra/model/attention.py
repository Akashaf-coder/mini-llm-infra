"""Causal self-attention module.

This module owns *everything except the kernel*:

1. compute Q/K/V projections,
2. apply RoPE,
3. scatter the new K/V into the cache (when a cache is attached),
4. read back the full context for this request,
5. call the selected attention backend.

The backend therefore sees identical inputs for every cache type, which is what
makes the "one variable at a time" rule enforceable.

Layouts::

    hidden:      [batch, seq, hidden_size]
    q:           [batch, seq, num_heads,    head_dim]  (pre-transpose)
    k, v:        [batch, seq, num_kv_heads, head_dim]  (pre-transpose)
    cache write: [num_valid_tokens, num_kv_heads, head_dim]
    backend in:  q [batch, num_heads, q_len, head_dim]
                 k/v [batch, num_kv_heads, kv_len, head_dim]
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from mini_llm_infra.cache.base import KVCache
from mini_llm_infra.config import ModelConfig
from mini_llm_infra.kernels.base import AttentionBackend
from mini_llm_infra.model.layers import MLP, RMSNorm
from mini_llm_infra.model.metadata import AttentionMetadata
from mini_llm_infra.model.rope import RoPECache


class Attention(nn.Module):
    """Multi-head (GQA-capable) causal Self-Attention.

    Args:
        config: model geometry.
        layer_idx: index used to address the cache layer.
        rope: shared RoPE tables.
        backend: attention kernel.
        device: parameter device (``None`` = default device).
        dtype: parameter dtype (``None`` = float32).
    """

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        rope: RoPECache,
        backend: AttentionBackend,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.rope = rope
        self.backend = backend
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.scale = config.attention_scale
        query_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(
            config.hidden_size, query_dim, bias=config.attention_bias, device=device, dtype=dtype
        )
        self.k_proj = nn.Linear(
            config.hidden_size, kv_dim, bias=config.attention_bias, device=device, dtype=dtype
        )
        self.v_proj = nn.Linear(
            config.hidden_size, kv_dim, bias=config.attention_bias, device=device, dtype=dtype
        )
        self.o_proj = nn.Linear(
            query_dim, config.hidden_size, bias=config.o_proj_bias, device=device, dtype=dtype
        )
        # Cached concatenations of the q/k/v weights.  They are plain attributes,
        # not parameters/buffers, so state_dict and HF weight mapping stay intact.
        self._qkv_cache: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self._qkv_cache_key: object | None = None

    def _fused_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        weights = (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
        biases = (self.q_proj.bias, self.k_proj.bias, self.v_proj.bias)
        key = (
            tuple(weight._version for weight in weights),
            hidden_states.device,
            hidden_states.dtype,
        )
        if self._qkv_cache is None or self._qkv_cache_key != key:
            with torch.no_grad():
                weight = torch.cat(weights, dim=0)
                bias = None
                if any(bias_i is not None for bias_i in biases):
                    if any(bias_i is None for bias_i in biases):
                        raise RuntimeError("q/k/v projections must all have biases or none")
                    bias = torch.cat([bias_i for bias_i in biases if bias_i is not None], dim=0)
            self._qkv_cache = (weight, bias)
            self._qkv_cache_key = key
        return self._qkv_cache

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cache: KVCache | None = None,
        metadata: AttentionMetadata | None = None,
        rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch, seq, _ = hidden_states.shape
        if metadata is None:
            raise ValueError(
                "Attention requires AttentionMetadata: it defines which tokens are real and "
                "where their K/V slots live"
            )

        qkv_weight, qkv_bias = self._fused_qkv(hidden_states)
        qkv = F.linear(hidden_states, qkv_weight, qkv_bias)
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
        q = q.view(batch, seq, self.num_heads, self.head_dim)
        k = k.view(batch, seq, self.num_kv_heads, self.head_dim)
        v = v.view(batch, seq, self.num_kv_heads, self.head_dim)

        if rope_tables is not None:
            q = self.rope.apply_tables(q, rope_tables)
            k = self.rope.apply_tables(k, rope_tables)
        else:
            validate_positions = not getattr(metadata, "skip_validation", False)
            q = self.rope.apply(q, positions, validate=validate_positions)
            k = self.rope.apply(k, positions, validate=validate_positions)

        q = q.transpose(1, 2)  # [B, H, S, D]

        if cache is None:
            out = self.backend.forward(
                q,
                k.transpose(1, 2),
                v.transpose(1, 2),
                metadata=metadata,
                scale=self.scale,
            )
        else:
            self._write_cache(cache, k, v, metadata)
            if (
                metadata.phase == "decode"
                and cache.storage_kind == "paged"
                and self.backend.supports_paged_cache
            ):
                paged_backend = cast(Any, self.backend)
                out = paged_backend.forward_paged(
                    q,
                    cache,
                    metadata=metadata,
                    scale=self.scale,
                    layer_idx=self.layer_idx,
                )
            else:
                view = cache.read(
                    self.layer_idx,
                    metadata.kv_lens,
                    metadata.block_tables,
                    length=metadata.prepared_kv_len(),
                    validate=False,
                )
                out = self.backend.forward(q, view.k, view.v, metadata=metadata, scale=self.scale)

        out = out.transpose(1, 2).reshape(batch, seq, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def _write_cache(
        self,
        cache: KVCache,
        k: torch.Tensor,
        v: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> None:
        """Scatter only the *valid* tokens of this batch into their physical slots."""
        indices = metadata.token_indices
        if indices.numel() == 0:
            return
        device = k.device
        if indices.device != device:
            indices = indices.to(device)
        slots = metadata.slot_mapping
        if slots.device != device:
            slots = slots.to(device)
        if metadata.needs_token_select:
            flat_k = k.reshape(-1, self.num_kv_heads, self.head_dim).index_select(0, indices)
            flat_v = v.reshape(-1, self.num_kv_heads, self.head_dim).index_select(0, indices)
        else:
            flat_k = k.reshape(-1, self.num_kv_heads, self.head_dim)
            flat_v = v.reshape(-1, self.num_kv_heads, self.head_dim)
            if flat_k.shape[0] != slots.numel():
                raise ValueError(
                    f"needs_token_select=False but got {flat_k.shape[0]} tokens for {slots.numel()} slots"
                )
        # metadata.prepare() already checked slot bounds once for this forward;
        # FlatSlotKVCache.write would otherwise sync on .max()/.min() every layer.
        cache.write(
            self.layer_idx,
            flat_k,
            flat_v,
            slots,
            validate=metadata.prepared_kv_len() is None,
        )


class DecoderLayer(nn.Module):
    """Pre-norm decoder block: ``x + attn(norm(x))`` then ``x + mlp(norm(x))``."""

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        rope: RoPECache,
        backend: AttentionBackend,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.fused_add_rmsnorm = bool(getattr(config, "fused_add_rmsnorm", False))
        self.self_attn = Attention(config, layer_idx, rope, backend, device=device, dtype=dtype)
        self.mlp = MLP(
            config.hidden_size,
            config.intermediate_size,
            hidden_act=config.hidden_act,
            bias=config.mlp_bias,
        ).to(device=device, dtype=dtype)
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cache: KVCache | None,
        metadata: AttentionMetadata,
        rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states), positions, cache, metadata, rope_tables=rope_tables
        )
        fused = None
        post_weight = self.post_attention_layernorm.weight
        if self.fused_add_rmsnorm and hidden_states.is_cuda and post_weight is not None:
            from mini_llm_infra.kernels.triton_add_rmsnorm import fused_add_rmsnorm_triton  # noqa: PLC0415

            fused = fused_add_rmsnorm_triton(
                hidden_states,
                attn_out,
                post_weight,
                self.post_attention_layernorm.eps,
            )
        if fused is not None:
            added, normed = fused
        else:
            added = hidden_states + attn_out
            normed = self.post_attention_layernorm(added)
        return added + self.mlp(normed)
