"""Attention backend protocol and shared helpers.

The cache is deliberately *not* part of this interface: writing new K/V and
gathering history happens in :class:`mini_llm_infra.model.attention.Attention`,
so that swapping ``eager`` for ``sdpa`` changes exactly one variable (the kernel)
and nothing about storage.  This is what makes the week-5 comparison honest.

Contract::

    q: [batch, num_attention_heads, q_len, head_dim]
    k: [batch, num_kv_heads, kv_len, head_dim]
    v: [batch, num_kv_heads, kv_len, head_dim]
    out: [batch, num_attention_heads, q_len, head_dim]

``kv_len`` covers the full context including the tokens written this step.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from mini_llm_infra.model.metadata import AttentionMetadata


class AttentionBackend(Protocol):
    """A drop-in attention kernel."""

    name: str
    supports_paged_cache: bool

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """Compute attention for one layer.

        Args:
            q: ``[batch, num_heads, q_len, head_dim]``
            k: ``[batch, num_kv_heads, kv_len, head_dim]``
            v: ``[batch, num_kv_heads, kv_len, head_dim]``
            metadata: batch geometry (query lengths, kv lengths, phase)
            scale: softmax scale, normally ``head_dim ** -0.5``

        Returns:
            ``[batch, num_heads, q_len, head_dim]`` in ``q.dtype``.
        """


@runtime_checkable
class SupportsAttention(Protocol):
    """Structural type used by tests to check backend behaviour."""

    name: str


def repeat_kv(x: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Expand ``[B, H_kv, T, D]`` to ``[B, H_kv * num_groups, T, D]``.

    Uses ``repeat_interleave`` so that query heads ``g*H_kv + i`` share KV head
    ``i`` -- the GQA convention used by Llama/Qwen2.  ``num_groups == 1`` is a
    no-op and returns the input tensor unchanged (no copy).
    """
    if num_groups == 1:
        return x
    batch, num_kv_heads, seq, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(batch, num_kv_heads, num_groups, seq, head_dim)
        .reshape(batch, num_kv_heads * num_groups, seq, head_dim)
    )
