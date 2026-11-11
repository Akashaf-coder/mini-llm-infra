"""Eager attention: the authoritative reference implementation.

Every other backend must reproduce this kernel's output (within a declared
tolerance) for the same inputs.  It is written for clarity first:

    scores = Q @ K^T * scale
    scores = scores + mask
    probs  = softmax(scores, dim=-1)
    out    = probs @ V

No fusion, no tiling, no flash trick -- that is the point: this is the baseline
that the other paths are measured against, not against.
"""

from __future__ import annotations

import torch

from mini_llm_infra.kernels.base import repeat_kv
from mini_llm_infra.kernels.mask import additive_mask
from mini_llm_infra.model.metadata import AttentionMetadata


class EagerAttentionBackend:
    """Naive ``softmax(QK^T / sqrt(d)) V`` with explicit materialisation."""

    name = "eager"

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        num_groups = q.shape[1] // k.shape[1]
        k = repeat_kv(k, num_groups)
        v = repeat_kv(v, num_groups)

        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        mask = additive_mask(
            metadata.q_lens,
            metadata.kv_lens,
            q_len=q.shape[2],
            kv_len=k.shape[2],
            dtype=scores.dtype,
        )
        if mask is not None:
            scores = scores + mask
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(probs, v)


def eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    metadata: AttentionMetadata,
    scale: float | None = None,
) -> torch.Tensor:
    """Functional wrapper used by tests and benchmarks."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return EagerAttentionBackend().forward(q, k, v, metadata=metadata, scale=scale)
