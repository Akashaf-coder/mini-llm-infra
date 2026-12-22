"""Experimental fused residual-add + RMSNorm kernel (CUDA only).

``DecoderLayer`` normally does ``added = hidden + attn_out`` then
``post_attention_layernorm(added)``.  This kernel writes both ``added`` and the
normalized result in one launch.  It is **opt-in** through
``ModelConfig.fused_add_rmsnorm`` because it has not yet been GPU validated; the
torch path stays the default and the CPU fallback.
"""

from __future__ import annotations

import torch

from mini_llm_infra.kernels.triton_attention import HAS_TRITON

try:  # pragma: no cover - optional dependency
    import triton
except Exception:  # noqa: BLE001
    triton = None

if HAS_TRITON:  # pragma: no cover
    import triton.language as tl  # noqa: F401

    @triton.jit
    def _add_rmsnorm_kernel(
        RESIDUAL,
        DELTA,
        WEIGHT,
        ADDED,
        NORMED,
        eps,
        hidden_size: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < hidden_size
        base = row * hidden_size
        r = tl.load(RESIDUAL + base + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(DELTA + base + offs, mask=mask, other=0.0).to(tl.float32)
        # Match the torch fp16 add first, then the fused RMSNorm computation.
        added = (r + d).to(RESIDUAL.dtype.element_ty)
        x = added.to(tl.float32)
        variance = tl.sum(x * x, axis=0) / hidden_size
        rstd = tl.rsqrt(variance + eps)
        w = tl.load(WEIGHT + offs, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rstd * w).to(RESIDUAL.dtype.element_ty)
        tl.store(ADDED + base + offs, added, mask=mask)
        tl.store(NORMED + base + offs, normed, mask=mask)


def fused_add_rmsnorm_triton(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(residual + delta, rms_norm(residual + delta))`` on CUDA, else None."""
    if not HAS_TRITON or not residual.is_cuda:
        return None
    if residual.shape != delta.shape or residual.dim() < 2:
        return None
    if residual.shape[-1] != weight.numel():
        return None
    if not (residual.is_contiguous() and delta.is_contiguous() and weight.is_contiguous()):
        return None
    hidden = residual.shape[-1]
    rows = residual.numel() // hidden
    residual_2d = residual.reshape(rows, hidden)
    delta_2d = delta.reshape(rows, hidden)
    added = torch.empty_like(residual_2d)
    normed = torch.empty_like(residual_2d)
    block = 1 << (hidden - 1).bit_length()
    _add_rmsnorm_kernel[(rows,)](
        residual_2d,
        delta_2d,
        weight,
        added,
        normed,
        eps,
        hidden_size=hidden,
        BLOCK=block,
    )
    return added.reshape(residual.shape), normed.reshape(residual.shape)
