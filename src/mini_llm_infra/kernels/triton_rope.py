"""Fused RoPE application for q/k tensors (CUDA Triton path).

The shared cos/sin tables are already gathered once per forward.  The remaining
torch implementation in ``RoPECache.apply_tables`` still launches a negative/cat
plus multiply/add chain for every q and k of every layer.  This kernel does the
rotation in one launch with exactly the same half-split formula (with a mask for
non-power-of-two head dims).
"""

from __future__ import annotations

import torch

from mini_llm_infra.kernels.triton_attention import HAS_TRITON

try:  # pragma: no cover - requires a Triton/CUDA host
    import triton
except Exception:  # noqa: BLE001 - optional dependency; CPU falls back to torch
    triton = None

if HAS_TRITON:  # pragma: no cover
    import triton.language as tl  # noqa: F401

    @triton.jit
    def _rope_kernel(
        X,
        COS,
        SIN,
        OUT,
        seq_len,
        stride_xb,
        stride_xs,
        stride_xh,
        stride_xd,
        stride_cb,
        stride_cs,
        stride_cd,
        stride_ob,
        stride_os,
        stride_oh,
        stride_od,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        head = pid % num_heads
        row = pid // num_heads
        seq = row % seq_len
        batch = row // seq_len
        offs = tl.arange(0, BLOCK_D)
        mask = offs < head_dim
        half = head_dim // 2
        shifted = tl.where(offs < half, offs + half, offs - half)
        sign = tl.where(offs < half, -1.0, 1.0)

        x_ptr = X + batch * stride_xb + seq * stride_xs + head * stride_xh
        c_ptr = COS + batch * stride_cb + seq * stride_cs
        o_ptr = OUT + batch * stride_ob + seq * stride_os + head * stride_oh
        x = tl.load(x_ptr + offs * stride_xd, mask=mask, other=0.0)
        x_rot = tl.load(x_ptr + shifted * stride_xd, mask=mask, other=0.0)
        cos = tl.load(c_ptr + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(SIN + batch * stride_cb + seq * stride_cs + offs * stride_cd, mask=mask, other=0.0).to(
            tl.float32
        )
        xf = x.to(tl.float32)
        out = xf * cos + (sign * x_rot.to(tl.float32)) * sin
        tl.store(o_ptr + offs * stride_od, out.to(x.dtype), mask=mask)


def apply_rope_triton(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
    """Apply half-split RoPE to ``x [B,S,H,D]`` using the CUDA Triton kernel.

    Returns ``None`` when Triton/CUDA is not available or shapes are not
    contiguous; the caller then uses the torch reference path.
    """
    if not HAS_TRITON or not x.is_cuda or x.dim() != 4:
        return None
    # q/k are views split from the fused qkv tensor and are not contiguous;
    # the kernel uses explicit strides. Only cos/sin need contiguous last dim.
    if not (cos.is_contiguous() and sin.is_contiguous()):
        return None
    if cos.shape != (*x.shape[:2], 1, x.shape[3]) or sin.shape != cos.shape:
        return None
    out = torch.empty_like(x)
    batch, seq, heads, head_dim = x.shape
    block_d = 1 << (head_dim - 1).bit_length()
    _rope_kernel[(batch * seq * heads,)](
        x,
        cos,
        sin,
        out,
        seq,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        cos.stride(0),
        cos.stride(1),
        cos.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        num_heads=heads,
        head_dim=head_dim,
        BLOCK_D=block_d,
    )
    return out
