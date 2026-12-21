"""Fused SwiGLU activation for a contiguous ``[*, 2*intermediate]`` projection.

The gate/up projection is one GEMM after the P0.5b fusion; its output is split
into two chunks.  Two separate elementwise kernels (SiLU then multiply) are
replaced by one Triton kernel that reads the two halves in place.  Non-CUDA
and non-silu activations keep the torch path.
"""

from __future__ import annotations

import torch

from mini_llm_infra.kernels.triton_attention import HAS_TRITON

try:  # pragma: no cover - optional
    import triton
except Exception:  # noqa: BLE001
    triton = None

if HAS_TRITON:  # pragma: no cover
    import triton.language as tl  # noqa: F401

    @triton.jit
    def _swiglu_kernel(
        GATE_UP,
        OUT,
        intermediate_size,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        block = tl.program_id(1)
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < intermediate_size
        base = GATE_UP + row * (2 * intermediate_size)
        gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base + intermediate_size + offs, mask=mask, other=0.0).to(tl.float32)
        out = (gate * tl.sigmoid(gate)) * up
        tl.store(OUT + row * intermediate_size + offs, out.to(GATE_UP.dtype.element_ty), mask=mask)


def fused_silu_mul(projected: torch.Tensor, intermediate_size: int) -> torch.Tensor | None:
    """Return ``silu(gate)*up`` for ``projected [*,2*I]`` on CUDA, else None."""
    if not HAS_TRITON or not projected.is_cuda or not projected.is_contiguous():
        return None
    if projected.shape[-1] != 2 * intermediate_size:
        return None
    out = torch.empty(
        (*projected.shape[:-1], intermediate_size), dtype=projected.dtype, device=projected.device
    )
    n_rows = projected.numel() // (2 * intermediate_size)
    block = 256
    n_blocks = (intermediate_size + block - 1) // block
    _swiglu_kernel[(n_rows, n_blocks)](
        projected,
        out,
        intermediate_size,
        BLOCK=block,
    )
    # Kernel strides are contiguous by construction; out is contiguous too.
    return out
