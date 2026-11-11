"""Small Triton exercises: vector add, row-wise softmax, tiled matmul.

These are the week-6 warm-ups required by the spec (at least two of the three).
Each kernel keeps the same guard pattern as the attention kernel: import-safe on
macOS, explicit ``RuntimeError`` when called without Triton/CUDA, and a shape
contract that rejects unsupported inputs instead of guessing.

Tested by ``tests/gpu/test_triton_kernels.py`` (marked ``gpu``).
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - Linux-only dependency
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - macOS path
    tl = None
    HAS_TRITON = False


def _require_gpu(tensor: torch.Tensor) -> None:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed on this host")
    if tensor.device.type != "cuda":
        raise RuntimeError(f"Triton kernels require CUDA tensors, got {tensor.device.type!r}")


if HAS_TRITON:  # pragma: no cover - requires a GPU host

    @triton.jit
    def _vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

    @triton.jit
    def _softmax_kernel(out_ptr, in_ptr, stride, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        values = tl.load(in_ptr + row * stride + cols, mask=mask, other=float("-inf")).to(tl.float32)
        values = values - tl.max(values, axis=0)  # numerical stability
        numerators = tl.exp(values)
        denominators = tl.sum(numerators, axis=0)
        tl.store(out_ptr + row * stride + cols, numerators / denominators, mask=mask)

    @triton.jit
    def _matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_indices = k_start + offs_k
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k_indices[None, :] * stride_ak,
                mask=(offs_m[:, None] < M) & (k_indices[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                b_ptr + k_indices[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                mask=(k_indices[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )
            accumulator += tl.dot(a, b)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            accumulator,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


def vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Elementwise add via Triton; falls back shape checks before launch."""
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    _require_gpu(x)
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_elements = x.numel()
    block = 1024
    _vector_add_kernel[(triton.cdiv(n_elements, block),)](x, y, out, n_elements, BLOCK=block)
    return out


def row_softmax(x: torch.Tensor) -> torch.Tensor:
    """Stable row-wise softmax via Triton (2-D input)."""
    if x.dim() != 2:
        raise ValueError(f"row_softmax expects a 2-D tensor, got {tuple(x.shape)}")
    _require_gpu(x)
    x = x.contiguous()
    out = torch.empty_like(x)
    block = triton.next_power_of_2(x.shape[1])
    _softmax_kernel[(x.shape[0],)](out, x, x.stride(0), x.shape[1], BLOCK=block)
    return out


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Tiled matmul via Triton for fp16/bf16/fp32 2-D tensors."""
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("matmul expects 2-D tensors")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"inner dims disagree: {tuple(a.shape)} @ {tuple(b.shape)}")
    _require_gpu(a)
    a = a.contiguous()
    b = b.contiguous()
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    block_m, block_n, block_k = 64, 64, 32
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _matmul_kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out
